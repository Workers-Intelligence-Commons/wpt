"""wpt-eval's model as a gpu worker's job:
the part of an evaluation that needs the GPUs. The wpt manager runs the
tests, which hold the tokenizer, the dock, the sandboxes and the model
folder; the job holds the model and answers what the tests ask of it,
through the link. It deals only in token ids, as every job does.

The manager's spec holds the model's config, the weight files it offers
and the form of the attention it names (spec["kernels"], one of
wpt_model.kernels.FORMS, or None); the job decides the attention's form
first, as wpt train's does, and a form that
cannot work here ends it with exit code 2 and the reason on its standard
error. It then downloads the files (checked against their sha256), loads the
model with its weights rounded to the precision the spec names
(spec["precision"], wpt_model.precision: the bits the model ships at) on
the machine's best device in eval mode, with no CUDA graph
recorded (unrecorded), tells the manager it is ready, and then answers
until the manager ends it:

    generator.new, writer.start, writer.write
                                 a seeded generator and the writers on the model
                                 (wpt_worker.writing)
    model.written                the tokens the model writes after each of several prompts,
                                 side by side, greedily or each row from its own seed
                                 (written())
    model.losses                 the next-token loss of every token of several windows after
                                 the first (losses())
    model.ranks                  the rank of every token of several windows after the first
                                 among the model's scores at its place (ranks())
    model.measures               every figure of MEASURES of every token of several windows
                                 after the first, from one pass (measures())
    model.health                 what the model's parts do while reading several windows:
                                 the routed experts' choices, the attention's entropy, Engram's
                                 share (wpt_worker.health)
    eval.end                     the manager is done: the job ends with code 0

Served answers the same calls for a model in the caller's own process, with
the names the manager's side has (config, device, generator, writer,
written, losses, ranks, measures and health): a test cannot tell where the
model is.
"""

import threading
import numpy as np
from pathlib import Path

import torch
from safetensors.torch import load_file

from wpt_model import WPT, ModelConfig, precision
from wpt_model.kernels import KernelUnavailable, kernels
from wpt_training.launch import REFUSED
from wpt_utils.device import describe, keep_to_gpu_memory, select_device
from wic_utils.lines import ERROR, say

from . import health as inner
from .job import call, download
from .writing import LocalWriter, Writers, Writing

# what measures() gives of each token, in this order: its loss in nats, its rank (1: no token scores higher), the
# entropy in nats of the model's distribution at its place, and the probability of the likeliest token there
MEASURES = ("loss", "rank", "entropy", "top_probability")


class Served:
    """A model in this process: config (the model's config), device (a
    description of where it runs), generator() (a new seeded generator: its
    number), writer() (a writer on the model, as wpt_worker.writing.RemoteWriter
    is one on a gpu worker's), written(), losses(), ranks(), measures() and
    health()."""

    def __init__(self, model):
        self.model, self.config = unrecorded(model), model.config
        self.device = describe(next(model.parameters()).device)
        self.writers = Writers(model)

    def generator(self, seed: int) -> int:
        return self.writers.new_generator(seed)

    def writer(self, prompt, rows=1, *, temperature, top_k, stops, routes=False, generator=None) -> LocalWriter:
        return LocalWriter(self.writers, prompt, rows, temperature=temperature, top_k=top_k, stops=stops,
                           routes=routes, generator=generator)

    def written(self, prompts: list[list[int]], steps: int, seeds=None, *, temperature=None, top_k=None,
                stops=()) -> list[list[int]]:
        return written(self.model, prompts, steps, seeds, temperature=temperature, top_k=top_k, stops=stops)

    def losses(self, windows: list[list[int]]) -> list[np.ndarray]:
        return losses(self.model, windows)

    def ranks(self, windows: list[list[int]]) -> list[np.ndarray]:
        return ranks(self.model, windows)

    def measures(self, windows: list[list[int]]) -> list[dict]:
        return measures(self.model, windows)

    def suffix_measures(self, windows: list[list[int]], starts: list[int]) -> list[dict]:
        return suffix_measures(self.model, windows, starts)

    def health(self, windows: list[list[int]]) -> dict:
        return inner.health(self.model, windows)


def written(model, prompts: list[list[int]], steps: int, seeds: list[int] | None = None, *, temperature=None,
            top_k=None, stops=()) -> list[list[int]]:
    """The tokens model writes after each of prompts (token lists of any
    lengths, side by side as the rows of one generation cache): steps of them, a row ending at the first of stops it
    writes, that token included. With seeds None, each token is the
    likeliest (greedy); otherwise row i draws each token from
    wpt_inference.probabilities(scores, temperature, top_k), with its own
    generator seeded with seeds[i]: one uniform number per token, from a
    generator on the CPU, placed on the cumulated probabilities. A row's
    tokens so depend only on its prompt and seed, up to the rounding of a
    pass that reads other rows beside it, on any device. A part that runs
    out of the GPU's memory is written again in halves (fitting)."""
    numbers = list(range(len(prompts)))
    device = next(model.parameters()).device
    return fitting(lambda part: _written(model, [prompts[n] for n in part], steps,
                                         None if seeds is None else [seeds[n] for n in part],
                                         temperature, top_k, stops), numbers, max(1, len(numbers)), device)


@torch.no_grad()
def _written(model, prompts, steps, seeds, temperature, top_k, stops) -> list[list[int]]:
    """written() of prompts read in one cache: the prompts read first, as
    each_token reads windows, at most LOSS_CHUNK tokens over the rows in one
    pass, each row its own number of tokens; then one token for every row
    still writing in each pass."""
    from wpt_inference import probabilities

    device = next(model.parameters()).device
    if not prompts or steps <= 0:
        return [[] for _ in prompts]
    lengths, width = [len(prompt) for prompt in prompts], max(1, _eval_chunk(model, device) // len(prompts))
    cache, last = model.new_cache(len(prompts)), None
    for start in range(0, max(lengths), width):
        counts = [min(max(length - start, 0), width) for length in lengths]
        ids = _pack_rows(prompts, start, counts, device)
        scores, _ = model.extend(ids, cache, counts)
        if last is None:
            last = scores.new_zeros(len(prompts), scores.shape[-1])
        ending = [row for row, length in enumerate(lengths) if start < length <= start + width]
        if ending:  # the scores after a prompt's last token
            index = torch.tensor(ending, device=device)
            last[index] = scores[index, torch.tensor([lengths[row] - start - 1 for row in ending], device=device)]
    drawn = None if seeds is None else torch.stack(
        [torch.rand(steps, generator=torch.Generator().manual_seed(seed), dtype=torch.float64) for seed in seeds]
    ).to(device)
    stopping = torch.tensor(sorted(set(stops)), dtype=torch.long, device=device)
    writing = torch.ones(len(prompts), dtype=torch.bool, device=device)
    tokens = []
    for step in range(steps):
        if drawn is None:
            token = last.argmax(dim=-1)
        else:
            cumulated = probabilities(last, temperature, top_k).double().cumsum(dim=-1)
            where = (drawn[:, step] * cumulated[:, -1]).unsqueeze(1)
            token = torch.searchsorted(cumulated, where, right=True).squeeze(1).clamp(max=last.shape[-1] - 1)
        tokens.append(torch.where(writing, token, -1))
        writing &= ~torch.isin(token, stopping)
        if step + 1 == steps or not bool(writing.any()):
            break
        scores, _ = model.extend(token.unsqueeze(1), cache, writing.long())
        last = scores[:, 0]
    found = torch.stack(tokens, dim=1).tolist()
    return [[token for token in row if token >= 0] for row in found]


def unrecorded(model):
    """The model, its readings never recorded as CUDA graphs
    (wpt_model.read_graphs): extend reads every pass as it comes. A
    recording keeps one pass's memory for as long as the model lives, one
    for each key and shape of the carried values it reads, and in
    generation those shapes grow with every token written until they reach
    a window's length: the probes' writing after prompts of many lengths
    made thousands of recordings, until a recording ran out of the RTX
    5080's memory while capturing and the evaluation stopped. Within one
    call a shape never comes twice, so a recording kept only for a call
    would never be replayed."""
    model.read_graphs = None
    return model


def fitting(run, items: list, rows: int, device) -> list:
    """run(part) over items, rows of them at a time: a part that runs out
    of the GPU's memory is run again in halves, and so on, so a test goes
    on with smaller parts; one item alone that runs out of it raises
    torch.OutOfMemoryError with what it lacked, which the manager's side
    gets as the test's error."""
    found, start = [], 0
    while start < len(items):
        part, lacked = items[start:start + rows], None
        try:
            found += run(part)
        except torch.OutOfMemoryError as error:
            lacked = str(error)  # not the error itself: its frames hold the part's tensors
        if lacked is None:
            start += len(part)
            continue
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if len(part) == 1:
            free, total = torch.cuda.mem_get_info(device) if device.type == "cuda" else (0, 0)
            raise torch.OutOfMemoryError(
                f"one item alone does not fit in {describe(device)}'s memory ({free / 2 ** 30:.2f} GiB free "
                f"of {total / 2 ** 30:.2f} GiB): {lacked}")
        rows = max(1, len(part) // 2)
    return found


LOSS_CHUNK = 4096  # default/floor tokens read in one pass: scores are chunk x vocab_size
MAX_EVAL_CHUNK = 65536  # upper bound on CUDA when free VRAM allows larger eval batches


def _eval_chunk(model, device) -> int:
    """Tokens per evaluation pass: LOSS_CHUNK on CPU or when monkeypatched below
    the default; on CUDA, scaled to at most ~12% of free VRAM for score buffers
    (rounded to a multiple of LOSS_CHUNK, capped at MAX_EVAL_CHUNK)."""
    if device.type != "cuda" or LOSS_CHUNK < 4096:
        return LOSS_CHUNK
    free, _ = torch.cuda.mem_get_info(device)
    # float32 scores + log_softmax + intermediates in _figures ~= 16 bytes * vocab per token
    vocab = max(1, int(model.config.vocab_size))
    budget = int(free * 0.12 // (16 * vocab))
    scaled = (budget // LOSS_CHUNK) * LOSS_CHUNK
    return max(LOSS_CHUNK, min(MAX_EVAL_CHUNK, scaled))


def _pack_rows(sequences: list[list[int]], start: int, counts: list[int], device) -> torch.Tensor:
    """Pack counts[row] tokens from sequences[row][start:] into one (B, max(counts))
    long tensor on device with a single CPU->GPU transfer."""
    width = max(counts) if counts else 0
    buf = np.zeros((len(sequences), width), dtype=np.int64)
    for row, (seq, count) in enumerate(zip(sequences, counts)):
        if count:
            buf[row, :count] = seq[start:start + count]
    return torch.from_numpy(buf).to(device, non_blocking=device.type == "cuda")


def batches(windows: list[list[int]], chunk: int | None = None) -> list[list[int]]:
    """The windows' numbers in batches read together: by length, as many in
    a batch as keep the rows times the longest's tokens read within
    chunk (LOSS_CHUNK by default); a window longer than that alone."""
    limit = LOSS_CHUNK if chunk is None else chunk
    found, current = [], []
    for number in sorted(range(len(windows)), key=lambda number: len(windows[number])):
        read = max(len(windows[number]) - 1, 1)  # the longest of the batch so far: they come by length
        if current and (len(current) + 1) * read > limit:
            found.append(current)
            current = []
        current.append(number)
    return found + [current] if current else found


def _run_token_batch(model, windows: list[list[int]], batch: list[int], chunk: int, measure, dtype, device):
    reads = [len(windows[number]) - 1 for number in batch]  # every token but the last is read
    cache, parts = model.new_cache(len(batch)), [[] for _ in batch]
    step = max(1, chunk // len(batch))
    for start in range(0, max(reads, default=0), step):
        counts = [min(max(read - start, 0), step) for read in reads]
        if not any(counts):
            break
        ids = _pack_rows([windows[number] for number in batch], start, counts, device)
        scores, _ = model.extend(ids, cache, counts)
        after_buf = _pack_rows([windows[number] for number in batch], start + 1, counts, device)
        for row, count in enumerate(counts):
            if count:
                parts[row].append(measure(scores[row, :count].float(), after_buf[row, :count]))
    return [torch.cat(found_parts).cpu().numpy().astype(dtype) if found_parts else np.zeros(0, dtype)
            for found_parts in parts]


@torch.no_grad()
def each_token(model, windows: list[list[int]], measure, dtype) -> list[np.ndarray]:
    """For each window (token ids), measure(scores, tokens) of each of its
    tokens after the first, from the model's scores read with only the
    window's earlier tokens before it: one fewer than the window, of dtype.
    The windows are read through the model's generation cache, several as the rows of one cache (batches), each row its
    own number of tokens, at most chunk tokens over the rows in one
    pass, a longer window chunk tokens at a time, so the scores held at
    once stay bounded whatever the windows' lengths."""
    device = next(model.parameters()).device
    chunk = _eval_chunk(model, device)
    found = [np.zeros(0, dtype)] * len(windows)
    for batch in batches(windows, chunk):
        results = fitting(lambda part: _run_token_batch(model, windows, part, chunk, measure, dtype, device),
                          batch, len(batch), device)
        for number, result in zip(batch, results):
            found[number] = result
    return found


def losses(model, windows: list[list[int]]) -> list[np.ndarray]:
    """For each window, the next-token loss, in nats, of each of its tokens
    after the first (each_token): float32."""
    return each_token(model, windows, lambda scores, tokens: torch.nn.functional.cross_entropy(
        scores, tokens, reduction="none"), np.float32)


def ranks(model, windows: list[list[int]]) -> list[np.ndarray]:
    """For each window, the rank of each of its tokens after the first among
    the model's scores at its place (each_token): 1 when no token scores
    higher, int32."""
    return each_token(model, windows, lambda scores, tokens: 1 + (
        scores > scores.gather(1, tokens.unsqueeze(1))).sum(dim=1), np.int32)


def _figures(scores, tokens):
    """MEASURES of each token, from the scores at its place: (count, 4) float32."""
    logs = torch.log_softmax(scores, dim=-1)
    loss = -logs.gather(1, tokens.unsqueeze(1)).squeeze(1)
    rank = 1 + (scores > scores.gather(1, tokens.unsqueeze(1))).sum(dim=1)
    entropy = -(logs.exp() * logs).sum(dim=1)
    top = logs.max(dim=1).values.exp()
    return torch.stack([loss, rank.float(), entropy, top], dim=1)


def measures(model, windows: list[list[int]]) -> list[dict]:
    """For each window, {name: array} of each figure of MEASURES of each of
    its tokens after the first (each_token): float32, the rank int32."""
    found = each_token(model, windows, _figures, np.float32)
    return [_unpack_measures(one) for one in found]


def _unpack_measures(one: np.ndarray) -> dict:
    shaped = one.reshape(-1, len(MEASURES))
    return {name: shaped[:, column].astype(np.int32 if name == "rank" else np.float32)
            for column, name in enumerate(MEASURES)}


def _run_prefix_group_batch(model, groups: list[tuple[list[int], list[tuple[int, list[int]]]]], chunk: int, device):
    """Prefill each group's shared prefix once without computing token figures,
    then branch via Cache.select to score only each candidate's suffix."""
    prefixes = [prefix for prefix, _ in groups]
    p_lens = [len(prefix) for prefix in prefixes]
    cache = model.new_cache(len(groups))
    p_step = max(1, chunk // len(groups))
    for offset in range(0, max(p_lens), p_step):
        counts = [min(max(length - offset, 0), p_step) for length in p_lens]
        if not any(counts):
            break
        ids = _pack_rows(prefixes, offset, counts, device)
        model.extend(ids, cache, counts)
    # Score candidates in sub-batches so expanded KV cache stays bounded
    results = []
    cand_groups = [(row, cands) for row, (_, cands) in enumerate(groups)]
    max_prefix = max(p_lens)
    cand_limit = max(1, chunk // max(1, max_prefix))
    start_g = 0
    while start_g < len(cand_groups):
        sel_rows, sel_cands = [], []
        while start_g < len(cand_groups):
            row, cands = cand_groups[start_g]
            if sel_cands and len(sel_cands) + len(cands) > max(cand_limit, len(cands)):
                break
            sel_rows.extend([row] * len(cands))
            sel_cands.extend(cands)
            start_g += 1
        cand_cache = cache.select(sel_rows)
        suffixes = [suffix for _, suffix in sel_cands]
        s_reads = [len(suffix) - 1 for suffix in suffixes]
        parts = [[] for _ in sel_cands]
        s_step = max(1, chunk // len(sel_cands))
        for offset in range(0, max(s_reads, default=0), s_step):
            counts = [min(max(read - offset, 0), s_step) for read in s_reads]
            if not any(counts):
                break
            ids = _pack_rows(suffixes, offset, counts, device)
            scores, _ = model.extend(ids, cand_cache, counts)
            after_buf = _pack_rows(suffixes, offset + 1, counts, device)
            for row, count in enumerate(counts):
                if count:
                    parts[row].append(_figures(scores[row, :count].float(), after_buf[row, :count]))
        for (orig_idx, _), found_parts in zip(sel_cands, parts):
            arr = torch.cat(found_parts).cpu().numpy().astype(np.float32) if found_parts else np.zeros((0, len(MEASURES)), np.float32)
            results.append((orig_idx, arr))
    return results


@torch.no_grad()
def suffix_measures(model, windows: list[list[int]], starts: list[int]) -> list[dict]:
    """For each window i and start = starts[i] (>= 1), {name: array} of MEASURES
    for tokens starting at index start - 1 (predicting window[start:]), identical
    to measures(model, windows)[i][name][start - 1:]. Windows sharing the same
    prefix window[:start - 1] prefill that prefix once via Cache.select."""
    device = next(model.parameters()).device
    chunk = _eval_chunk(model, device)
    empty = np.zeros((0, len(MEASURES)), dtype=np.float32)
    found = [empty] * len(windows)

    plain_indices, plain_windows = [], []
    grouped: dict[tuple[int, ...], list[tuple[int, list[int]]]] = {}
    for idx, (window, start) in enumerate(zip(windows, starts)):
        start = max(int(start), 1)
        if len(window) <= start:
            continue
        p_len = start - 1
        if p_len == 0:
            plain_indices.append(idx)
            plain_windows.append(window)
        else:
            key = tuple(window[:p_len])
            grouped.setdefault(key, []).append((idx, window[p_len:]))

    if plain_windows:
        for idx, arr in zip(plain_indices, each_token(model, plain_windows, _figures, np.float32)):
            found[idx] = arr

    if grouped:
        items = [(list(prefix), cands) for prefix, cands in grouped.items()]
        items.sort(key=lambda pair: len(pair[0]))
        g_batches, cur = [], []
        for item in items:
            p_len = len(item[0])
            if cur and (len(cur) + 1) * p_len > chunk:
                g_batches.append(cur)
                cur = []
            cur.append(item)
        if cur:
            g_batches.append(cur)
        for g_batch in g_batches:
            batch_out = fitting(lambda part: _run_prefix_group_batch(model, part, chunk, device),
                                g_batch, len(g_batch), device)
            for orig_idx, arr in batch_out:
                found[orig_idx] = arr

    return [_unpack_measures(one) for one in found]


def run(spec, link, work: Path) -> int:
    config = ModelConfig(**spec["model"])
    device, named = select_device(), spec["kernels"]
    if capped := keep_to_gpu_memory(device):
        say(capped)
    if device.type == "cuda" or named:  # decided once, before the model loads
        try:
            chosen = kernels(device, named, loop_kv=config.loop_kv)
        except KernelUnavailable as error:
            say(f"KernelUnavailable: {error}", ERROR)
            return REFUSED
        say("attention: " + (f"{chosen.NAME} kernels" if chosen else "PyTorch (--kernels pytorch)" if named
                             else "PyTorch (neither TileLang nor Triton is installed)"))
    state = {}
    for name, offer in spec["weights"].items():
        path = download(link, offer, work / "weights" / name)
        state.update(load_file(path))
        path.unlink()
    model = WPT(config)
    model.load_state_dict(state)
    del state
    precision.quantized(model, spec.get("precision") or {})
    model = unrecorded(model.to(device))
    model.eval()
    where, done = describe(device), threading.Event()
    writing = Writing(link)

    def answer(header, body):
        return {"tokens": written(model, header["prompts"], header["steps"], header["seeds"],
                                  temperature=header["temperature"], top_k=header["top_k"], stops=header["stops"])}, b""

    def windows_of(header, body):
        tokens, windows, start = np.frombuffer(body, dtype="<u4"), [], 0
        for length in header["lengths"]:
            windows.append(tokens[start:start + length].tolist())
            start += length
        return windows

    def scored(header, body):
        return {}, b"".join(found.astype("<f4").tobytes() for found in losses(model, windows_of(header, body)))

    def ranked(header, body):
        return {}, b"".join(found.astype("<u4").tobytes() for found in ranks(model, windows_of(header, body)))

    def measured(header, body):
        found = measures(model, windows_of(header, body))
        return {}, b"".join(one[name].astype("<f4").tobytes() for one in found for name in MEASURES)

    def suffix_measured(header, body):
        found = suffix_measures(model, windows_of(header, body), header["starts"])
        return {}, b"".join(one[name].astype("<f4").tobytes() for one in found for name in MEASURES)

    def healthy(header, body):
        return {"health": inner.health(model, windows_of(header, body))}, b""

    def end(header, body):
        done.set()

    with writing(model):
        link.handlers.update({"model.written": answer, "model.losses": scored, "model.ranks": ranked,
                              "model.measures": measured, "model.suffix_measures": suffix_measured,
                              "model.health": healthy, "eval.end": end})
        call(link, "ready", device=where)
        link.serve(until=done.is_set)
    return 0
