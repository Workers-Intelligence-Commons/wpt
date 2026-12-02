"""wpt-eval's model as a gpu worker's job (docs/machines.md, "Evaluation"):
the part of an evaluation that needs the GPUs. The wpt manager runs the
tests, which hold the tokenizer, the dock, the sandboxes and the model
folder; the job holds the model and answers what the tests ask of it,
through the link. It deals only in token ids, as every job does.

The manager's spec holds the model's config, the weight files it offers
and the form of the attention it names (spec["kernels"], one of
wpt_model.kernels.FORMS, or None); the job decides the attention's form
first, as wpt train's does (docs/model.md, "Attention"), and a form that
cannot work here ends it with exit code 2 and the reason on its standard
error. It then downloads the files (checked against their sha256), loads the
model on the machine's best device in eval mode, tells the manager it is
ready, and then answers until the manager ends it:

    generator.new, writer.start, writer.write
                                 a seeded generator and the writers on the model
                                 (wpt_worker.writing)
    model.greedy                 the tokens the model writes greedily after each of several
                                 prompts of one length (greedy())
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
greedy, losses, ranks, measures and health): a test cannot tell where the
model is.
"""

import threading
from contextlib import contextmanager

import numpy as np
from pathlib import Path

import torch
from safetensors.torch import load_file

from wpt_model import WPT, ModelConfig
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
    is one on a gpu worker's), greedy(), losses() and ranks()."""

    def __init__(self, model):
        self.model, self.config = model, model.config
        self.device = describe(next(model.parameters()).device)
        self.writers = Writers(model)

    def generator(self, seed: int) -> int:
        return self.writers.new_generator(seed)

    def writer(self, prompt, rows=1, *, temperature, top_k, stops, routes=False, generator=None) -> LocalWriter:
        return LocalWriter(self.writers, prompt, rows, temperature=temperature, top_k=top_k, stops=stops,
                           routes=routes, generator=generator)

    def greedy(self, prompts: list[list[int]], steps: int) -> list[list[int]]:
        return greedy(self.model, prompts, steps)

    def losses(self, windows: list[list[int]]) -> list[np.ndarray]:
        return losses(self.model, windows)

    def ranks(self, windows: list[list[int]]) -> list[np.ndarray]:
        return ranks(self.model, windows)

    def measures(self, windows: list[list[int]]) -> list[dict]:
        return measures(self.model, windows)

    def health(self, windows: list[list[int]]) -> dict:
        return inner.health(self.model, windows)


def greedy(model, prompts: list[list[int]], steps: int) -> list[list[int]]:
    """The tokens model writes after each of prompts (token lists of one
    length), steps of them, always taking the likeliest, through the
    model's generation cache (docs/model.md, "Generation"), as wpt chat
    writes: the prompt read once, then each token alone. On a GPU, the
    first prompt is written alone, and what it took at most sizes how many
    are written together after it: as many as fit in half of the memory
    free then (fitting)."""
    if not prompts:
        return []
    device = next(model.parameters()).device
    if device.type != "cuda":
        return _greedy(model, prompts, steps)
    torch.cuda.reset_peak_memory_stats(device)
    held = torch.cuda.memory_allocated(device)
    first = fitting(lambda part: _greedy(model, part, steps), prompts[:1], 1, device, model)
    one = max(torch.cuda.max_memory_allocated(device) - held, 1)
    free, _ = torch.cuda.mem_get_info(device)
    rows = max(1, (free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)) // 2 // one)
    return first + fitting(lambda part: _greedy(model, part, steps), prompts[1:], rows, device, model)


@contextmanager
def unrecorded(model):
    """extend reads as it comes within, recording no CUDA graph
    (wpt_model.read_graphs): a recording keeps one pass's memory, its
    scores included, for as long as the model lives, one per shape of
    reading, and a pass of many tokens gains little from it. The
    recordings made before stay."""
    graphs, model.read_graphs = model.read_graphs, None
    try:
        yield
    finally:
        model.read_graphs = graphs


def forget_recordings(model):
    """Free the CUDA graphs extend recorded (wpt_model.read_graphs): they
    are recorded again as the readings come."""
    if getattr(model, "read_graphs", None) is not None:
        model.read_graphs = type(model.read_graphs)()


@torch.no_grad()
def _greedy(model, prompts: list[list[int]], steps: int) -> list[list[int]]:
    """The prompts read as they come, then each token through the recorded
    readings, one shape per number of rows."""
    ids = torch.tensor(prompts, device=next(model.parameters()).device)
    cache, written = model.new_cache(len(prompts)), []
    with unrecorded(model):
        scores, _ = model.extend(ids, cache)
    for step in range(steps):
        token = scores[:, -1, :].argmax(dim=-1, keepdim=True)
        written.append(token)
        if step + 1 < steps:
            scores, _ = model.extend(token, cache)
    return torch.cat(written, dim=1).tolist() if written else [[] for _ in prompts]


def fitting(run, items: list, rows: int, device, model=None) -> list:
    """run(part) over items, rows of them at a time: a part that runs out
    of the GPU's memory is run again in halves, and so on, after the
    model's recorded readings are freed (forget_recordings), so a test goes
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
        if model is not None:
            forget_recordings(model)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if len(part) == 1:
            free, total = torch.cuda.mem_get_info(device) if device.type == "cuda" else (0, 0)
            raise torch.OutOfMemoryError(
                f"one item alone does not fit in {describe(device)}'s memory ({free / 2 ** 30:.2f} GiB free "
                f"of {total / 2 ** 30:.2f} GiB): {lacked}")
        rows = max(1, len(part) // 2)
    return found


LOSS_CHUNK = 4096  # tokens read in one pass, over every row: the scores of one pass are LOSS_CHUNK x vocab_size


def batches(windows: list[list[int]]) -> list[list[int]]:
    """The windows' numbers in batches read together: by length, as many in
    a batch as keep the rows times the longest's tokens read within
    LOSS_CHUNK; a window longer than that alone."""
    found, current = [], []
    for number in sorted(range(len(windows)), key=lambda number: len(windows[number])):
        read = max(len(windows[number]) - 1, 1)  # the longest of the batch so far: they come by length
        if current and (len(current) + 1) * read > LOSS_CHUNK:
            found.append(current)
            current = []
        current.append(number)
    return found + [current] if current else found


@torch.no_grad()
def each_token(model, windows: list[list[int]], measure, dtype) -> list[np.ndarray]:
    """For each window (token ids), measure(scores, tokens) of each of its
    tokens after the first, from the model's scores read with only the
    window's earlier tokens before it: one fewer than the window, of dtype.
    The windows are read through the model's generation cache (docs/model.md,
    "Generation"), several as the rows of one cache (batches), each row its
    own number of tokens, at most LOSS_CHUNK tokens over the rows in one
    pass, a longer window LOSS_CHUNK tokens at a time, so the scores held at
    once stay LOSS_CHUNK x vocab_size whatever the windows' lengths. The
    passes are not recorded (unrecorded): their shapes change from one
    batch to the next."""
    with unrecorded(model):
        return _each_token(model, windows, measure, dtype)


@torch.no_grad()
def _each_token(model, windows, measure, dtype):
    device, found = next(model.parameters()).device, [np.zeros(0, dtype)] * len(windows)
    for batch in batches(windows):
        reads = [len(windows[number]) - 1 for number in batch]  # every token but the last is read
        cache, parts = model.new_cache(len(batch)), [[] for _ in batch]
        for start in range(0, max(reads), LOSS_CHUNK):
            counts = [min(max(read - start, 0), LOSS_CHUNK) for read in reads]
            ids = torch.zeros(len(batch), max(counts), dtype=torch.long, device=device)
            for row, (number, count) in enumerate(zip(batch, counts)):
                ids[row, :count] = torch.tensor(windows[number][start:start + count], dtype=torch.long)
            scores, _ = model.extend(ids, cache, counts)
            for row, (number, count) in enumerate(zip(batch, counts)):
                if count:
                    after = torch.tensor(windows[number][start + 1:start + count + 1], dtype=torch.long, device=device)
                    parts[row].append(measure(scores[row, :count].float(), after))
        for number, found_parts in zip(batch, parts):
            if found_parts:
                found[number] = torch.cat(found_parts).cpu().numpy().astype(dtype)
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
    return [{name: (one.reshape(-1, len(MEASURES))[:, column].astype(np.int32 if name == "rank" else np.float32))
             for column, name in enumerate(MEASURES)} for one in found]


def run(spec, link, work: Path) -> int:
    config = ModelConfig(**spec["model"])
    device, named = select_device(), spec["kernels"]
    if capped := keep_to_gpu_memory(device):
        say(capped)
    if device.type == "cuda" or named:  # decided once, before the model loads (docs/model.md, "Attention")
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
    model = model.to(device)
    model.eval()
    where, done = describe(device), threading.Event()
    writing = Writing(link)

    def answer(header, body):
        return {"tokens": greedy(model, header["prompts"], header["steps"])}, b""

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

    def healthy(header, body):
        return {"health": inner.health(model, windows_of(header, body))}, b""

    def end(header, body):
        done.set()

    with writing(model):
        link.handlers.update({"model.greedy": answer, "model.losses": scored, "model.ranks": ranked,
                              "model.measures": measured, "model.health": healthy, "eval.end": end})
        call(link, "ready", device=where)
        link.serve(until=done.is_set)
    return 0
