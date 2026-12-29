"""The model of an evaluation on a gpu worker: the worker runs here, on the CPU, as a process of its own
that the manager's side reaches over the link."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from wpt.eval import main
from wpt.eval.remote import Remote
from wpt_model import load_model
from wpt_tokenizer import END
from wic_utils.lines import bare
from wpt_worker import evaluation
from wpt_worker.evaluation import Served
from wpt_worker.link import Key

pytestmark = pytest.mark.usefixtures("on_the_cpu")
PROMPTS = [[END, 5, 6, 7, 8], [END, 9, 10, 11, 12], [END, 13, 14, 15, 16]]


def test_the_model_on_a_gpu_worker_writes_what_the_same_model_in_this_process_writes(trained):
    # the weights cross the link as files, the worker loads them, and what
    # the tests ask (greedy tokens, a writer on a seeded generator) comes back as tokens
    local = Served(load_model(trained.folder))
    assert local.model.read_graphs is None  # no CUDA graph recorded: generation's shapes grow with every token
    with Remote(trained.folder, dict(os.environ)) as remote:
        assert remote.config == local.config and remote.device == local.device
        assert remote.written(PROMPTS, 6) == local.written(PROMPTS, 6)
        settings = {"temperature": 0.8, "top_k": 40, "stops": [END]}
        assert remote.written(PROMPTS, 6, [1, 2, 3], **settings) == local.written(PROMPTS, 6, [1, 2, 3], **settings)
        windows = [[END, *range(5, 30)], [END, 7]]  # the held-out-loss test's windows cross the link as token ids
        for far, near in zip(remote.losses(windows), local.losses(windows)):
            np.testing.assert_allclose(far, near, rtol=1e-6)
        [written] = local.written([PROMPTS[0]], 4)
        windows.append(PROMPTS[0] + written)
        far, near = remote.ranks(windows), local.ranks(windows)
        assert [list(one) for one in far] == [list(one) for one in near]
        assert list(far[2][len(PROMPTS[0]) - 1:]) == [1] * 4  # a token written greedily is the likeliest
        assert all(len(one) == len(window) - 1 and one.min() >= 1 for one, window in zip(far, windows))
        far = remote.writer(PROMPTS[0], 2, generator=remote.generator(7), **settings)
        near = local.writer(PROMPTS[0], 2, generator=local.generator(7), **settings)
        for _ in range(3):  # the generator goes on from where it was, one writer after the other
            assert far.write({}, {0: 5, 1: 5}) == near.write({}, {0: 5, 1: 5})
        far = remote.writer(PROMPTS[1], 1, generator=remote.generator(7), **settings)
        near = local.writer(PROMPTS[1], 1, generator=local.generator(7), **settings)
        assert far.write({}, {0: 8}) == near.write({}, {0: 8})
        assert remote.worker is not None
    assert remote.worker is None  # the job ended and the link closed with the block


def test_windows_read_together_and_in_chunks_get_the_losses_and_ranks_each_gets_alone(trained, monkeypatch):
    # windows of many lengths, read as the rows of one cache in batches of at
    # most 24 tokens a pass, a longer window 24 tokens at a time: each
    # window's losses and ranks are those of the model's forward pass over
    # it alone
    monkeypatch.setattr(evaluation, "LOSS_CHUNK", 24)
    model = load_model(trained.folder)
    generator = torch.Generator().manual_seed(0)
    windows = [[END] + torch.randint(model.config.vocab_size, (n,), generator=generator).tolist()
               for n in (0, 1, 3, 7, 7, 11, 5, 40, 2, 60)]
    assert len(evaluation.batches(windows)) < len(windows) - 2  # some read together, the two longest alone
    losses, ranks = evaluation.losses(model, windows), evaluation.ranks(model, windows)
    for window, loss, rank in zip(windows, losses, ranks):
        assert len(loss) == len(rank) == len(window) - 1
        if len(window) < 2:
            continue
        with torch.no_grad():
            scores = model(torch.tensor([window[:-1]]))[0].float()
        after = torch.tensor(window[1:])
        expected = torch.nn.functional.cross_entropy(scores, after, reduction="none")
        np.testing.assert_allclose(loss, expected.numpy(), atol=1e-4)
        assert list(rank) == (1 + (scores > scores.gather(1, after[:, None])).sum(1)).tolist()


def test_prompts_of_many_lengths_written_side_by_side_write_what_each_writes_alone(trained):
    # greedy rows are each prompt's likeliest tokens; a sampled row draws from its own seed, so it writes the
    # same tokens beside any others; a row ends at its first stop token, the others go on
    model = load_model(trained.folder)
    generator = torch.Generator().manual_seed(0)
    prompts = [[END] + torch.randint(model.config.vocab_size, (n,), generator=generator).tolist()
               for n in (0, 4, 1, 9, 4, 20)]
    together = evaluation.written(model, prompts, 7)
    assert together == [evaluation.written(model, [prompt], 7)[0] for prompt in prompts]
    assert all(len(one) == 7 for one in together)
    settings = {"temperature": 0.8, "top_k": 40, "stops": []}
    seeds = [11, 12, 13, 14, 15, 16]
    drawn = evaluation.written(model, prompts, 7, seeds, **settings)
    assert drawn == [evaluation.written(model, [prompt], 7, [seed], **settings)[0]
                     for prompt, seed in zip(prompts, seeds)]
    assert drawn != evaluation.written(model, prompts, 7, [seed + 1 for seed in seeds], **settings)
    assert evaluation.written(model, prompts, 7, seeds, temperature=1.0, top_k=1) == together  # one token left
    stop = together[3][2]
    stopped = evaluation.written(model, prompts, 7, stops=[stop])
    for one, free in zip(stopped, together):
        assert one == (free[:free.index(stop) + 1] if stop in free else free)


def test_a_writer_stops_at_a_stop_token_and_at_its_limit(trained):
    with Remote(trained.folder, dict(os.environ)) as remote:
        [free] = remote.written([PROMPTS[0]], 6)
        stop = free[2]
        written = remote.writer(PROMPTS[0], 1, temperature=1.0, top_k=1, stops=[stop]).write({}, {0: 6})
        assert written == {0: free[:free.index(stop) + 1]}
        assert remote.writer(PROMPTS[0], 1, temperature=1.0, top_k=1, stops=[]).write({}, {0: 3}) == {0: free[:3]}


def start_worker(stack, tmp_path, name) -> Key:
    process = subprocess.Popen([sys.executable, "-m", "wpt_worker", "--local"], stdout=subprocess.PIPE, text=True,
                               env={**os.environ, "WPT_WORKER_FOLDER": str(tmp_path / name)})
    stack.callback(process.wait, 120)
    stack.callback(process.stdout.close)
    return Key.parse(bare(process.stdout.readline()))


def test_the_command_uses_the_first_gpu_worker_listed_and_reaches_no_other(trained, tmp_path, monkeypatch):
    from contextlib import ExitStack

    test = tmp_path / "where.py"
    test.write_text("from wpt.eval import Result\n\ndef run(context):\n"
                    "    return Result({'device': context.device}, 'ran on ' + context.device)\n")
    with ExitStack() as stack:
        key = start_worker(stack, tmp_path, "first")
        nobody = Key("127.0.0.1", 1, "0" * 64, "nobody")  # not running: reaching it would fail the run
        monkeypatch.setenv("WPT_GPU_WORKERS", f"{key} {nobody}")
        main(["--battery", "pretraining", str(trained.folder), str(test)])
    result = json.loads((trained.folder / "evals" / "where.json").read_text())
    assert result["data"]["device"] == result["device"] and result["device"]


def test_a_number_of_gpu_workers_to_rent_is_refused_before_anything_runs(trained, tmp_path, monkeypatch):
    monkeypatch.setenv("WPT_GPU_WORKERS", "2")
    with pytest.raises(SystemExit, match="WorkerError: WPT_GPU_WORKERS=2: a number of gpu workers to rent"):
        main(["--battery", "pretraining", str(trained.folder)])
    assert not (trained.folder / "evals").exists()


def test_kernels_named_that_cannot_work_on_the_gpu_worker_refuse_the_evaluation_before_it_runs(trained, tmp_path,
                                                                                             monkeypatch, capsys):
    # a named form is the one that runs or the
    # run stops with the reason; here a worker with no GPU asked for Triton's
    # kernels, before the model is loaded and before any test. A name that is
    # no form is refused too
    test = tmp_path / "ran.py"
    test.write_text("from wpt.eval import Result\n\ndef run(context):\n    return Result({}, 'ran')\n")
    with pytest.raises(SystemExit) as refused:
        main(["--battery", "pretraining", str(trained.folder), str(test), "--kernels", "triton"])
    assert refused.value.code != 0
    captured = capsys.readouterr()
    assert "KernelUnavailable: Triton kernels run on a GPU, and this process runs on cpu" in captured.out + captured.err
    assert not (trained.folder / "evals" / "ran.json").exists()

    monkeypatch.setenv("WPT_KERNELS", "fast")
    with pytest.raises(SystemExit) as refused:
        main(["--battery", "pretraining", str(trained.folder), str(test)])
    assert refused.value.code == 2 and "WPT_KERNELS='fast': not one of tilelang, triton, pytorch" in \
        capsys.readouterr().err
    assert not (trained.folder / "evals" / "ran.json").exists()


def test_the_kernels_named_pytorch_are_carried_to_the_job_and_the_model_still_writes(trained):
    with Remote(trained.folder, dict(os.environ), kernels="pytorch") as remote:
        assert remote.written(PROMPTS, 3) == Served(load_model(trained.folder)).written(PROMPTS, 3)


def test_a_part_that_runs_out_of_memory_is_run_again_in_halves_and_one_item_alone_fails_at_once():
    tried = []

    def run(part):  # more than 2 items at once do not fit; the item 7 never fits
        tried.append(len(part))
        if len(part) > 2 or 7 in part:
            raise torch.OutOfMemoryError("too big")
        return [one * 10 for one in part]

    assert evaluation.fitting(run, [1, 2, 3, 4, 5], 4, torch.device("cpu")) == [10, 20, 30, 40, 50]
    assert tried == [4, 2, 2, 1]  # halved once, then the smaller parts go on
    with pytest.raises(torch.OutOfMemoryError, match="one item alone does not fit in cpu's memory"):
        evaluation.fitting(run, [6, 7, 8], 2, torch.device("cpu"))


def test_a_model_recorded_at_4_bits_is_measured_with_its_weights_at_4_bits(trained, tmp_path):
    # the worker rounds the weights to the precision the folder records before it answers, so the losses are
    # those of the model as it ships
    import shutil
    from wpt_model import precision
    folder = tmp_path / "coarse"
    shutil.copytree(trained.folder, folder)
    (folder / precision.FILE).write_text(json.dumps({"body": 4}), encoding="utf-8")
    coarse = Served(precision.quantized(load_model(folder), {"body": 4}))
    full = Served(load_model(trained.folder))
    windows = [[END, *range(5, 30)]]
    with Remote(folder, dict(os.environ)) as remote:
        [far] = remote.losses(windows)
    np.testing.assert_allclose(far, coarse.losses(windows)[0], rtol=1e-6)
    assert not np.allclose(far, full.losses(windows)[0])


def test_suffix_measures_matches_full_measures_with_shared_prefixes_and_remote(trained, monkeypatch):
    # shared-prefix suffix scoring (local and over the worker link) matches full measures sliced at [start - 1:]
    monkeypatch.setattr(evaluation, "LOSS_CHUNK", 24)
    model = load_model(trained.folder)
    gen = torch.Generator().manual_seed(7)
    vocab = model.config.vocab_size
    p_short = [END] + torch.randint(vocab, (9,), generator=gen).tolist()
    p_long = [END] + torch.randint(vocab, (45,), generator=gen).tolist()
    windows = [
        p_short + [3, 4],
        p_short + [5, 6, 7],
        p_long + [8, 9],
        p_long + [10, 11, 12, 13],
        [END, 2, 3, 4, 5],  # start == 1 (pair-like, no prefix)
        [END, 6],  # empty suffix when start == 2
    ]
    starts = [len(p_short), len(p_short), len(p_long), len(p_long), 1, 2]
    full = evaluation.measures(model, windows)
    got = evaluation.suffix_measures(model, windows, starts)
    assert len(got) == len(windows)
    for idx, (f, g, s, w) in enumerate(zip(full, got, starts, windows)):
        expected_len = max(len(w) - s, 0)
        for name in evaluation.MEASURES:
            assert len(g[name]) == expected_len, f"window {idx} {name}"
            if expected_len:
                if name == "rank":
                    assert list(g[name]) == list(f[name][s - 1:])
                else:
                    np.testing.assert_allclose(g[name], f[name][s - 1:], atol=1e-4, rtol=1e-4)

    with Remote(trained.folder, dict(os.environ)) as remote:
        far = remote.suffix_measures(windows, starts)
    for f, g in zip(got, far):
        for name in evaluation.MEASURES:
            if name == "rank":
                assert list(g[name]) == list(f[name])
            else:
                np.testing.assert_allclose(g[name], f[name], atol=1e-5, rtol=1e-5)
