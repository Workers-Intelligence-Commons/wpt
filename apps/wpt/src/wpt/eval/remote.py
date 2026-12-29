"""The model of a model folder, on a gpu worker: what a test asks of the model goes through the link, and the
tests, which hold the tokenizer, the dock and the sandboxes, run here.

    with Remote(folder, environ, log, kernels) as model:
                                                the first gpu worker WPT_GPU_WORKERS lists, or
                                                a local one, loaded with the folder's weights
        model.config                            the model's config (wpt_model.ModelConfig)
        model.device                            where the worker runs it, in words
        model.generator(seed)                   a new seeded generator there: its number
        model.writer(prompt, rows, *, temperature, top_k, stops, routes=False, generator=None)
                                                a writer, as wpt_inference.Writer writes
        model.written(prompts, steps, seeds=None, *, temperature=None, top_k=None, stops=())
                                                the tokens written after each of prompts, side by
                                                side: the likeliest, or each row drawn from its own
                                                seed (wpt_worker.evaluation.written)
        model.losses(windows)                   the next-token loss of each token of each window
                                                after its first (wpt_worker.evaluation.losses)
        model.ranks(windows)                    the rank of each token of each window after its
                                                first among the model's scores at its place
                                                (wpt_worker.evaluation.ranks)
        model.measures(windows)                 for each window, {name: array} of each figure of
                                                wpt_worker.evaluation.MEASURES (loss, rank, entropy,
                                                top_probability) of each token after its first, one pass
        model.health(windows)                   what the model's parts do while reading the windows
                                                (wpt_worker.health)

kernels names what computes the model's attention there (one of
wpt_model.kernels.FORMS, or None to choose): a form that cannot work on the
worker ends the job before the model loads, and the block raises LinkError.

wpt_worker.evaluation.Served has the same names for a model in this
process. The worker's job (wpt_worker.evaluation) runs on its own thread
while the tests use the model; the manager sends it the checkout and the
folder's weight files, which it reads over the link, and ends it when the
block ends. Of several gpu workers, only the first is used.
"""

import shutil
import tempfile
import threading
from dataclasses import asdict
from pathlib import Path

import numpy as np

from wpt_orders import Orders
from wpt_model import ModelConfig, weight_files
from wpt_model.checkpoint import CONFIG_NAME
from wpt_model import precision
from wic_utils.lines import say
from wpt_worker.link import LinkError
from wpt_worker.evaluation import MEASURES
from wpt_worker.manager import WORKERS, Files, NoCheckout, code_root, keys, start_workers
from wpt_worker.writing import RemoteWriter, worker_generator


class WorkerError(Exception):
    """The settings name no usable gpu worker, or there is no checkout to
    send it."""


class Remote:
    def __init__(self, folder, environ, log=say, kernels=None):
        self.folder, self.environ, self.log, self.kernels = Path(folder), environ, log, kernels
        self.config = ModelConfig.load(self.folder / CONFIG_NAME)
        self.worker = self.channel = self.thread = self.files = None
        self.device = None
        self.ready, self.code, self.error = threading.Event(), None, None

    def __enter__(self):
        try:
            first = keys(self.environ)[:1]  # no key: start_workers makes a local worker
        except ValueError as error:
            raise WorkerError(str(error)) from None
        workers = start_workers({**self.environ, WORKERS: " ".join(str(key) for key in first)}, log=self.log)
        self.worker = workers[0]
        try:
            try:
                root = code_root()
            except NoCheckout as error:
                raise WorkerError(str(error)) from None
            self.worker.send_checkout(Orders(root).data_folder(), root)
            self.files = Files(Path(tempfile.mkdtemp(prefix="wpt-eval-link-")))
            weights = {name: self.files.offer(self.folder / name) for name in weight_files(self.folder)}
            spec = {"task": "wpt-eval", "model": asdict(self.config), "weights": weights,
                    "kernels": self.kernels, "precision": precision.read(self.folder)}
            self.thread = threading.Thread(target=self._serve, args=(spec,), name="eval-job", daemon=True)
            self.thread.start()
            while not self.ready.wait(0.2):
                if not self.thread.is_alive():
                    raise self.error or LinkError(f"{self.worker}: the job ended with exit code {self.code} before "
                                                  "the model was loaded")
            self.log(f"device: {self.device}")
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def close(self):
        if self.thread is not None and self.thread.is_alive():
            try:
                if self.channel is not None:
                    self.worker.call(self.channel, "eval.end")
            except LinkError:
                pass
            self.thread.join(60)
            if self.thread.is_alive():
                self.worker.stop()
                self.thread.join(60)
        if self.worker is not None:
            self.worker.close()
            self.worker = None
        if self.files is not None:
            shutil.rmtree(self.files.folder, ignore_errors=True)
            self.files = None

    def generator(self, seed: int) -> int:
        return worker_generator(self.worker, self.channel, seed)

    def writer(self, prompt, rows=1, *, temperature, top_k, stops, routes=False, generator=None) -> RemoteWriter:
        return RemoteWriter(self.worker, self.channel, prompt, rows, temperature=temperature, top_k=top_k,
                            stops=stops, routes=routes, generator=generator)

    def written(self, prompts, steps, seeds=None, *, temperature=None, top_k=None, stops=()):
        header, _ = self.worker.call(self.channel, "model.written", prompts=[list(row) for row in prompts],
                                     steps=steps, seeds=None if seeds is None else list(seeds),
                                     temperature=temperature, top_k=top_k, stops=list(stops))
        return header["tokens"]

    def losses(self, windows) -> list[np.ndarray]:
        return self._each_token("model.losses", windows, "<f4", np.float32)

    def ranks(self, windows) -> list[np.ndarray]:
        return self._each_token("model.ranks", windows, "<u4", np.int32)

    def measures(self, windows) -> list[dict]:
        lengths = [len(window) for window in windows]
        body = np.concatenate([np.asarray(window, dtype="<u4") for window in windows]).tobytes() if windows else b""
        _, found = self.worker.call(self.channel, "model.measures", body, lengths=lengths)
        values, start, parts = np.frombuffer(found, dtype="<f4"), 0, []
        for length in lengths:
            count, one = max(length - 1, 0), {}
            for name in MEASURES:
                part = values[start:start + count]
                one[name] = part.astype(np.int32) if name == "rank" else part.astype(np.float32)
                start += count
            parts.append(one)
        return parts

    def suffix_measures(self, windows, starts) -> list[dict]:
        lengths = [len(window) for window in windows]
        starts = [max(int(s), 1) for s in starts]
        body = np.concatenate([np.asarray(window, dtype="<u4") for window in windows]).tobytes() if windows else b""
        _, found = self.worker.call(self.channel, "model.suffix_measures", body, lengths=lengths, starts=starts)
        values, pos, parts = np.frombuffer(found, dtype="<f4"), 0, []
        for length, s in zip(lengths, starts):
            count, one = max(length - s, 0), {}
            for name in MEASURES:
                part = values[pos:pos + count]
                one[name] = part.astype(np.int32) if name == "rank" else part.astype(np.float32)
                pos += count
            parts.append(one)
        return parts

    def health(self, windows) -> dict:
        lengths = [len(window) for window in windows]
        body = np.concatenate([np.asarray(window, dtype="<u4") for window in windows]).tobytes() if windows else b""
        header, _ = self.worker.call(self.channel, "model.health", body, lengths=lengths)
        return header["health"]

    def _each_token(self, name, windows, sent, dtype) -> list[np.ndarray]:
        """One number for each token of each window after its first, as the job's call name gives it."""
        lengths = [len(window) for window in windows]
        body = np.concatenate([np.asarray(window, dtype="<u4") for window in windows]).tobytes() if windows else b""
        _, found = self.worker.call(self.channel, name, body, lengths=lengths)
        values, start, parts = np.frombuffer(found, dtype=sent), 0, []
        for length in lengths:
            count = max(length - 1, 0)
            parts.append(values[start:start + count].astype(dtype))
            start += count
        return parts

    def _serve(self, spec):
        """The job's requests, answered until it ends."""
        handlers = {**self.files.handlers(), "ready": self._ready}
        try:
            self.code = self.worker.run(spec, handlers)
        except LinkError as error:
            self.error = error

    def _ready(self, header, body):
        self.device, self.channel = header["device"], header["channel"]
        self.ready.set()
