"""wpt train's side of the links to its gpu workers:
what the workers' training jobs (wpt_worker.training) ask, answered from
the manager's dock, record, checkpoint and tokenizer. Each worker's link
is served on a thread of its own (wpt_worker.manager.run_jobs); the
answers are the same for every worker, and only the run's main process
(on worker 0) asks ready, checkpoint.*, point.save, step.done and finished.

    ready             the job's device, processes, libraries' versions and pass-time setup; answered
                      with the plan: each step's fingerprint (on this side's code,
                      wpt_utils.programs.code: the checkout the worker runs), the steps reused, the state the
                      run starts from (the last reused step's), or with none reused the weights of the
                      order's start model, the scheduler's pass times to replay
    file.offer        a file of the run's corpus or of a state it starts from; a shard's offer
                      starts copying the shard after it in the corpus, which the job reads next
    record.*          a file of the run's record folder (read, write, append), and only of it;
                      flush: the lines the manager's dock holds back, sent
    checkpoint.*      the run's checkpoint: exists, load, save (a file the job sent), remove
    point.save        a point of a step (--points-every): its state file (step, update, FLOPs, weights), kept
                      in the link's folder until the model folder is written (points)
    env.call          a method of a step's environment part on the manager (the part made by
                      the step's first call from a process of a worker, dropped when the
                      step ends)
    step.done         a step ended: its result kept (the checkpoint's state, or the state the
                      job sent with it, whose local copy stays in run.files until the next
                      step's end, for the model folder), the checkpoint removed
    finished          the drafter (none with --no-drafter) and the sample's token ids, once every step is done
    compile.*         the compile cache the dock keeps for the gpu worker's machine (compile_cache.py)
    file.range, upload.*   the files offered and sent (wpt_worker.manager.Files)

wpt_worker.writing.RemoteWriter is the writer an environment's manager
part gets (Context.writer): the model on the gpu worker writes its tokens.
"""

import collections
import concurrent.futures
import functools
import json
import os
import threading
from dataclasses import asdict
from pathlib import Path

from wpt_inference import replayed_costs
from wpt_services import dock as dock_api
from wpt_telemetry import RecordError
from wpt_training import Context, FolderCheckpoint, load_state
from wpt_utils.lines import ERROR, say
from wpt_utils.programs import code
from wpt_worker.writing import RemoteWriter

from .compile_cache import CompileCaches
from .unfinished import as_left


CHECKPOINT_FOLDER = "checkpoint"  # the folder of the model folder an unfinished step's checkpoint lies in


def _reference(value: dict) -> dict:
    return {"key": value["key"], "sha256": value["sha256"]}


def named_files(value) -> dict[str, dict]:
    """{sha256: its reference {"key", "sha256"}} of every file a corpus's
    record refers to, shards included."""
    if isinstance(value, dict):
        if set(value) >= {"key", "sha256"}:
            return {value["sha256"]: _reference(value)}
        return {sha: file for part in value.values() for sha, file in named_files(part).items()}
    if isinstance(value, list):
        return {sha: file for part in value for sha, file in named_files(part).items()}
    return {}


def _shard_lists(record) -> list[list[dict]]:
    """Each list of shards of a corpus's record: each kind's, the held-out part's."""
    return list(record.get("shards", {}).values()) + [(record.get("held_out") or {}).get("shards", [])]


def following_shards(record) -> dict[str, dict]:
    """{sha256 of a shard: the reference of the shard after it} in each list
    of shards of a corpus's record, the order a token file reads them in."""
    return {one["sha256"]: _reference(after) for shards in _shard_lists(record)
            for one, after in zip(shards, shards[1:])}


def shard_files(record) -> set[str]:
    """The sha256 of every shard of a corpus's record."""
    return {one["sha256"] for shards in _shard_lists(record) for one in shards}


class Training:
    """The answers to one run's jobs; see the module's docstring. run: what
    the caller knows of the run (wpt.train._train), workers: its gpu
    workers, refuse: the exception a refusal raises (its type's name is
    what the job hears)."""

    def __init__(self, run, workers, files, refuse, end=None):
        self.run, self.workers, self.files, self.refuse = run, workers, files, refuse
        # end(done): what the model folder reads once every step is done, read on a thread of its own from then
        # on, while the gpu worker trains the drafter (end())
        self.reads_end, self.reading_end, self.ending = end, None, None
        self.allowed = named_files(run.record)  # the files the gpu worker may ask for, by their sha256
        self.parts = {}  # (worker's number, channel, step number): the environment's part on the manager
        self.lock = threading.Lock()  # around self.parts, which every worker's thread changes
        self.plan = self.ready_found = self.finished = None
        self.done, self.outputs = list(run.done), {}
        self.offered = {}  # sha256: the reference of a file copied from the dock into the run's folder for the job
        self.copying = collections.defaultdict(threading.Lock)  # sha256: held while that file is copied, once
        # the shard after each one, copied from the dock on a thread of its own while the job reads the one offered
        self.following = following_shards(run.record)
        self.shards = shard_files(run.record)  # what the machine's file cache keeps (DockFiles.path, keep)
        self.ahead = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="wpt-train-ahead")
        self.started = set()  # sha256 of the files whose copy is started (or done)
        self.compiled = CompileCaches(run.dock, files, Path(files.folder) / "compile-cache", run.log)
        self.kept_here = False  # whether _keep_here kept a state the dock did not take
        self.points = []  # the state file of each point the job sent, in the order they came

    def handlers(self, worker) -> dict:
        """The answers to worker's job."""
        return {"ready": self._ready, "file.offer": self._file, "record.read": self._read,
                "record.write": self._write, "record.append": self._append, "record.flush": self._flush,
                "checkpoint.exists": self._exists,
                "checkpoint.load": self._load, "checkpoint.save": self._save, "checkpoint.remove": self._remove,
                "point.save": self._point,
                "env.call": functools.partial(self._environment, worker), "step.done": self._step_done,
                "finished": self._finished, **self.compiled.handlers(), **self.files.handlers()}

    def close(self):
        # a copy under way ends before its file is released, unless the run ends at once: its folder goes anyway
        self.ahead.shutdown(wait=not dock_api.stopped(), cancel_futures=True)
        if self.ending is not None:
            self.ending.shutdown(wait=False, cancel_futures=True)
        for file in self.offered.values():
            self.run.files.release(file)
        self.files.close()

    def _steps_done(self):
        """Every step is done: what the model folder reads starts on its own thread."""
        if self.reads_end is not None and self.reading_end is None:
            self.ending = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="wpt-train-end")
            self.reading_end = self.ending.submit(self.reads_end, list(self.done))

    def end(self):
        """What end(done) gave, read while the drafter trained, or now."""
        if self.reading_end is None:
            return self.reads_end(list(self.done))
        return self.reading_end.result()

    def _offer(self, file: dict) -> dict:
        """A file of the dock, offered to the job: fetched once, whole and
        checked against its sha256, into the run's own folder (run.files,
        several parts at once from an S3 dock), and read there by every
        worker's job; removed when the run ends. The shard after it starts
        copying on the thread `ahead`, so the dock's line keeps busy while
        the job copies and reads this one."""
        path = self._copy(file)
        after = self.following.get(file["sha256"])
        if after is not None:
            with self.lock:
                starting = after["sha256"] not in self.started
                self.started.add(after["sha256"])
            if starting:
                # a copy that fails here fails again, and says why, when the job asks for the file
                self.ahead.submit(self._copy, after)
        return self.files.offer(path, file["sha256"])

    def _copy(self, file: dict):
        """The run's local copy of a file of the dock, fetched once."""
        with self.lock:
            copying = self.copying[file["sha256"]]
            self.started.add(file["sha256"])
        with copying:  # however many workers, or the thread ahead, ask for it at once
            path = self.run.files.path(file, keep=file["sha256"] in self.shards)
            with self.lock:
                self.offered[file["sha256"]] = file
        return path

    def _ready(self, header, body):
        run, telemetry = self.run, self.run.telemetry
        self.ready_found = {"device": header["device"], "processes": header["processes"], "tools": header["tools"]}
        costs = None
        if run.args.scheduler_costs:
            try:
                costs = replayed_costs(run.replayed, header["setup"])
            except ValueError as error:
                raise self.refuse(f"ValueError: {error}") from None
        run.setup, run.parameters = header["setup"], header["parameters"]
        processes = header["processes"]
        run.log(f"device: {header['device']}" + (f", {processes} processes" if processes > 1 else ""))
        trained_by, marks = as_left(run, code())  # the checkout this side sent the worker, or the one it continues
        telemetry.event("training.settings", order=run.order, model=asdict(run.model_config),
                        parameters=run.parameters, device=header["device"], processes=processes,
                        strategy={"name": run.strategy_file.name, "file_sha256": run.strategy_file.sha256},
                        steps=[{**step.record(), "fingerprint": mark} for step, mark in zip(run.steps, marks)],
                        resume=run.args.resume, checkpoint=str(run.checkpoint), fingerprints_of=trained_by)
        kept = [run.results.found(mark) for mark in marks]
        reused = max((number for number, result in enumerate(kept, 1) if result), default=0)
        state = None
        if reused:
            run.kept_states.update(result["state"]["key"] for result in kept if result)
            found = kept[:reused]
            self.done = [{**result["about"], "result": result["result"], "reused": True} for result in found]
            telemetry.input(reused_steps={mark: result["result"] for mark, result in zip(marks, found)})
            for step, about in zip(run.steps, self.done):
                telemetry.event("training.step_reused", step=step.name, number=about["number"],
                                fingerprint=about["fingerprint"], result=about["result"])
                run.log(f"step {about['number']} {step.name}: reused, result {about['result'][:12]}")
            state = _reference(found[-1]["state"])
            self.allowed[state["sha256"]] = state
        self.marks, self.last_state = marks, state
        if reused == len(run.steps):
            self._steps_done()
        self.plan = {"marks": marks, "reused": reused, "state": None if state is None else self._offer(state),
                     "start": self._start() if not reused else None, "costs": costs}
        return self.plan, b""

    def _start(self):
        """The weights of the order's start model offered to the job: a
        file of the dock, or the local file --start named, its sha256
        checked when the job copies it; None without a start."""
        start = self.run.start
        if start is None:
            return None
        if "key" in start.weights:
            self.allowed[start.sha256] = start.weights
            return self._offer(start.weights)
        return self.files.offer(Path(start.weights["path"]), start.sha256)

    def _file(self, header, body):
        sha = header["sha"]
        if sha not in self.allowed:
            raise ValueError(f"file {sha} is not one of this run's: the gpu worker reads only the corpus's "
                             "files and the states the run starts from")
        return self._offer(self.allowed[sha]), b""

    def _folder(self, header):
        if header["folder"] != self.run.telemetry.folder:
            raise ValueError(f"{header['folder']} is not this run's record folder")
        return header["folder"]

    def _read(self, header, body):
        return {}, dock_api.read_record(self.run.dock, self._folder(header), header["name"])

    def _write(self, header, body):
        dock_api.write_record(self.run.dock, self._folder(header), header["name"], body)

    def _append(self, header, body):
        dock_api.append_record(self.run.dock, self._folder(header), header["name"], body)

    def _flush(self, header, body):
        dock_api.flush_records(self.run.dock)

    def _exists(self, header, body):
        return {"exists": self.run.checkpoint.exists()}, b""

    def _load(self, header, body):
        state, path = self.run.checkpoint_state(), self.run.checkpoint_file()
        if state is not None:
            self.allowed[state["sha256"]] = _reference(state)
            return self._offer(_reference(state)), b""
        if path is not None:
            return self.files.offer(path), b""
        return {"file": None}, b""

    def _save(self, header, body):
        path = self.files.received(header["upload"])
        try:
            self.run.checkpoint.save_file(path)
        except RecordError:  # saved all the same (Checkpoint.save)
            raise
        except BaseException:
            self._keep_here(path)
            raise
        finally:
            path.unlink(missing_ok=True)

    def _keep_here(self, path: Path):
        """The dock did not take the state at path, the furthest the run got: it becomes the checkpoint of the model
        folder, which the same command continues from without --run. One already there, of another run, stays, and
        the state goes beside the model folder."""
        out = Path(self.run.args.out)
        kept, named = FolderCheckpoint(out / CHECKPOINT_FOLDER), isinstance(self.run.checkpoint, FolderCheckpoint)
        if kept.exists() and not named and not self.kept_here:
            target = out.with_name(f"{out.name}-checkpoint-{path.name.lstrip('.')}.safetensors")
            how = (f"to go on from it, move it to {kept.path} once the checkpoint there is no longer needed, then run "
                   "the same command without --run and with --resume")
        else:
            target = kept.path
            how = ("the same command with --resume goes on from it" if named else
                   "the same command without --run and with --resume goes on from it")
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(path, target)  # the folder of the files sent is beside the model folder, on the same disk
        self.kept_here = True
        say(f"the dock did not take the run's last checkpoint: it is kept in {target}; {how}", ERROR)

    def _point(self, header, body):
        path = self.files.received(header["upload"])
        found = load_state(path, only=("step", "update"))
        # Known fault: the link's folder is removed when the run ends, so a run that stops before writing its model
        # folder loses its points, even when --resume continues it. A fix keeps them beside the checkpoint until the
        # model folder is written
        kept = Path(self.files.folder) / "points" / f"{found['step']}-{found['update']}.safetensors"
        kept.parent.mkdir(exist_ok=True)
        path.replace(kept)  # a job started again after a crash sends the same point again, in its place
        if kept not in self.points:
            self.points.append(kept)

    def _remove(self, header, body):
        self.run.checkpoint.remove()

    def _environment(self, worker, header, body):
        asked = json.loads(body)
        number, name = asked["number"], asked["name"]
        if name.startswith("_"):
            raise ValueError(f"{name}: not a method an environment's part offers")
        key = (self.workers.index(worker), header.get("channel"), number)
        with self.lock:
            part = self.parts.get(key)
        if part is None:
            run, step = self.run, self.run.steps[number - 1]
            context = Context(step.name, run.files, run.record, run.tokenizer, run.model_config, run.telemetry,
                              run.log, run.order["seed"], number,
                              writer=functools.partial(RemoteWriter, worker, header.get("channel")))
            part = step.start_manager(context)
            if part is None:
                raise ValueError(f"the environment of step {number} {step.name} has no part on the manager")
            with self.lock:
                # a process that starts the step again (after a crash) gets a new part, on a new channel:
                # the parts of the worker's earlier channels go
                self.parts = {found: value for found, value in self.parts.items()
                              if found[0] != key[0] or found[1] == key[1]}
                self.parts[key] = part
        return {}, json.dumps(getattr(part, name)(*asked["arguments"])).encode()

    def _step_done(self, header, body):
        run, about = self.run, json.loads(body)
        number = about["number"]
        step, mark = run.steps[number - 1], self.marks[number - 1]
        kept = {"number": number, **step.record(), "fingerprint": mark, **about["reached"],
                "learned": about["learned"]}
        # the job sent the step's last checkpoint with its end, unless the manager's checkpoint holds it
        path, state = (self.files.received(header["state"]) if header.get("state") is not None else None), None
        try:
            with run.telemetry.span("training.step_kept", step=step.name, number=number, fingerprint=mark) as span:
                if path is not None:
                    state = _reference(dock_api.put_content_from(run.dock, path))
                    # kept as its local copy: the model folder is written from the last one without fetching it
                    run.files.keep(state, path)
                else:
                    state = run.kept_state()
                if self.last_state is not None and self.last_state["sha256"] != state["sha256"]:
                    run.files.release(self.last_state)  # the state of the step before: no longer the folder's
                sha = run.results.keep(mark, state, kept)
                span.set(result=sha)
        except BaseException:
            if path is None:
                say(f"the dock did not take the result of step {number}; its last checkpoint stays in "
                    f"{run.checkpoint}, which the same command with --resume goes on from", ERROR)
            else:
                self._keep_here(path if path.exists() else run.files.path(state))
            raise
        finally:
            if path is not None:
                path.unlink(missing_ok=True)
        run.kept_states.add(state["key"])  # the checkpoint's record goes, its file stays as the step's state
        self.outputs[mark] = sha
        run.telemetry.output(step_results=self.outputs)
        self.done.append({**kept, "result": sha, "reused": False})
        self.last_state = state
        run.checkpoint.remove()  # the step's result is kept
        with self.lock:
            self.parts = {key: part for key, part in self.parts.items() if key[2] != number}
        if number == len(run.steps):
            self._steps_done()
        return {"result": sha}, b""

    def _finished(self, header, body):
        sent = header.get("drafter")  # none with --no-drafter
        self.finished = {**json.loads(body), "drafter": self.files.received(sent) if sent is not None else None}

