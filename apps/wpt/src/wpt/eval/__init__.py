"""Run tests on a trained model, record their results beside it, and report them as one table, beside a reference model's when one is given.

Usage:
    wpt eval MODEL_FOLDER --battery NAME [EVAL ...] [--held-out-from KEY] [--reference FOLDER] [--seeds FOLDER ...]
             [--kernels FORM]

--battery NAME, required, names the battery run: a list of built-in tests
(the files in wpt/eval/evals/) written in BATTERIES, pretraining or
assistant; a test may be in several. EVAL, when given, runs instead only
these, each the name of a built-in test or the path of any Python file.
A test file defines

    def run(context: wpt.eval.Context) -> wpt.eval.Result

and, for a test that reads only texts no corpus holds (the fixed texts,
wpt.eval.fixed_texts), ACROSS_CORPORA = True: the report compares its
scores between models of different corpora, and every other test's only
between models of one corpus. Likewise ACROSS_VOCABULARIES = True, for a
test whose scores count bytes rather than tokens, compares its scores
between models of different vocabularies.

The context gives the model, its tokenizer, the folder's provenance, the
dock named by DOCK (environment or .env), and context.shared, what the tests
of one run share (the held-out text, read once: wpt.eval.held_out). The
result carries data for programs, the same findings as text for people,
and its scores (wpt.eval.scores.Score): each a value with its error, its
items for pairing, its chance, ceiling and human reference, and the mark
they give it.

The model is on a gpu worker (wpt.eval.remote): the first of WPT_GPU_WORKERS, or a local one; a test reaches
it through the context only: context.model.config, .device (where it runs,
in words), .generator(seed), .writer(prompt, rows, ...),
.written(prompts, steps, seeds, ...), .losses(windows), .ranks(windows),
.measures(windows) and .health(windows). --kernels FORM (WPT_KERNELS:
tilelang, triton or pytorch) names what computes the model's attention on
the gpu worker, as for wpt train; a form that
cannot work there refuses the evaluation before any test runs.

The tests of the held-out text read the held-out part of the model's own
corpus, or of its nearest start's that has one (wpt.eval.corpus); a model
with none is not measured by them. --held-out-from KEY makes them read the
held-out part of the corpus delivery KEY instead.

Each test runs once and reads its whole fixed set (wpt.eval.sets), the
same items for every model; its result goes to
MODEL_FOLDER/evals/<name>.json, naming the held-out text only when the
test read it. The model's own files (its weights,
LICENSE, NOTICE, model card) are never changed. Then the run writes
the report (wpt.eval.report): the table of every score of the folder's
results, Markdown in evals/report/report.md and JSON in
evals/report/report.json, and prints where. With --reference FOLDER, a
model folder evaluated already, the report also holds the gaps to that
model's results, paired on their items, and the note of what differs
between the two folders without being controlled (wpt.eval.differences),
and it ends with the verdict, printed too: whether the model is better
than the reference over every score compared (wpt.eval.verdict);
--seeds names other seeds of the reference's order, evaluated already,
whose spread is each score's seed spread.

A test that fails stops the run; results already written stay. A test
that cannot measure this model raises NotMeasured: its result says it was
not measured and why, with no figure, the report names it, and the run
goes on with the next test. When the test was named, the run still ends
in an error that names it, once every other test has run and the report
is written, since whoever named it asked for a figure it did not give.

The run is recorded in its own folder of the dock's runs/ (wpt_telemetry): the weights it measured, each test
with its file's sha256 and its result, and every file written. A test can
record its own events through context.telemetry. When the record cannot be
written, the run stops (at its next record call, or sooner when a send
in the background was refused) and exits with code
3.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from wpt_model import DrafterMismatch, TokenizerMismatch, check_drafter, load_tokenizer, weight_hashes
from wpt_model.kernels import FORMS, named_form
from wpt_model.notice import EVALS_NAME
from wpt_model.provenance import corpus_id
from wpt_services import dock as dock_api
from wpt_services.errors import DockError
from wpt_services.settings import retry
from wpt_utils.env import read_env_file
from wpt_telemetry import RECORD_FAILED, RecordError, Telemetry, short
from wpt_tokenizer import Tokenizer
from wpt_utils.files import sha256_file
from wpt_utils.lines import ERROR, say
from wpt_utils.programs import code
from wpt_worker.link import LinkError

from .remote import Remote, WorkerError

BUILT_IN = Path(__file__).parent / "evals"
# the tests each battery runs: pretraining, what a model learned from plain text, bits_per_byte between models of one
# corpus and the fixed texts between corpora; assistant, what a fine-tuned assistant does, assistant_replies how well
# it predicts an assistant's replies, and bits_per_byte what it forgot of plain text
BATTERIES = {
    "pretraining": ("bits_per_byte", "fixed_depot_texts", "fixed_written_texts", "context_curve", "own_context",
                    "recall", "calibration", "health", "probes", "general_knowledge", "copying",
                    "answer_from_context", "continuations"),
    "assistant": ("assistant_replies", "answer_from_context", "copying", "general_knowledge", "bits_per_byte"),
}


class EvalError(Exception):
    """A test cannot run: the folder is not a trained model, the test is
    unknown, has no run(context), or returned something other than a Result.
    Nothing is written for that test."""


class NotMeasured(EvalError):
    """A test that cannot measure this model: the reason, about the model and
    not the machine, as the result of a run of its battery shows it."""


@dataclass(frozen=True)
class Result:
    data: dict  # numbers and names that json can hold, for programs
    text: str   # the same findings for people; shown in a model card written from the folder
    scores: tuple = ()  # wpt.eval.scores.Score: the figures the report's table reads


@dataclass
class Context:
    folder: Path
    model: object  # on a gpu worker (wpt.eval.remote.Remote), or wpt_worker.evaluation.Served in this process
    tokenizer: Tokenizer
    device: str  # where the model runs, in words
    provenance: dict
    dock: str  # the dock's URL, read through wpt_services.dock
    telemetry: Telemetry = field(default_factory=Telemetry.off)  # the run's record, for a test's own events
    shared: dict = field(default_factory=dict)  # what the tests of one run read once (wpt.eval.held_out)
    name: str = ""  # the result being measured: the test's name
    reference: Path | None = None  # --reference: the model the report pairs each score with
    seeds: list = field(default_factory=list)  # --seeds: the runs of other seeds whose spread is measured
    held_out_from: str | None = None  # --held-out-from: the corpus delivery whose held-out part is read


def built_in_names() -> list[str]:
    return sorted(path.stem for path in BUILT_IN.glob("*.py") if not path.name.startswith("_"))


def find(eval_) -> tuple[str, Path, str]:
    """(result name, file, how the result names the file). A built-in is
    named by its package path; another file by its name only, so the model
    folder never records where it lives on this machine."""
    if eval_ in built_in_names():
        return eval_, BUILT_IN / f"{eval_}.py", f"wpt/eval/evals/{eval_}.py"
    path = Path(eval_)
    if path.suffix != ".py" or not path.is_file():
        raise EvalError(f"{eval_}: not a built-in test ({', '.join(built_in_names())}) nor a Python file")
    return path.stem, path, path.name


def run_eval(context, eval_) -> list[dict]:
    """Run one test, once, write its result into the folder and return it in a list. A test that raises
    NotMeasured gets the result not_measured gives."""
    name, path, file_name = find(eval_)
    spec = importlib.util.spec_from_file_location(f"wpt_eval_test_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "run", None)):
        raise EvalError(f"{path.name}: defines no run(context)")
    return [_run_once(context, module, name, path, file_name)]


def _run_once(context, module, test, path, file_name) -> dict:
    """The result of the test."""
    name = test
    context.name = name
    file_sha256 = sha256_file(path)
    telemetry = context.telemetry
    with telemetry.span("eval", name=name, file=file_name, file_sha256=file_sha256):
        try:
            result = module.run(context)
        except NotMeasured as error:
            result = not_measured(error)
        if not isinstance(result, Result):
            raise EvalError(f"{path.name}: run(context) returned {type(result).__name__}, not wpt.eval.Result")
        from .held_out import read_by_this_test  # it imports this module
        record = {"name": name, "test": test, "file": file_name, "file_sha256": file_sha256,
                  "code": code(), "device": context.device, "kernels": context.shared.get("kernels"),
                  "held_out": read_by_this_test(context),
                  "across_corpora": bool(getattr(module, "ACROSS_CORPORA", False)),
                  "across_vocabularies": bool(getattr(module, "ACROSS_VOCABULARIES", False)),
                  "data": result.data, "text": result.text, "scores": [score.record() for score in result.scores]}
        telemetry.event("eval.result", name=name, data=result.data)
        folder = context.folder / EVALS_NAME
        text = json.dumps(record, indent=2) + "\n"
        with telemetry.span("eval.write", file=f"{EVALS_NAME}/{name}.json"):
            # each file is in the record, sent to the dock, before it is written
            telemetry.output(**{f"eval_{name}": hashlib.sha256(text.encode()).hexdigest()})
            telemetry.irreversible("eval.file_written", file=f"{EVALS_NAME}/{name}.json")
            folder.mkdir(exist_ok=True)
            (folder / f"{name}.json").write_text(text, encoding="utf-8", newline="\n")
    return record


def not_measured(reason) -> Result:
    """The result of a test that did not measure the model: {"measured":
    false, "reason"} and the reason in words, no figure."""
    return Result({"measured": False, "reason": str(reason)}, f"Not measured: {reason}.")


def open_context(folder, dock, telemetry=None) -> Context:
    """The context of the model folder, with no model yet (main puts the
    gpu worker's there). EvalError when the folder is not one wpt train
    wrote, its drafter was trained against other weights, or its tokenizer
    is not the weights'."""
    folder = Path(folder)
    try:
        provenance = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise EvalError(f"{folder}: no provenance.json; give a folder that wpt train wrote") from None
    if "steps" not in provenance or "corpus" not in provenance:
        raise EvalError(f"{folder}: provenance.json names no steps or no corpus, so it is of another shape than "
                        "this wpt eval reads; train it again")
    try:
        tokenizer = Tokenizer.from_bytes(load_tokenizer(folder))
        check_drafter(folder)  # refuses a folder whose drafter is missing or of other weights; none may be asked
    # ValueError: a vocabulary of another tokenizer version; DrafterMismatch is one too
    except (TokenizerMismatch, DrafterMismatch, ValueError) as error:
        raise EvalError(str(error)) from None
    return Context(folder, None, tokenizer, "", provenance, dock, telemetry or Telemetry.off())


def _setting(parser, name, parse, default):
    """The default of an option: the environment's name, parsed, else default (as when it is empty)."""
    if not os.environ.get(name):
        return default
    try:
        return parse(os.environ[name])
    except argparse.ArgumentTypeError as error:
        parser.error(f"{name}={os.environ[name]!r}: {error}")


def _report(args, log=say):
    """Write the report of the folder, beside the reference's when given, into its evals/report/."""
    from . import report
    written = report.write(Path(args.model), args.reference, args.seeds)
    log(f"report in {written[0]} and {written[1]}")
    if args.reference:
        from . import verdict
        judged = json.loads(written[1].read_text(encoding="utf-8"))["verdict"]
        log(verdict.line(judged, Path(args.model).name, Path(args.reference).name))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="wpt eval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="model folder written by wpt train")
    parser.add_argument("--battery", required=True, choices=sorted(BATTERIES),
                        help="the battery of tests run: " + "; ".join(f"{name}: {', '.join(tests)}"
                                                                     for name, tests in BATTERIES.items()))
    parser.add_argument("evals", nargs="*", help="only these: built-in test names or .py files")
    parser.add_argument("--kernels", type=named_form, default=_setting(parser, "WPT_KERNELS", named_form, None),
                        metavar="FORM",
                        help=f"what computes the attention on the gpu worker: {', '.join(FORMS)}; one that cannot "
                             "work there refuses the evaluation (WPT_KERNELS; default: the first kernels installed "
                             "for its GPU, else pytorch)")
    parser.add_argument("--held-out-from", metavar="KEY",
                        help="the key of the corpus delivery whose held-out part the model is measured on (default: "
                             "the model's own corpus, or its nearest start's that has a held-out part)")
    parser.add_argument("--reference", type=Path, metavar="FOLDER",
                        help="a reference model folder, evaluated already: the report pairs every score with its own")
    parser.add_argument("--seeds", type=Path, nargs="+", metavar="FOLDER", default=[],
                        help="with --reference: other seeds of the reference's order, evaluated already, whose "
                             "spread is each score's seed spread")
    args = parser.parse_args(argv)
    if args.seeds and not args.reference:
        parser.error("--seeds goes with --reference FOLDER")
    environ = {**read_env_file(Path.cwd() / ".env"), **{key: value for key, value in os.environ.items() if value}}
    try:
        dock, patience = dock_api.url(Path.cwd() / ".env"), retry(Path.cwd() / ".env")
    except DockError as error:  # no dock, no record: nothing has started
        sys.exit(f"{type(error).__name__}: {error}")
    evals = args.evals or list(BATTERIES[args.battery])
    try:
        weights = weight_hashes(args.model)
    except OSError:  # no model there: open_context names the problem, in the record
        weights = {}
    try:
        with dock_api.patient(patience) as waiting, \
                Telemetry.start(dock, "wpt eval", sys.argv[1:] if argv is None else list(argv),
                             short(next(iter(weights.values()), "none")),
                             inputs={"model_folder": args.model, "battery": args.battery, "evals": evals, "kernels": args.kernels,
                                     "held_out_from": args.held_out_from, "reference": None if args.reference is None else str(args.reference)},
                             env_file=Path.cwd() / ".env") as telemetry:
            waiting.say = telemetry.log
            try:
                with telemetry.span("inputs"):
                    for eval_ in evals:
                        find(eval_)  # an unknown test stops the run before any other has run
                    context = open_context(args.model, dock, telemetry)
                    context.shared["kernels"] = args.kernels
                    context.reference, context.seeds = args.reference, list(args.seeds)
                    context.held_out_from = args.held_out_from
                    telemetry.input(weights=weights, corpus=corpus_id(context.provenance))
                with telemetry.span("gpu_worker.model"), Remote(args.model, environ, telemetry.log, args.kernels) as model:
                    context.model, context.device = model, model.device
                    unmeasured = []
                    for eval_ in evals:
                        for record in run_eval(context, eval_):
                            telemetry.log(f"\n{record['name']}\n{record['text'].rstrip()}")
                            if args.evals and record["data"].get("measured") is False:
                                unmeasured.append(f"{record['name']}: {record['data']['reason']}")
            except (DockError, EvalError, LinkError, WorkerError) as error:
                sys.exit(f"{type(error).__name__}: {error}")  # end.json records it
            telemetry.log(f"\nresults in {Path(args.model) / EVALS_NAME}")
            _report(args, telemetry.log)
            if unmeasured:
                sys.exit(f"EvalError: {args.model}: named but not measured: {'; '.join(unmeasured)}")
    except RecordError as error:
        say(f"RecordError: {error}\nstopped; nothing more was written", ERROR)
        sys.exit(RECORD_FAILED)
