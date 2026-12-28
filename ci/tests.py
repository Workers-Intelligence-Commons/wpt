# /// script
# requires-python = ">=3.14"
# dependencies = ["wpt-utils"]
#
# [tool.uv.sources]
# wpt-utils = { path = "../packages/wpt-utils", editable = true }
# ///
"""The tests of every package of WPT, chosen by what changed. Options: common.py.

pytest-testmon keeps a record of the source lines each test ran and runs a test
again only when one of them changed since, or when it failed;
ci/startup/ adds what the programs a test starts load. Coverage sees only
Python, and neither ci/startup/ itself nor the services the tests run (the
depot, the dock and the freight, whose own tests are service_tests.py's), so a
change to any other file under packages/ or apps/, to a service's code, to any file of ci/startup/, to pyproject.toml or to uv.lock runs every test, and so does a missing record: the
hashes of those files stay beside the record, written by a run that passed.

The record stays outside the checkout: inside, its changes would change the
hash of uncommitted files that a test reads. It is one folder per machine (the
user's cache folder, or WPT_TEST_RECORD), shared by every checkout, so a new
checkout does not run everything. Runs with and without --cpu keep apart, since
their tests see different machines.

Each test's peak memory, the most its worker and the programs it started held
while it ran (ci/startup/memory_peaks.py), is measured in every run and kept
beside the record: the last measure of each test. The tests run in parallel,
on as many processes as plan() finds the memory holds: the heavy tests, those
that held more than HEAVY, in a few lanes, one test at a time in each lane
(ci/startup/heavy_lanes.py), and the others beside them. Tests never measured
are measured first in a sample (every SAMPLE_EVERY-th of them), run alone as a
worker would; those the sample leaves run beside the lanes. A test
marked alone, which needs most of a machine's memory, runs after the others,
one at a time. The slowest tests and those that held the most are listed.
Before the tests, one line names the machine (machine()), since PyTorch's CPU
kernels, chosen by the processor, round differently.

The image build tests (marked image_build) keep no record, since what they
cover is not Python, and run beside the others, since their time goes to
Docker and the network: when the change touches IMAGE_CODE or an image's
folder, and with --all.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from common import ENVIRON, ROOT, SERVICES, UV, Part, always, base_of, changed_paths, execute, main
from wpt_utils.lines import ERROR, INFO, line, say
from wpt_utils.parallel import SHARE, Machine, limit

SAMPLE_EVERY = 40  # every this many-th test never measured is in the sample measured before the others run
SLOWEST = 20  # how many of the slowest tests a run lists
HEAVIEST = 10  # how many of the tests that held the most memory a run lists
HEAVY = 2e9  # bytes: a test that held more runs in a lane, one such test at a time in each
TOGETHER = ["-m", "not image_build and not alone"]  # the tests that run in parallel
ALONE = ["-m", "alone and not image_build"]  # the tests that run one at a time, after the others
IMAGES = ["-m", "image_build"]
PLUGINS = ["-p", "child_files", "-p", "memory_peaks"]  # of ci/startup/: what testmon sees, and each test's peak
LANES = ["-p", "heavy_lanes"]  # of ci/startup/: the heavy tests in their lanes
SELECT, EVERY = ["--testmon-forceselect"], ["--testmon-noselect"]  # the arguments that make testmon choose, or not
STARTUP_FOLDER = "ci/startup"  # its files run before coverage or only in a child pytest: hashed whole, whatever their kind
STARTUP = ROOT / STARTUP_FOLDER  # the startup file of the project's Python, and the pytest plugin beside it
NO_GPU = {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": ""}
# what a pytest-xdist worker sets for itself (the root conftest.py), which the sample holds too
AS_A_WORKER = {**NO_GPU, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
# what the image build test covers: a change to any of these, or to an image's folder, runs it
IMAGE_CODE = ("packages/wpt-agent/src/wpt_agent/images.py", "packages/wpt-agent/tests/test_agent_image.py",
              "conftest.py",  # the image fixture
              "packages/wpt-orders/src/wpt_orders/orders.py",  # Orders.image_files: what the image's tag covers
              "packages/wpt-orders/src/wpt_orders/schemas/image-lock.schema.json",
              "packages/wpt-orders/src/wpt_orders/schemas/image-licenses.schema.json")
# whether an image's folder differs from the revision: only the service layer names the data folder
IMAGES_DIFFER = "import sys; from wpt_orders import Orders; print(Orders('.').images_differ(sys.argv[1]))"
# the settings that change which CPU kernels PyTorch runs, and so how they round
KERNEL_SETTINGS = ("ATEN_CPU_CAPABILITY", "MKL_CBWR")
# the machine the tests run on, as the project's Python sees it: ci's own Python has no PyTorch
DESCRIBE_MACHINE = """import os, sys, torch
from wpt_utils.device import processor_name
settings = [f"{name}={os.environ[name]}" for name in sys.argv[1:] if os.environ.get(name)]
print(f"the machine: {processor_name()}, {os.cpu_count()} cores, PyTorch {torch.__version__} runs its "
      f"{torch.backends.cpu.get_cpu_capability()} CPU kernels" + (f" ({', '.join(settings)})" if settings else ""))"""


def record_folder() -> Path:
    given = os.environ.get("WPT_TEST_RECORD")
    if given:
        return Path(given)
    base = os.environ.get("LOCALAPPDATA") if os.name == "nt" else os.environ.get("XDG_CACHE_HOME")
    return Path(base or Path.home() / ".cache") / "wpt-test-record"


def others() -> dict[str, str]:
    """{path: sha256} of the files coverage does not see, as they are."""
    found = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", "packages", "apps",
                            "pyproject.toml", "uv.lock", STARTUP_FOLDER], cwd=ROOT, capture_output=True, text=True, check=True)
    return {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
            for path in sorted(set(found.stdout.splitlines()))
            if (not path.endswith(".py") or path.startswith((f"{STARTUP_FOLDER}/", *(f"{one}/src/" for one in SERVICES))))
            and (ROOT / path).is_file()}


def selection(data, kept, now, everything) -> tuple[list[str], str]:
    """(pytest's arguments that choose the tests, the line that says what
    runs and why). data: the record's file; kept: the file of others() the
    last passing run left; now: others() as the files are; everything: --all."""
    if everything:
        return EVERY, "every test runs: --all"
    if not data.exists() or not kept.exists():
        return EVERY, "every test runs: there is no record"
    saved = json.loads(kept.read_text(encoding="utf-8"))
    changed = sorted(path for path in saved.keys() | now.keys() if saved.get(path) != now.get(path))
    if changed:
        more = f" and {len(changed) - 5} more" if len(changed) > 5 else ""
        return EVERY, f"every test runs: a file only they can cover changed: {', '.join(changed[:5])}{more}"
    return SELECT, "the tests a change touches run"


def images_changed(base) -> bool:
    """Whether an image's folder differs from base."""
    folders = subprocess.run([UV, "run", "python", "-c", IMAGES_DIFFER, base], cwd=ROOT, env=ENVIRON,
                             capture_output=True, text=True)
    if folders.returncode:
        sys.exit(line(f"cannot tell whether an image's folder changed since {base}: {folders.stderr.strip()}", ERROR))
    return folders.stdout.strip() == "True"


def image_tests(base) -> tuple[bool, str]:
    """(whether the image build test runs, the line that says why): it runs
    only when the paths changed since base hold a file of IMAGE_CODE or an
    image's folder."""
    touched = [path for path in changed_paths(base) if path in IMAGE_CODE]
    if images_changed(base):
        touched.append("an image's folder under data/images/")
    if touched:
        return True, f"the image build test runs: the change touches {', '.join(touched)}"
    return False, "the image build test is left out: the change touches no image code"


def project_prefix() -> str:
    found = subprocess.run([UV, "run", "python", "-c", "import sys; print(sys.prefix)"], cwd=ROOT, env=ENVIRON,
                           capture_output=True, text=True, check=True)
    return found.stdout.strip()


def environment(cpu) -> dict[str, str]:
    """What the tests run under: the startup file on the search path, told
    which Python is the project's; with cpu, the GPU hidden and the CPU
    forced, which also blocks Triton (ci/startup/sitecustomize.py). The two
    go together: ROCm's startup breaks with a visible GPU and no Triton."""
    path = os.pathsep.join(place for place in (str(STARTUP), ENVIRON.get("PYTHONPATH")) if place)
    env = {**ENVIRON, "PYTHONPATH": path, "WPT_CI_PYTHON": project_prefix()}
    return {**env, **NO_GPU, "WPT_CPU": "1"} if cpu else env


def machine(env) -> str:
    """The line that names the machine the tests run on under env: its
    processor, its cores, the CPU kernels PyTorch chose (rounding differs
    between them) and the KERNEL_SETTINGS that are set; a line that says
    why when the project's Python cannot tell."""
    found = subprocess.run([UV, "run", "python", "-c", DESCRIBE_MACHINE, *KERNEL_SETTINGS], cwd=ROOT, env=env,
                           capture_output=True, text=True)
    if found.returncode:
        last = (found.stderr.strip().splitlines() or ["no output"])[-1]
        return f"the machine cannot be described: {last}"
    return found.stdout.strip()


def collected(marks, chosen, env) -> list[str]:
    """The ids of the tests pytest collects with these arguments (marks:
    TOGETHER, ALONE or IMAGES), in order, as a worker collects them; no test is an
    empty list."""
    found = subprocess.run([UV, "run", "pytest", "--collect-only", "-q", "-n", "0", *marks, *chosen], cwd=ROOT,
                           env={**env, **AS_A_WORKER}, capture_output=True, text=True)
    if found.returncode not in (0, 5):  # 5: no test
        sys.exit(line(f"pytest --collect-only failed:\n{found.stdout}{found.stderr}", ERROR))
    return [text for text in found.stdout.splitlines() if "::" in text]


def sample_of(test_ids, every=SAMPLE_EVERY):
    """The sample of test ids that runs alone first: every `every`-th, from
    the first, in collection order, so the same tests give the same sample."""
    return test_ids[::every]


def read_peaks(folder) -> dict[str, int]:
    """{test id: peak bytes} of the lines memory_peaks wrote into folder; a
    test measured twice keeps its larger peak."""
    peaks = {}
    for path in Path(folder).glob("*.jsonl"):
        for text in path.read_text(encoding="utf-8").splitlines():
            found = json.loads(text)
            peaks[found["test"]] = max(peaks.get(found["test"], 0), found["peak"])
    return peaks


def plan(test_ids, recorded, machine) -> tuple[int, dict[str, str], str]:
    """(how many test processes, {test id: lane} for the heavy tests, the
    line that says why), from recorded ({test id: peak bytes}) and machine
    (a wpt_utils.parallel.Machine). A heavy test held more than HEAVY. The
    heavy tests share as many lanes as 75% of the available memory holds at
    the most one of them held, never more than there are heavy tests or 75%
    of the cores, and each lane runs one of them at a time. The other
    tests, those never measured included, take the processes the memory
    left holds at the most one of them held (HEAVY when none was measured),
    within 75% of the cores. The lanes are sized first because the heavy
    tests are the long ones: they train, and start several processes. With
    no heavy test, or where the available memory cannot be read, limit()
    sizes every process alike, for the most one test held."""
    measured = {test: recorded[test] for test in test_ids if test in recorded}
    heavy = [test for test in test_ids if measured.get(test, 0) > HEAVY]
    available = machine.memory()
    if not heavy or available is None:
        count, why = limit(max(measured.values(), default=None), "test workers", machine)
        return count, {}, why
    budget, by_cores = available[0] * SHARE, max(1, int(machine.cores * SHARE))
    heaviest_one = max(heavy, key=measured.get)
    each_heavy = measured[heaviest_one]
    each_light = max((peak for peak in measured.values() if peak <= HEAVY), default=HEAVY)
    count_lanes = max(1, min(len(heavy), by_cores, int(budget // each_heavy)))
    beside = int(max(0.0, budget - count_lanes * each_heavy) // each_light)
    count = min(by_cores, count_lanes + beside)
    lanes = {test: f"heavy-lane-{index % count_lanes}" for index, test in enumerate(heavy)}
    return count, lanes, (
        f"{count} test workers: {count_lanes} of them {'a lane' if count_lanes == 1 else 'lanes'} for the "
        f"{len(heavy)} tests that held more than {HEAVY / 1e9:.1f} GB, one at a time in each, at "
        f"{each_heavy / 1e9:.1f} GB each ({heaviest_one}), "
        f"{count - count_lanes} beside them at {each_light / 1e9:.1f} GB each: the fewer of {SHARE:.0%} of "
        f"{machine.cores} cores ({by_cores}) and what {SHARE:.0%} of {available[0] / 1e9:.1f} GB available "
        f"holds ({count_lanes} × {each_heavy / 1e9:.1f} GB + {beside} × {each_light / 1e9:.1f} GB "
        f"within {budget / 1e9:.1f} GB)")


def test_processes(test_ids, env, recorded, machine=None) -> tuple[int, dict[str, str], str]:
    """(how many test processes, {test id: lane}, the line that says why),
    by plan() on machine (default: this one); the tests recorded ({test id:
    peak bytes}) lacks are measured first, a sample of them (sample_of) run
    alone in a worker's conditions, and their peaks are added to recorded.
    Never more processes than tests."""
    unknown = [test for test in test_ids if test not in recorded]
    lines = []
    if unknown:
        sample = sample_of(unknown)
        say(f"$ pytest {len(sample)} sample tests alone, to measure their memory")
        ran = subprocess.run([UV, "run", "pytest", "-q", "-n", "0", "-p", "memory_peaks", *sample], cwd=ROOT,
                             env={**env, **AS_A_WORKER})
        recorded.update(read_peaks(env["WPT_TEST_PEAKS"]))
        lines.append(f"{len(unknown)} tests were never measured; {len(sample)} of them ran alone "
                     f"({'passed' if ran.returncode == 0 else 'FAILED'})")
    measured = {test: recorded[test] for test in test_ids if test in recorded}
    most = max(measured, key=measured.get, default=None)
    count, lanes, why = plan(test_ids, recorded, machine or Machine())
    lines.append("no test's memory is known" if most is None else
                 f"of {len(measured)} tests measured, the most one held is {measured[most] / 1e9:.1f} GB: {most}")
    return min(count, len(test_ids)), lanes, "\n".join([*lines, why])


def heaviest(peaks, most=HEAVIEST) -> str:
    """The lines that list the `most` tests of peaks ({test id: bytes}) that held the most."""
    ranked = sorted(peaks.items(), key=lambda item: -item[1])[:most]
    return "\n".join([f"the {len(ranked)} tests that held the most memory:",
                      *(f"{peak / 1e9:6.2f} GB  {test}" for test, peak in ranked)])


def pytest(count, *arguments) -> list[str]:
    """The parallel run of pytest, which lists what it skipped and its slowest tests."""
    return [UV, "run", "pytest", "-rs", "-n", str(count), "--dist", "loadgroup", f"--durations={SLOWEST}",
            "--durations-min=1", *arguments]


def start_images(env, out) -> subprocess.Popen:
    """The image build tests, started beside the others, their output into
    the file out: their time goes to Docker and the network, their memory
    is Docker's. Never more processes than tests."""
    count = min(limit(None, "test workers")[0], max(1, len(collected(IMAGES, [], env))))
    command = pytest(count, *IMAGES)
    say(f"$ {' '.join(command)}  (beside the other tests: its output comes after theirs)")
    return subprocess.Popen(command, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)


def finish_images(building, out) -> bool:
    """Waits for the image build tests, prints their output; whether they passed."""
    passed = building.wait() == 0
    out.seek(0)
    say("the image build tests:")
    print(out.read(), end="", flush=True)
    say(f"the image build tests {'passed' if passed else 'FAILED'}", INFO if passed else ERROR, sys.stdout)
    return passed


def run(given) -> bool:
    folder = record_folder()
    folder.mkdir(parents=True, exist_ok=True)
    name = "cpu" if given.cpu else "machine"
    data, kept, peaks = (folder / f"{name}.{kind}" for kind in ("testmondata", "others.json", "peaks.json"))
    measuring = Path(tempfile.mkdtemp(prefix="wpt-test-peaks-"))  # where this run's test processes write
    env = {**environment(given.cpu), "TESTMON_DATAFILE": str(data), "WPT_TEST_PEAKS": str(measuring)}
    now = others()
    chosen, why = selection(data, kept, now, given.all)
    say(why)
    images, image_why = (True, "the image build test runs: --all") if given.all else image_tests(base_of(given))
    say(image_why)
    recorded = json.loads(peaks.read_text(encoding="utf-8")) if peaks.exists() else {}

    passed, images_passed = True, True
    with tempfile.TemporaryFile("w+", encoding="utf-8") as image_output:
        building = start_images(env, image_output) if images else None
        try:
            narrowed = [*SELECT, "--testmon-nocollect"] if chosen == SELECT else []
            together, alone = collected(TOGETHER, narrowed, env), collected(ALONE, narrowed, env)
            say(f"{len(together) + len(alone)} tests chosen, {len(alone)} of them to run alone")
            if together or alone:
                say(machine(env))
            if together:
                count, lanes, sizing = test_processes(together, env, recorded)
                say(sizing)
                lanes_file = measuring / "lanes.json"  # beside the peaks, which are *.jsonl: gone with them
                lanes_file.write_text(json.dumps(lanes), encoding="utf-8", newline="\n")
                passed = execute([pytest(count, *PLUGINS, *LANES, *TOGETHER, *chosen)],
                                 env={**env, "WPT_TEST_LANES": str(lanes_file)})
        finally:
            if building is not None:
                images_passed = finish_images(building, image_output)
    if alone:  # after the image builds too: these need the machine to themselves
        say("the tests that need the machine's memory to themselves, one at a time:")
        passed = execute([pytest(1, *PLUGINS, *ALONE, *chosen)], env=env) and passed

    measured = read_peaks(measuring)
    shutil.rmtree(measuring, ignore_errors=True)
    if measured:
        say(heaviest(measured))
        kept_peaks = {**recorded, **measured}
        if chosen == EVERY:  # every test was collected: those that are gone leave the record
            kept_peaks = {test: kept_peaks[test] for test in [*together, *alone] if test in kept_peaks}
        peaks.write_text(json.dumps(kept_peaks, indent=0, sort_keys=True), encoding="utf-8", newline="\n")
    if passed:
        kept.write_text(json.dumps(now, indent=0, sort_keys=True), encoding="utf-8", newline="\n")
    return passed and images_passed


PART = Part("tests", always, run)

if __name__ == "__main__":
    main(PART)
