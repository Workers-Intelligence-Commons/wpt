"""The scripts of ci/: which parts a change runs, which tests run, and how
pytest-testmon comes to see the programs a test starts."""

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from wpt_utils.lines import bare

ROOT = Path(__file__).resolve().parents[3]
CI = ROOT / "ci"
STARTUP = CI / "startup"


@pytest.fixture
def ci(monkeypatch):
    """The scripts of ci/ as modules, their names gone from sys.modules
    afterwards: {name: module}."""
    monkeypatch.syspath_prepend(str(CI))
    monkeypatch.syspath_prepend(str(STARTUP))
    names = ("common", "lock", "tests", "service_tests", "rust", "data", "commits", "all", "last_green", "child_files")
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield SimpleNamespace(**{name: importlib.import_module(name) for name in names})
    for name in names:
        sys.modules.pop(name, None)


@pytest.fixture
def clone(tmp_path):
    """A git repository of one commit that ignores `ignored.txt`, and a
    function that runs git in it; returns (its folder, git, the commit)."""
    env = {**os.environ, "GIT_AUTHOR_NAME": "T", "GIT_AUTHOR_EMAIL": "t@example.org", "GIT_COMMITTER_NAME": "T",
           "GIT_COMMITTER_EMAIL": "t@example.org", "GIT_CONFIG_GLOBAL": os.devnull}

    def git(*arguments):
        return subprocess.run(["git", *arguments], cwd=tmp_path, env=env, check=True, capture_output=True,
                              text=True).stdout.strip()

    git("init", "-q")
    (tmp_path / ".gitignore").write_text("ignored.txt\n")
    (tmp_path / "conftest.py").write_text("one\n")
    (tmp_path / "other.py").write_text("one\n")
    git("add", ".")
    git("commit", "-qm", "one")
    return tmp_path, git, git("rev-parse", "HEAD")


def test_a_change_is_what_differs_from_the_base_committed_or_not(ci, clone, monkeypatch):
    root, git, base = clone
    monkeypatch.setattr(ci.common, "ROOT", root)
    (root / "conftest.py").write_text("two\n")
    (root / "new.py").write_text("new\n")
    (root / "ignored.txt").write_text("ignored\n")
    assert sorted(ci.common.changed_paths(base)) == ["conftest.py", "new.py"]
    git("add", "conftest.py")  # staged counts the same
    assert sorted(ci.common.changed_paths(base)) == ["conftest.py", "new.py"]
    git("commit", "-qm", "two")  # committed too
    assert sorted(ci.common.changed_paths(base)) == ["conftest.py", "new.py"]


@pytest.mark.parametrize("path, parts", [
    ("packages/wpt-tokenizer/rust/src/lib.rs", {"rust"}),
    ("packages/wpt-tokenizer/rust-toolchain.toml", {"rust"}),
    ("packages/wpt-model/pyproject.toml", {"lock"}),
    ("uv.lock", {"lock", "data", "service_tests"}),
    ("packages/dock/openapi.yaml", {"service_tests"}),
    ("packages/freight/tests/conftest.py", {"service_tests"}),
    ("data/orders/one.json", {"data"}),
    ("data/images/agent/Dockerfile", {"data"}),
    ("packages/wpt-orders/src/wpt_orders/orders.py", {"data"}),
    ("packages/wpt-orders/tests/test_orders.py", set()),
    ("apps/wpt/src/wpt/__init__.py", set()),
    ("packages/wpt-model/src/wpt_model/attention.py", set()),
    ("docs/tokenizer.md", set()),
    ("ci/common.py", {"lock", "rust", "data", "service_tests"}),
    ("ci/rust.py", {"rust"}),
])
def test_a_changed_path_runs_the_parts_it_touches_and_tests_and_commits_always_run(ci, path, parts):
    concerned = {part.name for part in ci.all.PARTS if part.concerned_by(path)}
    assert concerned == parts | {"tests", "commits"}


def test_the_commits_part_names_each_commit_without_its_author_s_sign_off(ci, clone, monkeypatch):
    # merge commits aside, every commit of the range carries its author's
    # Signed-off-by line; another person's line does not count
    root, git, base = clone
    monkeypatch.setattr(ci.commits, "ROOT", root)
    git("commit", "-q", "--allow-empty", "-s", "-m", "signed")
    git("commit", "-q", "--allow-empty", "-m", "other\n\nSigned-off-by: U <u@example.org>")
    other = git("rev-parse", "HEAD")
    assert ci.commits.unsigned(f"{base}..HEAD") == [f"{other[:12]}: no 'Signed-off-by: T <t@example.org>' line "
                                                   "(commit with `git commit -s`)"]
    assert ci.commits.unsigned(f"{base}..HEAD~1") == []


def given(ci, *arguments):
    return ci.common.options(["--base", "BASE", *arguments])


def test_a_part_no_change_touches_is_left_out_and_all_runs_it(ci, capsys):
    ran = []
    part = ci.common.Part("rust", lambda path: False, lambda options: ran.append(options) or True)
    assert ci.common.perform(part, given(ci), ["docs/a.md"]) == ("left out", 0.0)
    assert ran == [] and "left out  rust" in capsys.readouterr().out
    result, took = ci.common.perform(part, given(ci, "--all"), ["docs/a.md"])
    assert result == "passed" and len(ran) == 1 and "passed  rust in 0 s" in capsys.readouterr().out


def test_a_part_that_always_runs_runs_with_no_change_at_all(ci):
    # the tests that failed run again, and the commits are read, even when the files equal the base
    part = ci.common.Part("tests", ci.common.always, lambda options: True)
    assert ci.common.perform(part, given(ci), [])[0] == "passed"


def test_every_part_runs_after_a_failed_one_and_the_end_lists_each_with_its_result(ci, monkeypatch, capsys):
    ran = []

    def part(name, passes):
        return ci.common.Part(name, ci.common.always, lambda options: ran.append(name) or passes)

    monkeypatch.setattr(ci.all, "PARTS", (part("lock", False), part("tests", True),
                                          ci.common.Part("rust", lambda path: False, lambda options: 1 / 0)))
    monkeypatch.setattr(ci.all, "changed_paths", lambda base: ["a.py"])
    monkeypatch.setattr(sys, "argv", ["all.py", "--base", "BASE"])
    with pytest.raises(SystemExit) as ended:
        ci.all.main()
    assert ended.value.code == 1 and ran == ["lock", "tests"]
    printed = bare(capsys.readouterr().out).splitlines()
    assert [text.split()[:2] for text in printed[-4:-1]] == [["FAILED", "lock"], ["passed", "tests"], ["left", "out"]]


def test_a_part_that_exits_or_whose_program_fails_counts_as_failed(ci):
    def leaves(options):
        sys.exit("gave up")

    def fails(options):
        subprocess.run([sys.executable, "-c", "raise SystemExit(3)"], check=True)

    for run in (leaves, fails):
        assert ci.common.perform(ci.common.Part("x", ci.common.always, run), given(ci))[0] == "FAILED"


def test_the_image_build_test_runs_only_when_the_change_touches_image_code(ci, clone, monkeypatch):
    root, git, base = clone
    monkeypatch.setattr(ci.common, "ROOT", root)
    monkeypatch.setattr(ci.tests, "images_changed", lambda base: False)
    assert ci.tests.image_tests(base)[0] is False
    (root / "conftest.py").write_text("two\n")
    runs, why = ci.tests.image_tests(base)
    assert runs and "touches conftest.py" in why
    (root / "conftest.py").write_text("one\n")
    monkeypatch.setattr(ci.tests, "images_changed", lambda base: True)
    runs, why = ci.tests.image_tests(base)
    assert runs and "an image's folder" in why


def test_a_new_file_of_an_image_s_folder_counts_as_a_change_of_that_folder(ci, clone):
    # what the service layer answers: git diff alone never lists a file git does not track
    root, git, base = clone
    image = root / "data" / "images" / "one"
    image.mkdir(parents=True)
    (image / "Dockerfile").write_text("FROM scratch\n")

    def answer():
        return subprocess.run([sys.executable, "-c", ci.tests.IMAGES_DIFFER, base], cwd=root, check=True,
                              capture_output=True, text=True).stdout.strip()

    assert answer() == "True"
    (image / "Dockerfile").unlink()
    assert answer() == "False"


def test_every_test_runs_with_all_with_no_record_and_when_a_file_coverage_cannot_see_changed(ci, tmp_path):
    data, kept = tmp_path / "data", tmp_path / "kept"
    now = {"packages/a/schema.json": "one", "uv.lock": "two"}
    every, select = ci.tests.EVERY, ci.tests.SELECT
    assert ci.tests.selection(data, kept, now, False)[0] == every  # no record
    data.write_text("")
    assert ci.tests.selection(data, kept, now, False)[0] == every  # a record no run finished
    kept.write_text(json.dumps(now))
    assert ci.tests.selection(data, kept, now, False)[0] == select
    assert ci.tests.selection(data, kept, now, True)[0] == every
    chosen, why = ci.tests.selection(data, kept, {**now, "uv.lock": "other"}, False)
    assert chosen == every and "uv.lock" in why and "schema.json" not in why
    assert ci.tests.selection(data, kept, {"uv.lock": "two"}, False)[0] == every  # a file that went


def test_what_coverage_cannot_see_is_every_other_file_of_the_code_and_the_project(ci, clone, monkeypatch):
    root, git, base = clone
    monkeypatch.setattr(ci.tests, "ROOT", root)
    (root / "uv.lock").write_text("lock\n")
    (root / "pyproject.toml").write_text("[project]\n")
    (root / "docs.md").write_text("elsewhere\n")
    code = root / "packages" / "a" / "src"
    code.mkdir(parents=True)
    (code / "a.py").write_text("x = 1\n")
    (code / "schema.json").write_text("{}\n")
    (code / "ignored.txt").write_text("ignored\n")
    service = root / "packages" / "dock"  # a program the tests run, whose lines coverage does not follow
    for folder in ("src", "tests"):
        (service / folder).mkdir(parents=True)
        (service / folder / "b.py").write_text("x = 1\n")
    found = ci.tests.others()
    assert sorted(found) == ["packages/a/src/schema.json", "packages/dock/src/b.py", "pyproject.toml", "uv.lock"]
    (code / "schema.json").write_text("[]\n")
    assert ci.tests.others()["packages/a/src/schema.json"] != found["packages/a/src/schema.json"]


def test_the_record_is_in_the_user_s_cache_folder_unless_a_setting_names_another(ci, tmp_path, monkeypatch):
    monkeypatch.delenv("WPT_TEST_RECORD", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert ci.tests.record_folder() == tmp_path / "wpt-test-record"
    monkeypatch.setenv("WPT_TEST_RECORD", str(tmp_path / "other"))
    assert ci.tests.record_folder() == tmp_path / "other"


def test_the_cpu_option_hides_the_gpu_and_forces_the_cpu_and_the_startup_file_is_found(ci, monkeypatch):
    monkeypatch.setattr(ci.tests, "project_prefix", lambda: "/the/project")
    monkeypatch.setattr(ci.tests, "ENVIRON", {})
    plain, cpu = ci.tests.environment(False), ci.tests.environment(True)
    assert str(STARTUP) in plain["PYTHONPATH"] and plain["WPT_CI_PYTHON"] == "/the/project" and "WPT_CPU" not in plain
    assert cpu["WPT_CPU"] == "1" and cpu["CUDA_VISIBLE_DEVICES"] == cpu["HIP_VISIBLE_DEVICES"] == ""


def test_the_machine_line_names_the_processor_its_cores_and_the_cpu_kernels_pytorch_runs_with_their_settings(ci):
    # the GitHub runners without AVX-512 round differently, and a log must say which runner it was
    from wpt_utils.device import processor_name
    env = {**ci.tests.environment(True), "ATEN_CPU_CAPABILITY": "default"}
    env.pop("MKL_CBWR", None)
    found = ci.tests.machine(env)
    assert found.startswith(f"the machine: {processor_name()}, {os.cpu_count()} cores, ")
    assert found.endswith(" DEFAULT CPU kernels (ATEN_CPU_CAPABILITY=default)")


def test_the_sample_is_every_nth_test_in_collection_order(ci):
    ids = [f"t{i}.py::test_{i}" for i in range(10)]
    assert ci.tests.sample_of(ids, 4) == ["t0.py::test_0", "t4.py::test_4", "t8.py::test_8"]
    assert ci.tests.sample_of([], 4) == []


def machine(cores=16, available=18.5e9):
    """A machine of that many cores and bytes of available memory, as wpt_utils.parallel.Machine says them."""
    return SimpleNamespace(cores=cores, memory=lambda: (available, 32e9))


@pytest.fixture
def sizing(ci, tmp_path, monkeypatch):
    """test_processes with limit and the sample's pytest replaced: gives
    asked (the memory limit() was given), ran (the sample's commands and
    their environments) and peaks ({test id: bytes}, what the sample's tests
    are measured holding)."""
    found = SimpleNamespace(asked=[], ran=[], peaks={})

    def limit(memory, what, machine=None):
        found.asked.append(memory)
        return 12, "12 test workers: sized"

    def sample(command, env, **options):
        found.ran.append((command, env))
        with open(Path(env["WPT_TEST_PEAKS"]) / "1.jsonl", "a") as out:
            for test in command:
                if test in found.peaks:
                    out.write(json.dumps({"test": test, "peak": found.peaks[test]}) + "\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(ci.tests, "limit", limit)
    monkeypatch.setattr(ci.tests.subprocess, "run", sample)
    found.env = {"PATH": "x", "WPT_TEST_PEAKS": str(tmp_path)}
    return found


def test_with_no_heavy_test_the_processes_are_sized_by_the_most_one_chosen_test_held_in_earlier_runs(ci, sizing):
    # the largest, not the average: every process may hold its heaviest test at once
    tests = [f"a.py::t{i}" for i in range(100)]
    recorded = {test: 1e9 for test in tests} | {"a.py::t7": 1.9e9, "b.py::not_chosen": 9e9}
    count, lanes, text = ci.tests.test_processes(tests, sizing.env, recorded, machine())
    assert count == 12 and lanes == {} and sizing.asked == [1.9e9] and sizing.ran == []  # all measured: no sample
    assert "the most one held is 1.9 GB: a.py::t7" in text and "12 test workers: sized" in text


def test_tests_never_measured_are_measured_alone_in_a_sample_first_and_count_with_the_others(ci, sizing):
    tests = [f"a.py::t{i}" for i in range(100)]
    recorded = {test: 1e9 for test in tests[:20]}
    sizing.peaks = {"a.py::t20": 1.5e9, "a.py::t60": 7e9}
    count, lanes, text = ci.tests.test_processes(tests, sizing.env, recorded, machine())
    [(command, env)] = sizing.ran
    assert command[-2:] == ["a.py::t20", "a.py::t60"] and "-n" in command  # every 40th of the 80 never measured
    assert env["HIP_VISIBLE_DEVICES"] == "" and env["OMP_NUM_THREADS"] == "1"  # as a worker
    assert recorded["a.py::t60"] == 7e9 and lanes == {"a.py::t60": "heavy-lane-0"}  # kept, and heavy now
    assert "80 tests were never measured; 2 of them ran alone (passed)" in text


def test_there_are_never_more_test_processes_than_tests(ci, sizing):
    tests = {"a.py::t": 1e9, "b.py::t": 1e9}
    assert ci.tests.test_processes(list(tests), sizing.env, tests, machine())[0] == 2


def test_with_no_test_s_memory_known_the_cores_decide(ci, sizing):
    count, lanes, text = ci.tests.test_processes(["a.py::t"], sizing.env, {}, machine())
    assert sizing.asked == [None] and lanes == {} and "no test's memory is known" in text


def test_the_heavy_tests_share_the_lanes_the_memory_holds_at_the_heaviest_and_the_others_take_what_is_left(ci):
    light = {f"a.py::t{i}": 1.5e9 for i in range(100)} | {"a.py::most_of_the_light": 2e9}
    heavy = {"h.py::one": 5.6e9, "h.py::two": 3e9, "h.py::three": 4.6e9, "h.py::four": 2.1e9}
    tests = [*light, *heavy]
    count, lanes, text = ci.tests.plan(tests, light | heavy, machine())
    # 75% of 18.5 GB is 13.9 GB: two lanes at 5.6 GB, and one more process at 2.0 GB in the 2.7 GB left
    assert count == 3
    assert lanes == {"h.py::one": "heavy-lane-0", "h.py::two": "heavy-lane-1", "h.py::three": "heavy-lane-0",
                     "h.py::four": "heavy-lane-1"}  # in collection order
    assert text.startswith("3 test workers: 2 of them lanes for the 4 tests that held more than 2.0 GB")
    assert "(2 × 5.6 GB + 1 × 2.0 GB within 13.9 GB)" in text and "h.py::one" in text


def test_the_cores_bound_the_lanes_and_the_processes_and_there_are_never_more_lanes_than_heavy_tests(ci):
    recorded = {f"a.py::t{i}": 1e9 for i in range(100)} | {"h.py::one": 5e9, "h.py::two": 5e9}
    count, lanes, _ = ci.tests.plan(list(recorded), recorded, machine(cores=64, available=1000e9))
    assert count == 48 and set(lanes.values()) == {"heavy-lane-0", "heavy-lane-1"}
    count, lanes, _ = ci.tests.plan(list(recorded), recorded, machine(cores=2, available=1000e9))
    assert count == 1 and set(lanes.values()) == {"heavy-lane-0"}


def test_one_lane_runs_even_where_the_memory_holds_no_heavy_test(ci):
    recorded = {"a.py::t": 1e9, "h.py::one": 8e9, "h.py::two": 8e9}
    count, lanes, _ = ci.tests.plan(list(recorded), recorded, machine(available=4e9))
    assert count == 1 and set(lanes.values()) == {"heavy-lane-0"}


def test_tests_never_measured_run_beside_the_lanes_at_the_heavy_limit_when_no_light_test_was_measured(ci):
    count, lanes, text = ci.tests.plan(["a.py::new", "h.py::one"], {"h.py::one": 5e9}, machine(available=12e9))
    assert count == 3 and lanes == {"h.py::one": "heavy-lane-0"}  # 9 GB: one lane at 5 GB, two at 2 GB
    assert "2 beside them at 2.0 GB each" in text


def test_where_the_available_memory_is_unknown_the_cores_decide_and_no_test_runs_in_a_lane(ci):
    recorded = {"a.py::t": 1e9, "h.py::one": 5e9}
    count, lanes, text = ci.tests.plan(list(recorded), recorded, SimpleNamespace(cores=16, memory=lambda: None))
    assert count == 12 and lanes == {} and "is unknown here" in text


def test_the_heavy_tests_of_one_lane_run_one_at_a_time_in_one_process_under_their_own_ids(tmp_path):
    # through pytest-xdist and the plugin, as ci/tests.py runs them
    (tmp_path / "test_lanes.py").write_text(
        "import os, time\n"
        "def ran():\n"
        "    with open('ran.txt', 'a') as out:\n"
        "        out.write(os.environ['PYTEST_XDIST_WORKER'] + ' ' + os.environ['PYTEST_CURRENT_TEST'] + '\\n')\n"
        + "".join(f"def test_heavy_{i}():\n    ran()\n    time.sleep(0.2)\n" for i in range(6))
        + "".join(f"def test_light_{i}():\n    ran()\n" for i in range(12)))
    lanes = {f"test_lanes.py::test_heavy_{i}": f"heavy-lane-{i % 2}" for i in range(6)}
    (tmp_path / "lanes.json").write_text(json.dumps(lanes))
    env = {**os.environ, "PYTHONPATH": str(STARTUP), "WPT_TEST_LANES": str(tmp_path / "lanes.json")}
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-n", "4", "--dist", "loadgroup", "-p", "heavy_lanes",
                    "-p", "no:testmon", "test_lanes.py"], cwd=tmp_path, env=env, check=True, capture_output=True)
    ran = [text.split() for text in (tmp_path / "ran.txt").read_text().splitlines()]
    worker = {test: who for who, test, _ in ran}
    assert set(worker) >= set(lanes)  # the ids as collected, with no group added
    for lane in ("heavy-lane-0", "heavy-lane-1"):
        assert len({worker[test] for test in lanes if lanes[test] == lane}) == 1
    assert worker["test_lanes.py::test_heavy_0"] != worker["test_lanes.py::test_heavy_1"]


def test_a_test_s_peak_counts_the_programs_it_starts_and_its_largest_measure_is_kept(ci, tmp_path):
    # through pytest and the plugin, as ci/tests.py runs them: a test whose child holds 200 MB
    (tmp_path / "test_child.py").write_text(
        "import subprocess, sys\n"
        "def test_child():\n"
        "    subprocess.run([sys.executable, '-c', \"import time; held = b'x' * (200 << 20); time.sleep(2)\"])\n"
        "def test_light():\n"
        "    pass\n")
    peaks = tmp_path / "peaks"
    env = {**os.environ, "PYTHONPATH": str(STARTUP), "WPT_TEST_PEAKS": str(peaks)}
    for _ in range(2):  # measured twice: the larger peak of each stays
        subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "memory_peaks",
                        "-p", "no:testmon", str(tmp_path / "test_child.py")], cwd=tmp_path, env=env, check=True,
                       capture_output=True)
    found = ci.tests.read_peaks(peaks)
    if not found:
        pytest.skip("this machine does not say how much memory a process takes")
    assert found["test_child.py::test_child"] > found["test_child.py::test_light"] + 150e6
    assert len(list(peaks.glob("*.jsonl"))) == 2


def test_a_program_s_file_adds_all_its_lines_to_what_the_test_itself_ran(ci, tmp_path, monkeypatch):
    # an edit in a function only the program ran must select the test, even when the
    # test's own process ran other lines of the same file
    source = tmp_path / "packages" / "a" / "src" / "a.py"
    source.parent.mkdir(parents=True)
    source.write_text("one\ntwo\nthree\n")
    monkeypatch.setattr(ci.child_files, "FOLDER", tmp_path / "child-files")
    log = ci.child_files.folder_of("t.py::test")
    log.mkdir(parents=True)
    (log / "1").write_text("packages/a/src/a.py\npackages/gone/src/gone.py\n")
    nodes = {"t.py::test": {"packages/a/src/a.py": {2}, "t.py": {1}, "scripts/no-extension": {1}}}
    assert ci.child_files.with_child_files(nodes, tmp_path) == {
        "t.py::test": {"packages/a/src/a.py": {1, 2, 3}, "t.py": {1}}}


def started(folder, prefix, *command):
    """Runs a Python program under the startup file."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(STARTUP), str(folder / "packages/p/src")]),
           "WPT_CI_PYTHON": prefix, "WPT_CHILD_FILES": str(folder / "log")}
    env.pop("WPT_CPU", None)
    return subprocess.run([sys.executable, *command], cwd=folder, env=env, capture_output=True, text=True)


@pytest.fixture
def source(tmp_path):
    """A folder holding a source package, and its folder for what programs write."""
    package = tmp_path / "packages" / "p" / "src" / "p"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "imported.py").write_text("")
    (package / "by_path.py").write_text("")
    (package / "__main__.py").write_text("import p.imported\nimport importlib.util as u\n"
                                         "s = u.spec_from_file_location('by_path', 'packages/p/src/p/by_path.py')\n"
                                         "s.loader.exec_module(u.module_from_spec(s))\n")
    (tmp_path / "log").mkdir()
    return tmp_path


def test_a_program_writes_every_file_of_ours_it_loads_whichever_way_it_loads_it(source):
    assert started(source, sys.prefix, "-m", "p").returncode == 0
    written = {line for log in (source / "log").iterdir() for line in log.read_text().split()}
    assert written == {f"packages/p/src/p/{name}.py" for name in ("__init__", "__main__", "imported", "by_path")}


def test_only_the_project_s_python_acts_on_the_startup_file(source):
    # Mercurial is a Python program, which logging inside it broke
    assert started(source, "/another/python", "-m", "p").returncode == 0
    assert list((source / "log").iterdir()) == []


def test_triton_cannot_be_imported_under_the_cpu_setting_in_the_project_s_python():
    env = {**os.environ, "PYTHONPATH": str(STARTUP), "WPT_CI_PYTHON": sys.prefix, "WPT_CPU": "1"}
    code = "try:\n    import triton.language\nexcept ModuleNotFoundError as error:\n    print(error.name)"
    assert subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                          text=True).stdout.strip() == "triton"


def test_an_edit_only_a_started_program_runs_selects_the_test(tmp_path):
    # through pytest-testmon itself: the plugin extends one of its internals
    package = tmp_path / "packages" / "p" / "src" / "p"
    package.mkdir(parents=True)
    module = package / "__init__.py"
    module.write_text("def used():\n    return 1\n")
    (tmp_path / "pyproject.toml").write_text("[tool.pytest.ini_options]\n")
    (tmp_path / "test_it.py").write_text(
        "import subprocess, sys\n"
        "def test_started():\n"
        "    subprocess.run([sys.executable, '-c', 'import p; p.used()'], check=True)\n"
        "def test_alone():\n"
        "    pass\n")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(STARTUP), str(package.parent)]),
           "WPT_CI_PYTHON": sys.prefix, "TESTMON_DATAFILE": str(tmp_path / "record")}

    def tests_that_ran():
        done = subprocess.run([sys.executable, "-m", "pytest", "-p", "child_files", "--testmon-forceselect", "-v",
                               "-p", "no:cacheprovider", "--rootdir", str(tmp_path)], cwd=tmp_path, env=env,
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stdout + done.stderr
        return sorted(text.split("::")[1].split()[0] for text in done.stdout.splitlines() if " PASSED" in text)

    assert tests_that_ran() == ["test_alone", "test_started"]
    assert tests_that_ran() == []
    module.write_text("def used():\n    return 2\n")
    assert tests_that_ran() == ["test_started"]


def test_the_last_green_commit_is_the_newest_successful_run_s_when_this_clone_holds_it(ci, clone, tmp_path_factory,
                                                                                       monkeypatch):
    root, git, commit = clone
    monkeypatch.setattr(ci.last_green, "ROOT", root)
    programs = tmp_path_factory.mktemp("programs")
    gh = programs / "gh"
    monkeypatch.setenv("PATH", f"{programs}{os.pathsep}{os.environ['PATH']}")

    def answers(text, code=0):
        gh.write_text(f"#!/bin/sh\necho '{text}'\nexit {code}\n")
        gh.chmod(0o755)
        return ci.last_green.last_green("o/r", "main", "push")

    if os.name == "nt":
        pytest.skip("the stand-in for gh is a shell script")
    assert answers(commit) == commit
    assert answers("") is None  # no green run
    assert answers("0" * 40) is None  # a commit this clone does not hold
    assert answers("refused", 1) is None
