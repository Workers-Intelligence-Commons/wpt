"""wpt doctor: check this machine before work, in one pass, and print what
is missing and how to fix each thing. It changes nothing and writes no
record, so it runs on a machine whose dock does not answer; the dock
check proves the dock answers.

    dock       DOCK gives the address of a dock that answers, of a version this WPT was made for,
               and DOCK_TOKEN the token a run writes to it with; whether the dock knows that token shows at the first write
    freight    FREIGHT, when it is set, gives the address of a freight that can run jobs, of a
               version this WPT was made for: only
               wpt build-resources and wpt purity ask it anything
    PyTorch    a build is installed, and a GPU it can use is here; a machine that trains
               through the gpu workers WPT_GPU_WORKERS lists needs none of its own
    attention  what computes the attention here (wpt_model.kernels; WPT_KERNELS names it), and
               the CUDA compiler TileLang's kernels need, on an NVIDIA GPU; nothing to check when
               WPT_GPU_WORKERS lists the gpu workers, where it is decided
    Rust       rustc and cargo, which build the tokenizer
    disk       the free space of the repository's disk: a fact, with no verdict
    checkout   no uncommitted or untracked files, which change every key on the code

Exit codes: 0 nothing is missing, 1 something is, 2 refused: not in a checkout of
the repository.
"""

import argparse
import os
import shutil
import subprocess
import sys

from wpt_orders import OrderError, Orders
from wpt_services import dock as dock_api
from wpt_services import freight as freight_api
from wpt_services.errors import DockError, DockSettingError, FreightError, FreightSettingError, WrongVersion
from wpt_services.settings import setting, token
from wpt_utils.env import read_env_file
from wpt_utils.lines import ERROR, INFO, say
from wpt_utils.programs import MissingTool, program

MISSING, REFUSED = 1, 2
SETUP = "run `uv run scripts/setup.py`, which installs the build for this machine's GPU"
VERSIONS = "run a service and a WPT that go together, as the line says"


def check_dock(root, environ) -> tuple[list, object]:
    """(its findings, the dock, None when it does not answer)."""
    try:
        dock = dock_api.url(root / ".env", environ)
        version = dock_api.ready(dock)  # a read: the dock has to answer
    except DockSettingError as error:
        return [(False, f"dock: {error}", "set DOCK, in the environment or in .env, as the line says")], None
    except WrongVersion as error:
        return [(False, f"dock: {error}", VERSIONS)], None
    except DockError as error:
        return [(False, f"dock: {error}", "start the dock (`dock serve`), or correct DOCK in the environment or in "
                                          ".env")], None
    if token("DOCK", root / ".env", environ) is None:
        return [(True, f"dock: {dock}, version {version}", None),
                (False, "dock: DOCK_TOKEN is not set: a run only reads", "put in DOCK_TOKEN the token whose sha256 the "
                 "file the dock's DOCK_TOKENS names holds")], dock
    return [(True, f"dock: {dock}, version {version}", None)], dock


def check_freight(root, environ) -> list:
    if setting("FREIGHT", root / ".env", environ) is None:
        return []
    try:
        freight = freight_api.url(root / ".env", environ)
        version = freight_api.ready(freight)
    except FreightSettingError as error:
        return [(False, f"freight: {error}", "correct FREIGHT, in the environment or in .env, as the line says")]
    except WrongVersion as error:
        return [(False, f"freight: {error}", VERSIONS)]
    except FreightError as error:
        return [(False, f"freight: {error}", "start the freight (`freight serve`), or what the line says it lacks")]
    return [(True, f"freight: {freight}, version {version}", None)]


def check_torch(environ) -> tuple[list, object]:
    """(its findings, the device PyTorch would train on here, None without
    PyTorch)."""
    try:
        import torch

        from wpt_utils.device import describe, select_device
    except ImportError:
        return [(False, "PyTorch: not installed", SETUP)], None
    device = select_device()
    built = f"PyTorch {torch.__version__}"
    if device.type != "cpu":
        try:
            (torch.zeros(1, device=device) + 1).item()
        except RuntimeError as error:
            return [(False, f"{built}: {describe(device)} does not run: {error}", SETUP)], None
        return [(True, f"{built}: {describe(device)}", None)], device
    if environ.get("WPT_GPU_WORKERS"):
        return [(True, f"{built}: no GPU here, and WPT_GPU_WORKERS names the gpu workers", None)], device
    return [(False, f"{built}: no GPU it can use", f"on a machine with a GPU, {SETUP}; or list gpu workers in "
             "WPT_GPU_WORKERS")], device


def check_attention(device, environ) -> list:
    import torch

    from wpt_model.kernels import KernelUnavailable, kernels, nvcc

    try:
        chosen = kernels(device, environ.get("WPT_KERNELS"))
    except (KernelUnavailable, ValueError) as error:
        return [(False, f"attention: {error}", "name other kernels with --kernels or WPT_KERNELS, or fix what the "
                 "line says")]
    found = [(True, f"attention: {chosen.NAME + ' kernels' if chosen else 'PyTorch'}", None)]
    if device.type == "cuda" and torch.version.cuda:
        compiler = nvcc()
        found.append((compiler is not None, f"nvcc: {compiler or 'not found'}",
                      None if compiler else "TileLang's kernels need it: install the CUDA Toolkit and put nvcc on "
                      "PATH or set CUDA_HOME; the Triton kernels run without it"))
    return found


def check_rust() -> list:
    found = []
    for name in ("rustc", "cargo"):
        try:
            version = subprocess.run([program(name), "--version"], capture_output=True, text=True, check=True)
            found.append((True, version.stdout.strip(), None))
        except (MissingTool, OSError, subprocess.CalledProcessError):
            found.append((False, f"{name}: not found", "install a Rust toolchain (https://rustup.rs): the tokenizer "
                          "is built from source"))
    return found


def check_disk(root) -> list:
    free = shutil.disk_usage(root).free
    return [(True, f"disk: {free / 10**9:,.1f} GB free in {root}", None)]


def check_checkout(root) -> list:
    try:
        listed = subprocess.run([program("git"), "status", "--porcelain"], cwd=root, capture_output=True, text=True,
                                encoding="utf-8", errors="replace", check=True).stdout
    except (MissingTool, OSError, subprocess.CalledProcessError) as error:
        return [(False, f"checkout: {error}", "install git, and work in a clone of the repository")]
    lines = listed.splitlines()
    if not lines:
        return [(True, "checkout: no uncommitted or untracked files", None)]
    untracked = sum(line.startswith("??") for line in lines)
    return [(False, f"checkout: {len(lines) - untracked} uncommitted and {untracked} untracked files, which change "
             "every key on the code", "commit them, or remove them")]


def main(argv=None):
    code = _main(sys.argv[1:] if argv is None else list(argv))
    if code:
        sys.exit(code)


def _main(argv) -> int:
    parser = argparse.ArgumentParser(prog="wpt doctor", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    try:
        root = Orders.find().root
    except OrderError as error:
        say(f"{type(error).__name__}: {error}", ERROR)
        return REFUSED
    environ = {**read_env_file(root / ".env"), **{key: value for key, value in os.environ.items() if value}}
    found, _ = check_dock(root, environ)
    found += check_freight(root, environ)
    torch_found, device = check_torch(environ)
    found += torch_found
    if device is not None and not environ.get("WPT_GPU_WORKERS"):
        found += check_attention(device, environ)
    found += check_rust() + check_disk(root) + check_checkout(root)
    for good, text, fix in found:
        level = INFO if good else ERROR
        say(f"{'ok' if good else 'MISSING'}  {text}", level, sys.stdout)
        if fix:
            say(f"    fix: {fix}", level, sys.stdout)
    missing = sum(not good for good, _, _ in found)
    say("nothing is missing" if not missing else f"{missing} thing(s) missing", ERROR if missing else INFO, sys.stdout)
    return MISSING if missing else 0
