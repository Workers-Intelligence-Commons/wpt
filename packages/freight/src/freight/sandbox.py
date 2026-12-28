"""Where the freight runs the code a request sends (docs/api/freight.md,
"The sandbox"): a child process that reaches no network, reads only what
the freight hands it, writes only the folders it names, and runs under
bounded resources.

A sandbox turns a command into the command that runs it confined
(command) and gives the limits the process starts under (limits). What it
hands the program read-only is the Python the freight's environment was
made from, its interpreter and its standard library alone (python,
environment), and the folders the job names (the code, its packages). The
packages installed for that Python, or for the freight, are not on the
program's import path, and bwrap hides the folders of those that lie among
the system's (hidden). Nothing else of the machine is visible: no home
folder, no settings file.

    Bubblewrap(limits)   bwrap (bubblewrap): its own user, network, process, IPC and host-name namespaces, every
                         capability dropped, a fresh /tmp of TMP_BYTES, the system's /usr and its libraries read-only
    Unconfined(limits)   no confinement at all but the limits: for a test machine that cannot run bwrap only
    chosen(name, ...)    the sandbox named (BWRAP by default), with its limits
    configured()         the sandbox the settings name: FREIGHT_SANDBOX, FREIGHT_MEMORY, FREIGHT_CPU_SECONDS
    start(sandbox, argv, readable, writable)   the process started, its standard input and output piped
    check(sandbox)       run a probe inside: SandboxUnavailable when it cannot run or is not confined

A process past a limit is stopped by the kernel: past its memory it fails
to allocate, past its processor seconds it is killed, past its file size a
write fails.
"""

import os
import shutil
import site
import subprocess
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path

from .code import BOOT
from .settings import setting, whole

try:
    import resource
except ImportError:  # Windows sets no such limits: only Unconfined runs there, without them
    resource = None

BWRAP, NONE = "bwrap", "none"  # the values of FREIGHT_SANDBOX
TMP_BYTES = 256 << 20  # the size of the /tmp a program writes into, in memory
SYSTEM = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/etc/ld.so.cache", "/etc/ld.so.conf",
          "/etc/ld.so.conf.d", "/etc/localtime")  # what of the system a program reads, when it exists


class SandboxUnavailable(Exception):
    """The sandbox cannot run a program here, or would not confine it: no code runs."""


@dataclass(frozen=True)
class Limits:
    """The resources a program runs under: memory, its address space in bytes; cpu_seconds, its processor time
    (None: no limit); file_bytes, the largest file it may write; open_files, the files it may hold open."""
    memory: int
    cpu_seconds: int | None = None
    file_bytes: int = 64 << 30
    open_files: int = 4096

    def apply(self):
        """Set the limits on the calling process: run in the child, before the program starts."""
        if resource is None:
            return
        resource.setrlimit(resource.RLIMIT_AS, (self.memory, self.memory))
        resource.setrlimit(resource.RLIMIT_FSIZE, (self.file_bytes, self.file_bytes))
        resource.setrlimit(resource.RLIMIT_NOFILE, (self.open_files, self.open_files))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if self.cpu_seconds is not None:
            resource.setrlimit(resource.RLIMIT_CPU, (self.cpu_seconds, self.cpu_seconds))


def default_limits(memory: int | None = None, cpu_seconds: int | None = None) -> Limits:
    """The limits, memory three quarters of the machine's when not given."""
    if memory is None and hasattr(os, "sysconf"):
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") * 3 // 4
    return Limits(memory=memory or 0, cpu_seconds=cpu_seconds)


def python() -> str:
    """The interpreter a program runs on: the one the freight's environment was made from, which knows nothing of
    what that environment holds."""
    return getattr(sys, "_base_executable", None) or sys.executable


def environment() -> list[str]:
    """The folders of that Python a program reads, resolved: its prefix, its standard library and its interpreter's."""
    found = {sys.base_prefix, sys.base_exec_prefix, sysconfig.get_path("stdlib"),
             str(Path(python()).resolve().parent)}
    return sorted({str(Path(one).resolve()) for one in found if Path(one).exists()})


def hidden() -> list[str]:
    """The folders of installed packages that lie in what a program sees, resolved."""
    seen = [Path(one).resolve() for one in (*SYSTEM, *environment()) if Path(one).is_dir()]
    found = {Path(one).resolve() for one in (*site.getsitepackages([sys.base_prefix, sys.base_exec_prefix]), *sys.path)
             if Path(one).name in ("site-packages", "dist-packages") and Path(one).is_dir()}
    return sorted(str(one) for one in found if any(one.is_relative_to(folder) for folder in seen))


def links(bound: list[str]) -> list[tuple[str, str]]:
    """[(target, path)] of each symbolic link the interpreter's path passes through, itself or a folder of it,
    outside the folders bound: made again in the sandbox, so the interpreter finds its prefix as it does outside."""
    found, seen = [], set()
    pending = [Path(python())]
    while pending:
        path = pending.pop()
        for at in range(2, len(path.parts) + 1):
            prefix = Path(*path.parts[:at])
            if prefix in seen or not prefix.is_symlink():
                continue
            seen.add(prefix)
            target = os.readlink(prefix)
            if not any(prefix.is_relative_to(one) for one in bound):
                found.append((target, str(prefix)))
            pending.append((prefix.parent / target).joinpath(*path.parts[at:]))
            break
    return found


def program_argv(code_folder: Path, entry: str, packages: Path | None = None) -> list[str]:
    """The command that runs code written in code_folder from its entry (freight.code), with the packages installed
    in the folder packages."""
    return [python(), "-I", "-S", "-B", "-c", BOOT, str(code_folder), entry, *([str(packages)] if packages else [])]


class Bubblewrap:
    """Confinement by bwrap: the program sees the system's libraries and Python's own read-only, the
    folders readable read-only, the folders writable read-write, a /tmp of its own, and nothing else; it has no
    network, no capability, its own process tree, and dies with the freight."""

    name = BWRAP

    def __init__(self, limits: Limits):
        self.limits = limits

    def command(self, argv: list[str], readable: list[str], writable: list[str]) -> list[str]:
        made = [shutil.which("bwrap") or "bwrap", "--unshare-all", "--die-with-parent", "--new-session",
                "--cap-drop", "ALL", "--clearenv", "--setenv", "HOME", "/tmp", "--setenv", "PYTHONHASHSEED", "0",
                "--setenv", "LANG", "C.UTF-8", "--proc", "/proc", "--dev", "/dev",
                "--size", str(TMP_BYTES), "--tmpfs", "/tmp"]
        for path in SYSTEM:
            place = Path(path)
            if place.is_symlink():
                made += ["--symlink", os.readlink(place), path]
            elif place.exists():
                made += ["--ro-bind", path, path]
        bound = [*environment(), *readable]
        for path in environment():
            made += ["--ro-bind", path, path]
        for path in hidden():
            made += ["--tmpfs", path]
        for path in readable:
            made += ["--ro-bind", path, path]
        for target, path in links(bound):
            made += ["--symlink", target, path]
        for path in writable:
            made += ["--bind", path, path]
        return [*made, "--chdir", "/tmp", *argv]


class Unconfined:
    """No confinement but the limits: the program sees the whole machine. Only for a test machine where bwrap
    cannot run (FREIGHT_SANDBOX=none)."""

    name = NONE

    def __init__(self, limits: Limits):
        self.limits = limits

    def command(self, argv: list[str], readable: list[str], writable: list[str]) -> list[str]:
        return list(argv)


def chosen(name: str | None = None, memory: int | None = None, cpu_seconds: int | None = None):
    """The sandbox named (BWRAP when None, NONE), with its limits (default_limits). SandboxUnavailable for another
    name, and for bwrap on a machine without it."""
    limits = default_limits(memory, cpu_seconds)
    name = name or BWRAP
    if name == NONE:
        return Unconfined(limits)
    if name != BWRAP:
        raise SandboxUnavailable(f"FREIGHT_SANDBOX is {BWRAP} or {NONE}, not {name!r}")
    if shutil.which("bwrap") is None:
        raise SandboxUnavailable("bwrap (bubblewrap) is not installed: the freight runs no code without a sandbox; "
                                 f"install it, or on a test machine set FREIGHT_SANDBOX={NONE}")
    return Bubblewrap(limits)


def configured():
    """The sandbox the settings name, each read from the environment, else from the .env file of the working
    folder: FREIGHT_SANDBOX (BWRAP, the default, or NONE), FREIGHT_MEMORY (the bytes of address space a program
    may take; three quarters of the machine's by default) and FREIGHT_CPU_SECONDS (the processor seconds it may
    take; no limit by default). SandboxUnavailable as chosen says."""
    return chosen(setting("FREIGHT_SANDBOX"), whole("FREIGHT_MEMORY"), whole("FREIGHT_CPU_SECONDS"))


def start(sandbox, argv: list[str], readable: list[str], writable: list[str]) -> subprocess.Popen:
    """The program argv started in the sandbox under its limits, reading the folders readable and writing the
    folders writable, its standard input and output piped, its standard error the freight's."""
    command = sandbox.command(argv, [str(Path(one).resolve()) for one in readable],
                              [str(Path(one).resolve()) for one in writable])
    environ = None if sandbox.name == BWRAP else {**_plain_environ(), "PYTHONHASHSEED": "0"}
    return subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=environ,
                            preexec_fn=sandbox.limits.apply if resource is not None else None, close_fds=True)


PROBE = r'''
import os, socket, sys
seen = []
try:
    socket.create_connection(("192.0.2.1", 80), timeout=1)
    seen.append("reached the network")
except OSError:
    pass
for path in sys.argv[1:]:
    if os.path.exists(path):
        seen.append(f"sees {path}")
print("\n".join(seen) or "confined")
'''


def check(sandbox) -> str:
    """Run a probe in the sandbox: what it said, "confined" when it reached no network and did not see a
    file this call writes in the machine's temporary folder. SandboxUnavailable when the sandbox
    cannot start a program, or for bwrap when it is not confined."""
    import tempfile

    with tempfile.NamedTemporaryFile(prefix="freight-probe-") as secret:
        try:
            process = start(sandbox, [python(), "-I", "-S", "-c", PROBE, secret.name], [], [])
            out, _ = process.communicate(timeout=60)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise SandboxUnavailable(f"the sandbox {sandbox.name} cannot start a program: {error}") from None
    said = out.decode("utf-8", "replace").strip()
    if process.returncode != 0:
        raise SandboxUnavailable(f"the sandbox {sandbox.name} cannot start a program (exit code "
                                 f"{process.returncode}): {said or 'nothing said'}")
    if sandbox.name == BWRAP and said != "confined":
        raise SandboxUnavailable(f"the sandbox {sandbox.name} does not confine its program: {said}")
    return said


def _plain_environ() -> dict:
    """What an unconfined program keeps of the freight's environment: the search path alone."""
    return {name: os.environ[name] for name in ("PATH", "SYSTEMROOT") if name in os.environ}
