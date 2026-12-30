"""The dock, the depot and the freight as WPT's tests run them: each a program
of its own started by its command (`dock serve`, `depot serve`, `freight
serve`), on a free port, in a folder of the test's own, and called as any
caller does. No test imports a module of theirs.

    dock(folder)                      the address of a dock that keeps its files in folder
    depot(file)                       the address of the depot of that file (new_depot makes one)
    freight(folder, depot, dock)      the address of a freight whose home is folder, between those two
    folder(address)                   the folder of a dock this process started
    stop(address), start_again(address), freeze(address)
                                      a service stopped as its administrator stops it (killed with kill=True),
                                      started again on the same port and the same folder, or left there, answering
                                      nothing
    stop_since(mark)                  stop every service started since mark = started()

TOKEN is the token each one knows the tests by. A service still running when
the test process ends is stopped then.
"""

import atexit
import hashlib
import os
import re
import signal
import subprocess
import sys
import sysconfig
import threading
import time
from pathlib import Path

from wpt_services import dock as docks
from wpt_services import freight as freights

TOKEN = "the-tests-own-token"
LISTENS = re.compile(r" on http://(?:127\.0\.0\.1|\[::1\]):(\d+)")  # where each service says it listens
LONGEST = 120  # seconds a service has to start or to stop, on a machine under load
PLAIN = ("PATH", "SYSTEMROOT", "HOME", "LANG", "TMPDIR", "TEMP", "TMP", "XDG_RUNTIME_DIR")
_running: dict[str, "Service"] = {}


class Service:
    """One service: its command, its settings, its folder; process is the program that runs it now."""

    def __init__(self, name: str, settings: dict, folder: Path):
        self.name, self.settings, self.folder = name, settings, Path(folder)
        self.lines: list[str] = []  # everything it printed
        self.process, self.port = None, 0

    def start(self) -> str:
        program = Path(sysconfig.get_path("scripts")) / self.name
        environ = {name: os.environ[name] for name in PLAIN if name in os.environ}
        self.process = subprocess.Popen(
            [str(program), "serve", "--port", str(self.port)], env={**environ, **self.settings}, cwd=self.folder,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            start_new_session=sys.platform != "win32")
        listening = threading.Event()
        threading.Thread(target=self._read, args=(self.process, listening), daemon=True).start()
        if not listening.wait(LONGEST) or not self.port:
            self.stop(kill=True)
            raise AssertionError(f"{self.name} serve did not start:\n" + "\n".join(self.lines))
        return f"http://127.0.0.1:{self.port}"

    def _read(self, process, listening):
        for line in process.stdout:
            self.lines.append(line.rstrip("\n"))
            if not listening.is_set() and (found := LISTENS.search(line)):
                self.port = int(found[1])
                listening.set()
        listening.set()  # it ended: start() says what it printed

    def stop(self, kill: bool = False):
        if self.process is None:
            return
        if self.process.poll() is None:
            if kill and sys.platform != "win32":
                os.killpg(self.process.pid, signal.SIGKILL)  # with the programs it started
            elif kill:
                self.process.kill()
            else:
                self.process.terminate()
        try:
            self.process.wait(LONGEST)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process = None


def _started(name: str, settings: dict, folder: Path) -> str:
    service = Service(name, settings, folder)
    address = service.start()
    _running[address] = service
    return address


def _tokens(folder: Path) -> str:
    """The file of who may write or ask for work: the tests alone."""
    path = folder / "service-tokens"
    if not path.exists():
        path.write_text(f"tests {hashlib.sha256(TOKEN.encode()).hexdigest()}\n", encoding="utf-8", newline="\n")
        path.chmod(0o600)
    return str(path)


def dock(folder) -> str:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    address = _started("dock", {"DOCK_STORE": folder.absolute().as_uri(), "DOCK_TOKENS": _tokens(folder.parent)},
                       folder.parent)
    return docks.url(environ={"DOCK": address, "DOCK_TOKEN": TOKEN})  # this process may write to it from now on


def depot_command(arguments: list[str], folder, **settings):
    """The command `depot` with those arguments, run to its end in folder, with those settings."""
    environ = {name: os.environ[name] for name in PLAIN if name in os.environ}
    done = subprocess.run([str(Path(sysconfig.get_path("scripts")) / "depot"), *arguments], capture_output=True,
                          text=True, encoding="utf-8", timeout=LONGEST, cwd=folder, env={**environ, **settings})
    assert done.returncode == 0, done.stderr


def new_depot(file, name: str, maintainer: str = "Ada Writer", contact: str = "ada@example.org") -> Path:
    """An empty depot in the new file."""
    depot_command(["new", str(file), "--name", name, "--maintainer", maintainer, "--takedown-contact", contact],
                  Path(file).parent)
    return Path(file)


def depot(file) -> str:
    return _started("depot", {"DEPOT": str(Path(file).absolute())}, Path(file).parent)


def freight(folder, depot: str, dock: str, sandbox: str | None = None) -> str:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    address = _started("freight", {"FREIGHT_HOME": str(folder.absolute()), "FREIGHT_TOKENS": _tokens(folder.parent),
                                   "DEPOT": depot, "DOCK": dock, "DOCK_TOKEN": TOKEN,
                                   "FREIGHT_SANDBOX": sandbox or usable_sandbox()}, folder.parent)
    return freights.url(environ={"FREIGHT": address, "FREIGHT_TOKEN": TOKEN})


def usable_sandbox() -> str:
    """bwrap where it runs a program, as in the containers' image, else none: what the tests send is WPT's own code."""
    try:
        done = subprocess.run(["bwrap", "--ro-bind", "/", "/", "--unshare-all", "true"], capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return "none"
    return "bwrap" if done.returncode == 0 else "none"


def folder(address: str) -> Path:
    """The folder a dock started here keeps its files in."""
    return Path(_running[address].settings["DOCK_STORE"].removeprefix("file://"))


def printed(address: str) -> list[str]:
    return _running[address].lines


def stop(address: str, kill: bool = False):
    _running[address].stop(kill)


def freeze(address: str):
    """The service stays there and answers nothing, until stop(kill=True)."""
    os.killpg(_running[address].process.pid, signal.SIGSTOP)


def start_again(address: str):
    service = _running[address]
    end = time.monotonic() + LONGEST
    while True:
        try:
            assert service.start() == address
            return
        except AssertionError:  # its port may stay taken for a moment
            if time.monotonic() > end:
                raise
            time.sleep(0.2)


def started() -> int:
    return len(_running)


def stop_since(mark: int):
    for address in list(_running)[mark:]:
        _running.pop(address).stop()


atexit.register(stop_since, 0)
