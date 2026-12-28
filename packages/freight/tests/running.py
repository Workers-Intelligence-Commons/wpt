"""The freight as the tests run it: started as its administrator starts it, in
a process of its own on a free port, between a stand-in depot and a
stand-in dock (stand_ins.py), and called over HTTP as a caller does. Every
answer is checked against openapi.yaml."""

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
from pathlib import Path
from urllib.parse import urlencode

import httpx2

from described import Description
from programs import WALK, code
from stand_ins import StandInDepot, StandInDock

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "a caller's own token"
LONGEST = 120  # seconds a test waits for what should take a few
OPEN = ("queued", "running")


class Refusal(AssertionError):
    """The service answered with a problem: its status, and what it said."""

    def __init__(self, said: dict):
        super().__init__(f"{said['code']}: {said['detail']}")
        self.code, self.detail, self.said = said["code"], said["detail"], said


class Freight:
    """A freight at home in folder, between a depot and a dock; start() runs it, on what it left there before."""

    def __init__(self, folder: Path, sandbox: str):
        self.folder, self.home = folder, folder / "home"
        self.depot, self.dock = StandInDepot(), StandInDock()
        self.description = Description(ROOT / "openapi.yaml")
        self.answered = set()  # the operations that gave an answer other than a problem
        self.process = self.url = None
        self.lines: list[str] = []  # what the service printed
        self._printed = threading.Condition()
        self.tokens = folder / "tokens"
        self.tokens.write_text(f"# who may ask for work\n\nwpt {hashlib.sha256(TOKEN.encode()).hexdigest()}\n")
        self.tokens.chmod(0o600)
        kept = {name: os.environ[name] for name in ("PATH", "SYSTEMROOT", "HOME", "LANG") if name in os.environ}
        self.environ = {**kept, "FREIGHT_HOME": str(self.home), "FREIGHT_TOKENS": str(self.tokens),
                        "DEPOT": self.depot.url, "DOCK": self.dock.url, "DOCK_TOKEN": self.dock.TOKEN,
                        "FREIGHT_SANDBOX": sandbox}
        self.snapshot = None

    # The service

    def command(self, *argv: str, **settings) -> subprocess.Popen:
        """The freight command started with those settings, in a folder without a settings file."""
        return subprocess.Popen([sys.executable, "-m", "freight_app", *argv], cwd=self.folder, text=True,
                                env={**self.environ, **settings}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def start(self, **settings):
        self.process, started = self.command("serve", "--port", "0", **settings), threading.Event()

        def follow(stream):
            for line in stream:
                with self._printed:
                    self.lines.append(line)
                    self._printed.notify_all()
                if found := re.search(r"listening on (http://\S+)", line):
                    self.url = found[1]
                    started.set()
            started.set()
        self._follower = threading.Thread(target=follow, args=(self.process.stdout,), daemon=True)
        self._follower.start()
        assert started.wait(LONGEST) and self.process.poll() is None, "".join(self.lines)
        return self

    def stop(self, how=signal.SIGTERM) -> int:
        """Stop the service, as its administrator does or, with SIGKILL, as a crash does: its exit code."""
        self.process.send_signal(how)
        ended = self.process.wait(LONGEST)
        self._follower.join(LONGEST)
        self.process.stdout.close()
        self.process = None
        return ended

    def close(self):
        for one in (self.depot, self.dock):
            one.close()  # first, so that no job waits for one
        if self.process is not None:
            self.stop(signal.SIGKILL)

    def hold(self, operation: str):
        """The next request of that operation, of the depot or of the dock, waits (stand_ins.StandIn.hold)."""
        return next(one for one in (self.depot, self.dock) if operation in one.description.operations).hold(operation)

    def wait_said(self, text: str):
        """Wait until the service printed text."""
        with self._printed:
            assert self._printed.wait_for(lambda: text in self.said, LONGEST), f"never said {text!r}: {self.said}"

    @property
    def said(self) -> str:
        return "".join(self.lines)

    # A caller

    def ask(self, method: str, path: str, body=None, token: str | None = TOKEN, content: bytes | None = None, **query):
        """The JSON of the answer, checked against the description. Refusal for a problem."""
        query = {name: value for name, value in query.items() if value is not None}
        data = content if content is not None else None if body is None else json.dumps(body).encode()
        answer = httpx2.request(method, f"{self.url}{path}" + (f"?{urlencode(query)}" if query else ""), content=data,
                                headers={**({"Authorization": f"Bearer {token}"} if token else {}),
                                         **({"Content-Type": "application/json"} if data is not None else {})},
                                timeout=LONGEST)
        operation, _ = self.description.found(method, path)
        self.description.check_answer(operation, answer.status_code, answer.headers, answer.content)
        if not answer.is_success:
            raise Refusal(answer.json())
        self.answered.add(operation.id)
        return answer.json()

    def ended(self, job: str) -> dict:
        found = {"state": "queued"}
        while found["state"] in OPEN:
            assert self.process.poll() is None, self.said
            found = self.ask("GET", f"/v1/jobs/{job}", wait=5)
        return found

    def run(self, request: dict) -> dict:
        """The job of the request, once it ended."""
        return self.ended(self.ask("POST", "/v1/jobs", request)["id"])

    def deliver(self, request: dict) -> dict:
        """The delivery note of the request."""
        found = self.run(request)
        assert found["state"] == "done", found["problem"]
        return found["answer"]

    def pages(self, path: str, name: str, limit: int | None = None) -> list[dict]:
        found, after = [], None
        while True:
            page = self.ask("GET", path, token=None, after=after, limit=limit)
            found += page[name]
            after = page["after"]
            if after is None:
                return found

    def flags(self, note: dict) -> dict[str, list[str]]:
        """{id: flags} of the delivery's read log."""
        return {one["id"]: one["flags"] for one in self.pages(f"/v1/deliveries/{note['key']}/reads", "reads")}

    def file(self, note: dict, path: str) -> bytes:
        """A file of the delivery, as the dock holds it, once it is the one its note names."""
        (one,) = [one for one in note["files"] if one["path"] == path]
        found = self.dock.files[one["key"]]
        assert (hashlib.sha256(found).hexdigest(), len(found)) == (one["sha256"], one["bytes"])
        return found

    def request(self, walk: str = WALK, inputs: dict | None = None, packages: list | None = None, **settings) -> dict:
        """The request of that program (WALK by default) with those settings, on the depot's first snapshot."""
        sent = code(walk=walk)
        return {"depot": self.depot.url,
                "snapshot": {"name": self.snapshot["name"], "owner": self.snapshot["owner"],
                             "change": self.snapshot["at_change"], "digest": self.snapshot["digest"]},
                "code": sent if packages is None else {**sent, "packages": packages}, "settings": settings,
                "inputs": inputs or {}}
