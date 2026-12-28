"""Stand-ins of the depot and of the dock, servers of this process that
answer the freight over HTTP from what they hold in memory. Each checks
every request it gets and every answer it gives against its description,
the copy the freight keeps (freight.peers), and keeps what does not match
in `faults`, which the fixtures of conftest.py find empty at the end.

A stand-in also fails as a far service does:

    silent     what becomes of the requests that come: None (answered), "closed" (the connection closed without a
               word), "busy" (`unavailable`, 503) or "proxy" (a proxy's 502, which is no problem of the description)
    cut        how many of its next answers of that operation end halfway: {operationId: count}
    hold(id)   the next request of that operation waits: a Hold, whose `reached` is set once it came, until `release`

    StandInDepot: texts, add, snapshot, erase
    StandInDock: files, put, note
"""

import hashlib
import json
import threading
from collections import Counter
from compression import zstd
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import freight.peers
from described import Description, Undescribed

PEERS = Path(freight.peers.__file__).parent
BINARY = "application/octet-stream"
LONG = 1000  # the bytes past which an answer is compressed, when the caller takes it
MOST_WAIT = 120  # seconds a request held waits at most


class Problem(Exception):
    def __init__(self, status: int, code: str, detail: str = "as the test wants"):
        super().__init__(detail)
        self.status, self.said = status, {"status": status, "code": code, "detail": detail}


class Hold:
    def __init__(self):
        self.reached, self.release = threading.Event(), threading.Event()


class StandIn:
    """One service. Each operation is a method of its operationId, given the parameters by name and the body: it
    gives (status, JSON value or bytes or None)."""

    def __init__(self, description: Path):
        self.description = Description(description)
        self.faults, self.asked, self.silent = [], [], None  # asked: (operationId, the parameters), as they came
        self.cut, self._holds = Counter(), {}
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), type("Handler", (_Handler,), {"stand_in": self}))
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    def close(self):
        for one in self._holds.values():
            one.release.set()
        self.server.shutdown()
        self.server.server_close()

    def hold(self, operation: str) -> Hold:
        self._holds[operation] = Hold()
        return self._holds[operation]

    def count(self, operation: str) -> int:
        return sum(one == operation for one, _ in self.asked)

    def refused(self, headers) -> bool:
        """Whether a request to an operation that needs a token came without one the service knows."""
        return True

    def answer(self, operation, given: dict, headers, body: bytes) -> tuple[int, str | None, bytes]:
        if operation.token and self.refused(headers):
            raise Problem(401, "unauthorized")
        held = self._holds.pop(operation.id, None)
        if held is not None:
            held.reached.set()
            held.release.wait(MOST_WAIT)
        value = json.loads(body) if (headers.get("Content-Type") or "").endswith("json") else body
        status, found = getattr(self, operation.id)(value, **given)
        if found is None or isinstance(found, bytes):
            return status, None if found is None else BINARY, found or b""
        return status, "application/json", json.dumps(found).encode()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    wbufsize = -1

    def log_message(self, *_):
        pass

    def _body(self) -> bytes:
        if self.headers.get("Transfer-Encoding", "").lower() != "chunked":
            return self.rfile.read(int(self.headers.get("Content-Length") or 0))
        found = []
        while size := int(self.rfile.readline(), 16):
            found.append(self.rfile.read(size))
            self.rfile.readline()
        self.rfile.readline()
        return b"".join(found)

    def _answer(self):
        service, body = self.stand_in, self._body()
        if service.silent == "closed":
            self.close_connection = True
            return
        if service.silent == "proxy":
            self._send(502, "text/html", b"<h1>Bad Gateway</h1>")
            return
        url = urlsplit(self.path)
        found = service.description.found(self.command, url.path)
        if found is None:
            service.faults.append(f"no route {self.command} {url.path}")
            self._send(404, None, b"")
            return
        operation, named = found
        query = dict(parse_qsl(url.query, keep_blank_values=True))
        service.asked.append((operation.id, {**named, **query}))
        try:
            if service.silent == "busy":
                raise Problem(503, "unavailable")
            service.description.check_request(operation, named, query, self.headers, body)
            status, kind, data = service.answer(operation, {**named, **query}, self.headers, body)
        except Problem as problem:
            status, kind, data = problem.status, "application/problem+json", json.dumps(problem.said).encode()
        except Exception as error:  # noqa: BLE001 told of at the end of the test
            service.faults.append(f"{operation.id}: {type(error).__name__}: {error}")
            status, kind = 400, "application/problem+json"
            data = b'{"status": 400, "code": "invalid", "detail": "a fault of the test"}'
        length = data if self.command == "HEAD" else None
        if length is not None:
            data, kind = b"", None
        try:
            service.description.check_answer(operation, status, {"Content-Type": kind}, data)
        except Undescribed as error:
            service.faults.append(str(error))
        self._send(status, kind, data, None if length is None else len(length), operation.id)

    do_GET = do_HEAD = do_PUT = do_POST = do_DELETE = _answer

    def _send(self, status: int, kind: str | None, data: bytes, length: int | None = None, operation: str = ""):
        self.send_response(status)
        if len(data) > LONG and "zstd" in self.headers.get("Accept-Encoding", ""):
            data = zstd.compress(data)
            self.send_header("Content-Encoding", "zstd")
        if kind is not None:
            self.send_header("Content-Type", kind)
        if status != 204:
            self.send_header("Content-Length", str(len(data) if length is None else length))
        self.end_headers()
        if self.stand_in.cut[operation] > 0 and status < 300:
            self.stand_in.cut[operation] -= 1
            data, self.close_connection = data[:len(data) // 2], True
        try:
            self.wfile.write(data)
            self.wfile.flush()
        except ConnectionError:  # the freight was stopped
            self.close_connection = True


class StandInDepot(StandIn):
    """A depot named fox. add: plain texts admitted; snapshot: one of every text held now; erase: the start of a text
    erased, in every revision."""

    LICENSE = {"id": "MIT", "name": "MIT License", "text": "Permission is hereby granted, free of charge.\n"}

    def __init__(self, name: str = "fox"):
        self.name, self.texts, self.snapshots, self.erased = name, {}, [], []
        super().__init__(PEERS / "depot.yaml")

    def add(self, *contents: str) -> list[str]:
        ids = [f"{self.name}-{number}" for number in range(len(self.texts) + 1, len(self.texts) + 1 + len(contents))]
        self.texts.update(zip(ids, contents))
        return ids

    def snapshot(self) -> dict:
        number, held = len(self.snapshots) + 1, sorted(self.texts)
        size = sum(len(self.texts[one].encode()) for one in held)
        self.snapshots.append({
            "id": f"{self.name}-s{number}", "owner": self.name, "name": f"s{number}", "change": 10 * number + 1,
            "at_change": 10 * number, "made_at": "2026-01-01T00:00:00+00:00", "origin": None, "note": None,
            "texts": len(held), "characters": sum(len(self.texts[one]) for one in held), "bytes": size,
            "digest": hashlib.sha256(json.dumps([number, held]).encode()).hexdigest(),
            "summary": {"kinds": {"text": {"texts": len(held)}}}, "held": held})
        return self.snapshots[-1]

    def erase(self, text: str) -> str:
        self.texts[text] = self.texts[text][5:]
        self.erased.append({"id": f"{self.name}-e{len(self.erased) + 1}", "change": 100 + len(self.erased),
                            "texts": [text]})
        return self.erased[-1]["id"]

    def _entry(self, text: str) -> dict:
        owner, _, number = text.rpartition("-")
        return {"key": str(int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], signed=True)), "owner": owner,
                "number": int(number), "id": text, "piece": None, "name": text, "revision": 1, "kind": "text",
                "tags": ["en"], "bytes": len(self.texts[text].encode())}

    def _listing(self, snapshot: str) -> list[dict]:
        return sorted((self._entry(one) for one in self._held(snapshot)), key=lambda one: int(one["key"]))

    def _held(self, snapshot: str) -> list[str]:
        for one in self.snapshots:
            if one["id"] == snapshot:
                return one["held"]
        raise Problem(404, "not_found", f"no snapshot {snapshot}")

    def _content(self, text: str, revision) -> bytes:
        if text not in self.texts or int(revision) != 1:
            raise Problem(404, "not_found", f"no revision {revision} of {text}")
        return self.texts[text].encode()

    def getHealth(self, _):
        return 204, None

    def getAbout(self, _):
        return 200, {"name": self.name, "maintainer": "Ada Writer", "takedown_contact": "ada@example.org",
                     "upstream": None, "format": 1, "revision": 1, "change": 10}

    def listSnapshots(self, _, owner=None, name=None, limit="100"):
        found = [{key: value for key, value in one.items() if key != "held"} for one in reversed(self.snapshots)
                 if name in (None, one["name"]) and (owner or self.name) == one["owner"]]
        return 200, found[:int(limit)]

    def readListing(self, body, snapshot):
        found = self._listing(snapshot)
        if body.get("after"):
            found = [one for one in found if int(one["key"]) > int(body["after"][0])]
        page = found[:min(body.get("limit", 4096), 4)]  # a depot may give less than asked, and here it does
        ended = len(page) == len(found)
        return 200, {"entries": page, "after": None if ended else
                     [page[-1]["key"], page[-1]["owner"], page[-1]["number"], -1]}

    def getListingSize(self, _, snapshot):
        return 200, {"entries": len(self._held(snapshot)), "long_texts": 0, "pieces": 0, "piece_characters": 1 << 20}

    def readSample(self, _, snapshot, points):
        return 200, self._listing(snapshot)[:int(points)]

    def findSnapshotTexts(self, body, snapshot):
        held = set(self._held(snapshot))
        return 200, {one: {name: self._entry(one)[name] for name in ("revision", "kind", "tags", "bytes")}
                     for one in body["ids"] if one in held}

    def findHeldTexts(self, body, snapshot):
        return 200, [one for one in body["ids"] if one in self._held(snapshot)]

    def getContent(self, _, text, revision, piece=None, start=None, end=None):
        found = self._content(text, revision)
        return 200, found if start is None else found.decode()[int(start):int(end)].encode()

    def readContents(self, body):
        found = [self._content(one["id"], one["revision"]) for one in body["asked"]]
        return 200, b"".join(b"%d\n%b" % (len(one), one) for one in found)

    def findMatches(self, body):
        return 200, [[[] if self._content(one["id"], one["revision"]).decode().count(selector["exact"]) == 1 else None
                      for selector in one["selectors"]] for one in body["asked"]]

    def findQuotedTexts(self, body):
        return 200, [[] for _ in body["asked"]]

    def findCredits(self, body):
        return 200, [{"kind": "text", "title": None, "authors": ["Ada Writer"], "address": None, "licenses": ["MIT"],
                      "tags": ["en"], "notice": None, "scores": None} for _ in body["asked"]]

    def findLicenses(self, body):
        return 200, [self.LICENSE for one in body["ids"] if one == "MIT"]

    def findNotices(self, body):
        return 200, []

    def listErasures(self, _, since="0"):
        return 200, {"mark": len(self.erased), "erasures": self.erased[int(since):]}


class StandInDock(StandIn):
    """A dock that takes writes with TOKEN. files: what it holds, a record as its JSON."""

    TOKEN = "the freight's token on the dock"

    def __init__(self):
        self.files: dict[str, bytes] = {}
        super().__init__(PEERS / "dock.yaml")

    def refused(self, headers) -> bool:
        return headers.get("Authorization") != f"Bearer {self.TOKEN}"

    def put(self, key: str, data: bytes) -> dict:
        """Store a file as a caller other than the freight does: what a request names it by."""
        self.files[key] = data
        return {"key": key, "sha256": hashlib.sha256(data).hexdigest()}

    def note(self, key: str) -> dict:
        return json.loads(self.files[f"deliveries/{key}/delivery.json"])

    def _file(self, key: str) -> bytes:
        if key not in self.files:
            raise Problem(404, "not_found", f"no file {key}")
        return self.files[key]

    def getHealth(self, _):
        return 204, None

    def listFiles(self, _, prefix, after="", limit="1000"):
        found = [one for one in sorted(self.files) if one.startswith(prefix) and one > after]
        page = found[:min(int(limit), 2)]  # a page may hold less than asked, and here it does
        return 200, {"files": [{"key": one, "stored_bytes": len(self.files[one])} for one in page],
                     "after": page[-1] if len(page) < len(found) else None}

    def listFolders(self, _, prefix):
        return 200, sorted({one[len(prefix):].split("/")[0] for one in list(self.files)
                            if one.startswith(prefix) and "/" in one[len(prefix):]})

    def headFile(self, _, key):
        return 200, self._file(key)

    def getFile(self, _, key):
        return 200, self._file(key)

    def putFile(self, body, key, sha256=None):
        found = hashlib.sha256(body).hexdigest()
        if sha256 not in (None, found):
            raise Problem(422, "digest_mismatch")
        self.files[key] = body
        return 200, {"key": key, "sha256": found, "bytes": len(body)}

    def deleteFile(self, _, key):
        self.files.pop(key, None)
        return 204, None

    def getRecord(self, _, key):
        return 200, json.loads(self._file(key))

    def putRecord(self, body, key):
        body.pop("check", None)
        record = {**body, "check": hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()}
        self.files[key] = json.dumps(record).encode()
        return 200, record
