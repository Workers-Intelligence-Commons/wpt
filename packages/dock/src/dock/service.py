"""The dock over HTTP, as openapi.yaml describes it: what a request asks is
read and checked here, and done by dock.store and dock.runs."""

import asyncio
import json
import logging
import re
from compression import zstd

import anyio
from anyio.to_thread import run_sync
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect, Request
from starlette.responses import Response, StreamingResponse
from starlette.routing import Route

from .errors import DockError, DockSettingError, Invalid, MissingFile, RangeNotSatisfiable, Unauthorized, Unavailable
from .kinds import Absent, Changed
from .names import KEY, PLAIN_NAME, SHA256
from .runs import Runs
from .store import CONTENTS
from .tokens import caller

BLOCK = 4 << 20  # bytes of a request handed at once to the thread that stores them
RANGE = re.compile(r"bytes=(?:(\d+)-(\d*)|-(\d+))")
NAME = re.compile(PLAIN_NAME)
BYTES, JSON = "application/octet-stream", "application/json"
FAST = -5  # zstd's level for bytes the dock keeps as they are, since they do not shrink

log = logging.getLogger("dock")


class Pieces(StreamingResponse):
    """An answer whose body is an iterator of pieces of bytes, each made in a
    thread. The iterator is closed when the answer ends, whoever ends it."""

    def __init__(self, pieces, headers, status_code=200):
        super().__init__((), status_code, headers, headers["Content-Type"])
        self.pieces = pieces

    async def stream_response(self, send):
        try:
            await send({"type": "http.response.start", "status": self.status_code, "headers": self.raw_headers})
            while (piece := await run_sync(next, self.pieces, None)) is not None:
                await send({"type": "http.response.body", "body": bytes(piece), "more_body": True})
            await send({"type": "http.response.body", "body": b"", "more_body": False})
        finally:
            with anyio.CancelScope(shield=True):
                await run_sync(getattr(self.pieces, "close", lambda: None))


class Body:
    """A request's body, read once."""

    def __init__(self, request):
        self.receive, self.over = request.receive, False
        self.asked_first = "expect" in request.headers  # such a caller sends its body only once it is read

    async def blocks(self):
        held = bytearray()
        while not self.over:
            held += await self._next()
            if len(held) >= BLOCK or (self.over and held):
                yield bytes(held)
                held.clear()

    async def into(self, gathered):
        """Hand the body to gathered.write, one block written while the next
        one comes."""
        writing = None
        try:
            async for block in self.blocks():
                if writing is not None:
                    await writing
                writing = asyncio.ensure_future(run_sync(gathered.write, block))
            if writing is not None:
                await writing
        finally:
            if writing is not None and not writing.done():
                with anyio.CancelScope(shield=True):
                    await asyncio.wait([writing])

    async def drop(self):
        """Read what is left, so a caller refused while it sends gets the
        answer instead of a cut connection."""
        while not self.over and not self.asked_first:
            await self._next()

    async def _next(self) -> bytes:
        message = await self.receive()
        if message["type"] == "http.disconnect":
            self.over = True
            raise ClientDisconnect()
        self.over = not message.get("more_body", False)
        return message.get("body", b"")


class Service:
    def __init__(self, store, tokens):
        """tokens: {sha256 of a token: its caller's name} of who may write."""
        self.store, self.runs, self.tokens = store, Runs(store), tokens
        served = {
            "/v1/health": {"GET": self.health},
            "/v1/files": {"GET": self.list_files},
            "/v1/folders": {"GET": self.list_folders},
            "/v1/file": {"HEAD": self.head_file, "GET": self.get_file, "PUT": self.put_file,
                         "DELETE": self.delete_file},
            "/v1/contents/{sha256}": {"HEAD": self.head_file, "GET": self.get_file, "PUT": self.put_file},
            "/v1/record": {"GET": self.get_record, "PUT": self.put_record},
            "/v1/results/{stage}/{fingerprint}": {"GET": self.get_result, "PUT": self.put_result},
            "/v1/runs": {"GET": self.list_runs},
            "/v1/runs/{run}/files": {"GET": self.list_run_files},
            "/v1/runs/{run}/files/{name}": {"GET": self.read_run_file, "PUT": self.write_run_file},
            "/v1/runs/{run}/files/{name}/lines": {"POST": self.append_run_lines},
            "/v1/runs/{run}/end": {"POST": self.end_run},
        }
        self.app = Starlette(
            routes=[Route(path, self._endpoint(methods), methods=list(methods)) for path, methods in served.items()],
            exception_handlers={HTTPException: self._no_route})
        self.app.router.redirect_slashes = False

    def _endpoint(self, methods):
        async def answer(request: Request) -> Response:
            body, writes = Body(request), request.method not in ("GET", "HEAD")
            who = caller(self.tokens, request.headers.get("authorization")) if writes else None
            try:
                if request.method not in methods:  # HEAD, which starlette lets through wherever GET is
                    raise Invalid(f"{request.url.path} takes no {request.method}")
                if writes and who is None:
                    raise Unauthorized("writing needs a token of this dock, as Authorization: Bearer TOKEN")
                if not self.store.kind.ahead:  # a bucket that does not answer says so in the request itself
                    await run_sync(self.store.ready)
                response = await methods[request.method](request, *([body] if writes else []))
            except ClientDisconnect:
                log.warning("%s sent only a part of %s %s", who, request.method, _asked(request))
                return Response(status_code=400)  # nobody reads it
            except Exception as error:
                problem = _problem(error, request)
                if request.method == "HEAD":
                    return Response(status_code=problem.status_code)
                try:
                    await body.drop()
                except ClientDisconnect:
                    pass
                return problem
            if writes:
                log.info("%s: %s %s", who, request.method, _asked(request))
            return response
        return answer

    async def _no_route(self, request, error):
        body = Body(request)
        try:
            await body.drop()
        except ClientDisconnect:
            pass
        if error.status_code == 404:
            return _problem(MissingFile(f"the dock has nothing at {request.url.path}"), request)
        return _problem(Invalid(f"{request.url.path} takes no {request.method}"), request)

    async def health(self, request):
        await run_sync(self.store.ready)
        return Response(status_code=204)

    # Files and contents

    async def list_files(self, request):
        limit = request.query_params.get("limit", "1000")
        if not re.fullmatch(r"[0-9]{1,5}", limit) or not 1 <= int(limit) <= 10_000:
            raise Invalid(f"limit is a number from 1 to 10000, not {limit!r}")
        files, after = await run_sync(self.store.page, _query(request, "prefix"), request.query_params.get("after", ""),
                                      int(limit))
        return _json(request, {"files": files, "after": after})

    async def list_folders(self, request):
        prefix = _query(request, "prefix")
        if not prefix.endswith("/"):
            raise Invalid(f"prefix ends with a slash, unlike {prefix!r}")
        return _json(request, await run_sync(self.store.folders, prefix))

    async def head_file(self, request):
        try:
            key = _file_key(request)
        except Invalid as error:  # no file can have it for its key
            raise MissingFile(str(error)) from None
        size = await run_sync(lambda: self._found(key, lambda stored: stored.size))
        return Response(headers={"Content-Length": str(size), "Content-Type": BYTES, "Accept-Ranges": "bytes"})

    async def get_file(self, request):
        key, asked = _file_key(request), request.headers.get("range")
        if asked is not None:
            asked = _range(asked)
        return await run_sync(self._found, key, lambda stored: self._file(request, stored, asked))

    def _file(self, request, stored, asked):
        headers = {"Content-Type": BYTES, "Accept-Ranges": "bytes"}
        if asked is not None:
            start, end = _span(asked, stored.size)
            headers |= {"Content-Range": f"bytes {start}-{end - 1}/{stored.size}", "Content-Length": str(end - start)}
            return Pieces(_begun(self.store.part(stored, start, end)), headers, 206)
        headers["Vary"] = "Accept-Encoding"
        if stored.size and _takes_zstd(request):
            headers["Content-Encoding"] = "zstd"
            if stored.packed:
                headers["Content-Length"] = str(stored.framed)
                return Pieces(_begun(stored.raw_pieces(0, stored.framed)), headers)
            return Pieces(_begun(_compressed(stored.pieces(), FAST)), headers)
        headers["Content-Length"] = str(stored.size)
        return Pieces(_begun(stored.pieces()), headers)

    def _found(self, key, use):
        """use(the file under key), again when the file was replaced or
        removed before use had its first bytes."""
        for _ in range(5):
            try:
                return use(self.store.find(key))
            except (Absent, Changed):
                continue
        raise Unavailable(f"{key} is replaced again and again")

    async def put_file(self, request, body):
        key = _file_key(request)
        sha256 = request.path_params.get("sha256") or request.query_params.get("sha256")
        if sha256 is not None and not SHA256.fullmatch(sha256):
            raise Invalid("sha256 is 64 lowercase hexadecimal digits")
        with self.store.gather() as gathered:
            await body.into(gathered)
            kept = await run_sync(self.store.keep, key, gathered, sha256)
        self.runs.forget(key)
        return _json(request, kept)

    async def delete_file(self, request, body):
        key = _file_key(request)
        await run_sync(self.store.delete, key)
        self.runs.forget(key)
        return Response(status_code=204)

    # Records and results

    async def get_record(self, request):
        return _json(request, await run_sync(self.store.get_record, _file_key(request)))

    async def put_record(self, request, body):
        key = _file_key(request)
        data = b"".join([block async for block in body.blocks()])
        record = await run_sync(self.store.put_record, key, await run_sync(_record, data))
        self.runs.forget(key)
        return _json(request, record)

    async def get_result(self, request):
        held, size, made_by = await run_sync(self.store.result, _result_key(request))
        headers = {"Content-Type": BYTES, "Vary": "Accept-Encoding"}
        pieces = _read(held)
        if size and _takes_zstd(request):
            headers["Content-Encoding"] = "zstd"
            pieces = _compressed(pieces)
        else:
            headers["Content-Length"] = str(size)
        response = Pieces(pieces, headers)
        if made_by:
            response.raw_headers.append((b"made-by", made_by.encode()))
        return response

    async def put_result(self, request, body):
        key, made_by = _result_key(request), request.query_params.get("made_by")
        if made_by is not None and not (re.fullmatch(r"\S+", made_by) and made_by.isprintable()):
            raise Invalid("made_by is one word")
        with self.store.gather(packed=False) as gathered:
            await body.into(gathered)
            return _json(request, await run_sync(self.store.keep_result, key, gathered, made_by))

    # Runs

    async def list_runs(self, request):
        return _json(request, await run_sync(self.runs.names))

    async def list_run_files(self, request):
        return _json(request, await run_sync(self.runs.files, _name(request, "run")))

    async def read_run_file(self, request):
        run, name, cursor = _name(request, "run"), _name(request, "name"), request.query_params.get("cursor")
        return await run_sync(self._run_file, request, run, name, cursor)

    def _run_file(self, request, run, name, cursor):
        pieces, size, following = self.runs.read(run, name, cursor)
        headers = {"Content-Type": BYTES, "Next-Cursor": following, "Vary": "Accept-Encoding"}
        if size and _takes_zstd(request):
            headers["Content-Encoding"] = "zstd"
            pieces = _compressed(pieces)
        else:
            headers["Content-Length"] = str(size)
        return Pieces(_begun(pieces), headers)

    async def write_run_file(self, request, body):
        run, name = _name(request, "run"), _name(request, "name")
        with self.store.gather(plain=False) as gathered:
            await body.into(gathered)
            await run_sync(self.runs.write, run, name, gathered)
        return Response(status_code=204)

    async def append_run_lines(self, request, body):
        run, name = _name(request, "run"), _name(request, "name")
        writer, sequence = _query(request, "writer"), _query(request, "sequence")
        if not NAME.fullmatch(writer):
            raise Invalid(f"not a name: writer={writer!r}")
        if not re.fullmatch(r"[0-9]{1,18}", sequence) or int(sequence) < 1:
            raise Invalid(f"sequence is a number from 1, not {sequence!r}")
        with self.store.gather(packed=False) as gathered:
            await body.into(gathered)
            await run_sync(self.runs.append, run, name, writer, int(sequence), gathered)
        return Response(status_code=204)

    async def end_run(self, request, body):
        await run_sync(self.runs.end, _name(request, "run"))
        return Response(status_code=204)


# What a request says

def _query(request, name) -> str:
    value = request.query_params.get(name)
    if value is None:
        raise Invalid(f"the query needs {name}")
    return value


def _name(request, name) -> str:
    value = request.path_params[name]
    if not NAME.fullmatch(value):
        raise Invalid(f"not a name: {name}={value!r}")
    return value


def _file_key(request) -> str:
    if (sha256 := request.path_params.get("sha256")) is not None:
        if not SHA256.fullmatch(sha256):
            raise Invalid("a content is named by 64 lowercase hexadecimal digits")
        return CONTENTS + sha256
    key = _query(request, "key")
    if not KEY.fullmatch(key):
        raise Invalid(f"not a key: {key!r}")
    return key


def _result_key(request) -> str:
    stage, fingerprint = _name(request, "stage"), _name(request, "fingerprint")
    key = f"cache/{stage}/{fingerprint}"
    if key.startswith(CONTENTS):
        raise Invalid("the stage `files` is where the contents are")
    return key


def _range(asked) -> tuple[int | None, int | None]:
    """(first byte, last byte) of a Range header, (None, how many) for the
    last ones."""
    found = RANGE.fullmatch(asked)
    if found is None or max(len(digits or "") for digits in found.groups()) > 18:
        raise Invalid(f"not one range of bytes: {asked!r}")
    first, last, count = found.groups()
    if first is None:
        return None, int(count)
    if last and int(last) < int(first):
        raise Invalid(f"the range ends before it starts: {asked!r}")
    return int(first), int(last) if last else None


def _span(asked, size) -> tuple[int, int]:
    first, last = asked
    if first is None:
        first, last = max(0, size - last) if last else size, None
    if first >= size:
        raise RangeNotSatisfiable(size)
    return first, size if last is None else min(size, last + 1)


def _record(data) -> dict:
    def refused(constant):
        raise ValueError(f"{constant} is not JSON")

    try:
        record = json.loads(data, parse_constant=refused)
        json.dumps(record, allow_nan=False)  # a number too large to hold reads as infinite
    except (ValueError, RecursionError) as error:
        raise Invalid(f"the body is not JSON: {error}") from None
    if not isinstance(record, dict):
        raise Invalid("a record is a JSON object")
    return record


def _takes_zstd(request) -> bool:
    taken = {}
    for one in request.headers.get("accept-encoding", "").split(","):
        name, *parameters = (part.strip().lower() for part in one.split(";"))
        weight = next((part[2:] for part in parameters if part.startswith("q=")), "1")
        try:
            taken[name] = float(weight) > 0
        except ValueError:
            taken[name] = False
    return taken.get("zstd", taken.get("*", False))


def _asked(request) -> str:
    return request.url.path + (f"?{request.url.query}" if request.url.query else "")


# What is answered

def _json(request, value) -> Response:
    data, headers = json.dumps(value).encode(), {"Vary": "Accept-Encoding"}
    if _takes_zstd(request):
        data, headers["Content-Encoding"] = zstd.compress(data), "zstd"
    return Response(data, media_type=JSON, headers=headers)


def _problem(error, request) -> Response:
    """The answer for what went wrong. What the store or this program says of
    itself goes to the log, never to the caller."""
    from botocore.exceptions import BotoCoreError, ClientError

    if isinstance(error, DockSettingError) or not isinstance(error, DockError):
        if isinstance(error, (OSError, BotoCoreError, ClientError, DockSettingError)):
            log.error("%s %s: %s: %s", request.method, _asked(request), type(error).__name__, error)
            error = Unavailable("the dock's files cannot be reached or written now")
        else:
            log.error("%s %s", request.method, _asked(request), exc_info=error)
            error = DockError("the dock failed: its log says why")
    headers = {}
    if isinstance(error, Unauthorized):
        headers["WWW-Authenticate"] = "Bearer"
    if isinstance(error, RangeNotSatisfiable):
        headers["Content-Range"] = f"bytes */{error.size}"
    return Response(json.dumps({"status": error.status, "code": error.code, "detail": str(error)}), error.status,
                    headers, "application/problem+json")


def _begun(pieces):
    """The same pieces, the first made now: what stops it is still answered
    as a problem."""
    pieces = iter(pieces)
    first = next(pieces, None)

    def all_of_them():
        try:
            if first is not None:
                yield first
                yield from pieces
        finally:
            getattr(pieces, "close", lambda: None)()
    return all_of_them()


def _compressed(pieces, level=3):
    compressor = zstd.ZstdCompressor(level)
    for piece in pieces:
        if data := compressor.compress(piece):
            yield data
    yield compressor.flush()


def _read(file):
    with file:
        while data := file.read(BLOCK):
            yield data
