"""The freight's HTTP server: the routes of openapi.yaml, each a call of
freight.service. A route that asks for work, or tells of it, needs a token
(freight_app.tokens). A refusal is a problem with its code (PROBLEMS); one
the routes do not name is `internal`, its trace printed.

    serve(service, tokens, host, port)   the server, listening; serve_forever() answers
"""

import json
import re
import socketserver
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

from freight.jobs import Busy, Ended, NoJob
from freight.lines import ERROR, say
from freight.remote import Unavailable
from freight.requests import Refused
from freight.sandbox import SandboxUnavailable
from freight.service import Invalid, NotFound, Service

from .tokens import Tokens

MOST_BODY = 64 << 20  # bytes of a request: 8 MiB of code, escaped as JSON, and its settings
KEY = re.compile(r"[0-9a-f]{64}")
STATUS = {"invalid": 400, "unauthorized": 401, "not_found": 404, "busy": 409, "ended": 409, "refused": 422,
          "internal": 500, "unavailable": 503}
PROBLEMS = {Invalid: "invalid", NotFound: "not_found", NoJob: "not_found", Busy: "busy", Ended: "ended",
            Refused: "refused", Unavailable: "unavailable", SandboxUnavailable: "unavailable"}


class Unauthorized(Exception):
    """The request came without a token the freight knows."""


@dataclass(frozen=True)
class Asked:
    """A request: what its path names, its query and its body."""
    named: str | None
    query: dict[str, list[str]]
    body: object = None

    def text(self, name: str) -> str | None:
        return self.query[name][-1] if name in self.query else None

    def number(self, name: str, least: int, most: int, by_default: int) -> int:
        given = self.text(name)
        if given is None:
            return by_default
        if not re.fullmatch(r"[0-9]{1,9}", given) or not least <= int(given) <= most:
            raise Invalid(f"{name} is a whole number from {least} to {most}: {given[:40]!r}")
        return int(given)

    def key(self) -> str:
        if not KEY.fullmatch(self.named):
            raise Invalid(f"a delivery's key is 64 lowercase hexadecimal digits: {self.named[:80]!r}")
        return self.named


@dataclass(frozen=True)
class Route:
    method: str
    path: re.Pattern
    answer: Callable[[Service, Asked], object]
    token: bool = True  # whether it needs one
    body: bool = False  # whether it takes one
    status: int = 200


def _route(method: str, path: str, answer, **rest) -> Route:
    return Route(method, re.compile(re.sub(r"\{\w+\}", "([^/]+)", path)), answer, **rest)


ROUTES = (
    _route("GET", "/v1/health", lambda freight, asked: freight.health(), token=False),
    _route("POST", "/v1/resolve", lambda freight, asked: freight.resolve(asked.body), body=True),
    _route("GET", "/v1/jobs", lambda freight, asked: freight.jobs(asked.number("limit", 0, 1000, 100))),
    _route("POST", "/v1/jobs", lambda freight, asked: freight.create(asked.body), body=True, status=201),
    _route("GET", "/v1/jobs/{job}", lambda freight, asked: freight.job(asked.named, asked.number("wait", 0, 60, 0))),
    _route("POST", "/v1/jobs/{job}/cancel", lambda freight, asked: freight.cancel(asked.named)),
    _route("GET", "/v1/deliveries",
           lambda freight, asked: freight.deliveries(asked.text("after"), asked.number("limit", 1, 1000, 100)),
           token=False),
    _route("GET", "/v1/deliveries/{key}", lambda freight, asked: freight.delivery(asked.key()), token=False),
    _route("GET", "/v1/deliveries/{key}/reads",
           lambda freight, asked: freight.reads(asked.key(), asked.text("after"),
                                                asked.number("limit", 1, 65536, 4096)), token=False),
    _route("POST", "/v1/erasure-checks", lambda freight, asked: freight.check()),
)


def _no_constant(name: str):
    raise ValueError(f"{name} is no JSON")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "wic-freight", ""
    timeout = 90  # seconds a connection may stay silent
    wbufsize = -1  # an answer leaves in one piece, its head with its body
    disable_nagle_algorithm = True

    def log_message(self, *_):
        pass

    def _answer(self):
        self._unread = self._length()  # bytes of the request's body still on the connection
        try:
            status, value, kind = *self._called(), "application/json"
        except ConnectionError:
            raise
        except Exception as error:  # noqa: BLE001 every failure is a problem the caller reads
            status, value, kind = *self._problem(error), "application/problem+json"
        if self._unread:  # what is left would be read as the next request
            self.close_connection = True
        self._send(status, value, kind)

    do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = _answer

    def _length(self) -> int:
        given = self.headers.get("Content-Length", "")
        return int(given) if given.isascii() and given.isdigit() else 0

    def _called(self) -> tuple[int, object]:
        url = urlsplit(self.path)
        for route in ROUTES:
            found = route.path.fullmatch(url.path)
            if found is None or route.method != self.command:
                continue
            if route.token and self.server.tokens.caller(self.headers.get("Authorization")) is None:
                raise Unauthorized("this route needs a token the freight knows, as Authorization: Bearer TOKEN")
            asked = Asked(unquote(found[1]) if found.groups() else None, parse_qs(url.query, keep_blank_values=True),
                          self._body() if route.body else None)
            return route.status, route.answer(self.server.service, asked)
        raise NotFound(f"no route {self.command} {url.path[:200]}")

    def _body(self):
        if self.headers.get("Transfer-Encoding"):
            self.close_connection = True
            raise Invalid("the freight reads a body whose Content-Length is given")
        if self._unread > MOST_BODY:
            raise Invalid(f"a request holds at most {MOST_BODY:,} bytes")
        try:
            data = self.rfile.read(self._unread)
        except TimeoutError:
            data = b""
        if len(data) < self._unread:
            raise ConnectionError("the caller left before its request was whole")
        self._unread = 0
        try:
            return json.loads(data, parse_constant=_no_constant)
        except (ValueError, RecursionError) as error:
            raise Invalid(f"the body is no JSON: {error}") from None

    def _problem(self, error: Exception) -> tuple[int, dict]:
        code = "unauthorized" if isinstance(error, Unauthorized) else \
            next((code for kind, code in PROBLEMS.items() if isinstance(error, kind)), "internal")
        if code == "internal":
            say("".join(traceback.format_exception(error)), ERROR)
        said = {"status": STATUS[code], "code": code,
                "detail": str(error) if code != "internal" else f"{type(error).__name__}: {error}"}
        return STATUS[code], {**said, "job": error.job} if isinstance(error, Busy) else said

    def _send(self, status: int, value, kind: str):
        data = json.dumps(value, ensure_ascii=False).encode("utf-8", "replace")
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if status == 401:
            self.send_header("WWW-Authenticate", "Bearer")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def send_error(self, code, message=None, explain=None):
        """What http.server refuses by itself, a request it cannot read, said as every other problem."""
        self.close_connection = True
        self._send(400, {"status": 400, "code": "invalid", "detail": message or "the request cannot be read"},
                   "application/problem+json")


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, service: Service, tokens: Tokens, host: str, port: int):
        self.service, self.tokens = service, tokens
        super().__init__((host, port), Handler)

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)  # http.server's asks a name server for the host's name, which may hang
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request, client_address):
        """A caller that left is no failure of the freight's."""


def serve(service: Service, tokens: Tokens, host: str, port: int) -> Server:
    return Server(service, tokens, host, port)
