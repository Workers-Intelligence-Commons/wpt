"""Each route other services ask the depot: what it takes, checked as the
depot's OpenAPI description (openapi.yaml) says, and what it answers, read
through depot.api. Every route only reads.

    answer(depot, asked)   the Answer to a request, or a Problem

The checks are written here rather than read from the description, since a
request may name 65,536 texts and a general validator takes seconds over
them. The tests hold them to the description.
"""

import json
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import NamedTuple
from urllib.parse import parse_qsl, unquote

from depot import api
from depot.errors import HalfUpgraded, NotADepot, NotFound, OtherFormat, Refused

STATUSES = {"invalid": 400, "not_found": 404, "refused": 422, "internal": 500, "unavailable": 503}
JSON, BYTES = "application/json", "application/octet-stream"
IDS = 65_536  # texts, licenses or notices one request names at most
CONTENTS = 4_096  # contents, or texts to match passages in, one request names at most
LARGEST = (1 << 63) - 1  # the largest number the depot stores: one past it names nothing, as this one does
KEY = re.compile(r"-?[0-9]{1,19}")


class Problem(Exception):
    """A request not met: its code (STATUSES) and what a person reads."""

    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code, self.detail = code, detail


class Asked(NamedTuple):
    """A request: its path as sent, percent-encoded, its query string, its body, and what the connection allows."""
    method: str
    path: str
    query: str
    body: bytes
    encodings: str  # its Accept-Encoding
    chunked: bool  # whether its caller reads a chunked answer (HTTP/1.1)
    close: bool  # whether the connection ends with this answer


@dataclass(frozen=True)
class Answer:
    """What a route answers: its status, its media type (None: no body) and its bytes as they are read."""
    status: int
    kind: str | None = None
    chunks: Iterator[bytes] = iter(())


def answer(depot: str, asked: Asked) -> Answer:
    """The answer of the depot at the address depot. Problem when it is not
    met; what a stream meets once it began is raised as it is read."""
    for method, pattern, handler in ROUTES:
        found = pattern.fullmatch(asked.path)
        if found is not None and method == asked.method:
            values = {name: unquote(value) for name, value in found.groupdict().items()}
            return handler(depot, values, _Input(asked))
    raise Problem("not_found", f"no route {asked.method} {asked.path}")


def problem_of(error: Exception) -> Problem | None:
    """The Problem a failure of the depot is told as, None for one no route names."""
    if isinstance(error, Problem):
        return error
    if isinstance(error, (NotADepot, OtherFormat, HalfUpgraded)):
        return Problem("unavailable", f"the depot cannot be read now ({type(error).__name__})")
    if isinstance(error, NotFound):
        return Problem("not_found", str(error))
    return Problem("refused", str(error)) if isinstance(error, Refused) else None


# What a request holds


class _Input:
    """The query string and the JSON body of a request, each value checked as it is taken (Problem invalid)."""

    def __init__(self, asked: Asked):
        self._query = dict(parse_qsl(asked.query, keep_blank_values=True))
        self._body = asked.body

    def text(self, name: str) -> str | None:
        return self._query.get(name)

    def number(self, name: str, low: int, high: int | None = None, default: int | None = None) -> int | None:
        value = self._query.get(name)
        return default if value is None else _parsed(name, value, low, high)

    def body(self, *names: str) -> dict:
        """The body, an object that holds no other name than names."""
        try:
            found = json.loads(self._body)
            if b"\\ud" in self._body.lower():  # half of a character, which no text of the depot holds
                json.dumps(found, ensure_ascii=False).encode("utf-8")
        except (ValueError, RecursionError) as error:
            raise Problem("invalid", f"the body is not JSON in UTF-8: {error}") from None
        return _object("the body", found, names)


def _parsed(name: str, value: str, low: int, high: int | None = None) -> int:
    try:
        found = int(value) if re.fullmatch(r"-?[0-9]+", value) else None
    except ValueError:  # more digits than Python reads
        found = None
    return _number(name, found, low, high)


def _number(name: str, value, low: int, high: int | None = None) -> int:
    if isinstance(value, float) and value.is_integer():  # JSON tells no 1.0 from 1
        value = int(value)
    if not isinstance(value, int) or isinstance(value, bool) or value < low or (high is not None and value > high):
        raise Problem("invalid", f"{name} is a whole number from {low}" + (f" to {high}" if high is not None else ""))
    return min(value, LARGEST)


def _object(what: str, value, names: tuple[str, ...] | None = None) -> dict:
    if not isinstance(value, dict):
        raise Problem("invalid", f"{what} is an object")
    strange = [name for name in value if names is not None and name not in names]
    if strange:
        raise Problem("invalid", f"{what} holds {strange[0]!r}, which this route does not take")
    return value


def _list(what: str, value, most: int | None = None, least: int = 0) -> list:
    if not isinstance(value, list) or len(value) < least or (most is not None and len(value) > most):
        raise Problem("invalid", f"{what} is a list" + (f" of {least} to {most} items" if most is not None else ""))
    return value


def _string(what: str, value) -> str:
    if not isinstance(value, str):
        raise Problem("invalid", f"{what} is a string")
    return value


def _ids(given: _Input) -> list[str]:
    return [_string("each of ids", one) for one in _list("ids", given.body("ids").get("ids"), IDS)]


def _revisions(given: _Input, most: int, least: int = 0, *more: str) -> list[dict]:
    """The items of asked, each naming a text's id and revision and holding no other name than more."""
    found = _list("asked", given.body("asked").get("asked"), most, least)
    for one in found:
        _object("each of asked", one, ("id", "revision", *more))
        _string("each id", one.get("id"))
        one["revision"] = _number("each revision", one.get("revision"), 1)
    return found


def _place(value) -> list | None:
    """The place a listing goes on after: its key as the listing gives it, its owner, its number and its piece."""
    if value is None:
        return None
    try:
        key, owner, number, piece = value if isinstance(value, list) else ()
    except ValueError:
        raise Problem("invalid", "after is a place: [key, owner, number, piece]") from None
    if not isinstance(key, str) or not KEY.fullmatch(key):
        raise Problem("invalid", "the key of after is a whole number written in decimal, as a string")
    return [key, _string("the owner of after", owner), _number("the number of after", number, 0),
            _number("the piece of after", piece, -1)]


def _selectors(one: dict) -> list[dict]:
    found = _list("selectors", one.get("selectors"))
    for selector in found:
        _object("each selector", selector)
        _string("exact", selector.get("exact"))
        for name in ("prefix", "suffix"):
            _string(name, selector.get(name, ""))
    return found


# The routes


def _json(value) -> Answer:
    return Answer(200, JSON, iter([json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")]))


def health(depot, values, given) -> Answer:
    api.about(depot)
    return Answer(204)


def about(depot, values, given) -> Answer:
    return _json(api.about(depot))


def snapshots(depot, values, given) -> Answer:
    return _json(api.snapshots_made(depot, given.text("owner"), given.text("name"), given.number("limit", 1, 1000, 100)))


def snapshot(depot, values, given) -> Answer:
    return _json(api.snapshot(depot, values["snapshot"]))


def listing(depot, values, given) -> Answer:
    body = given.body("after", "limit")
    return _json(api.listing_page(depot, values["snapshot"], _place(body.get("after")),
                                  _number("limit", body.get("limit", 4096), 1, 65_536)))


def listing_size(depot, values, given) -> Answer:
    return _json(api.listing_size(depot, values["snapshot"]))


def sample(depot, values, given) -> Answer:
    points = given.number("points", 1, 65_536)
    if points is None:
        raise Problem("invalid", "points is required")
    return _json(list(api.sampled(depot, values["snapshot"], points)))


def snapshot_texts(depot, values, given) -> Answer:
    return _json(api.texts(depot, values["snapshot"], _ids(given)))


def held(depot, values, given) -> Answer:
    return _json(api.holds(depot, values["snapshot"], _ids(given)))


def content(depot, values, given) -> Answer:
    revision = _parsed("revision", values["revision"], 1)
    piece, start, end = (given.number(name, 0) for name in ("piece", "start", "end"))
    if (start is None) != (end is None):
        raise Problem("invalid", "start and end go together")
    if piece is not None and start is not None:
        raise Problem("invalid", "piece and the span start, end cannot be given together")
    return Answer(200, BYTES, api.content(depot, values["text"], revision, piece, None if start is None else (start, end)))


def contents(depot, values, given) -> Answer:
    asked = [(one["id"], one["revision"], None if one.get("piece") is None else _number("each piece", one["piece"], 0))
             for one in _revisions(given, CONTENTS, 1, "piece")]

    def sent() -> Iterator[bytes]:
        for size, chunks in api.sized_contents(depot, asked):
            yield b"%d\n" % size
            yield from chunks
    return Answer(200, BYTES, sent())


def matches(depot, values, given) -> Answer:
    asked = _revisions(given, CONTENTS, 1, "selectors", "pieced")
    for one in asked:
        _selectors(one)
        if not isinstance(one.get("pieced", False), bool):
            raise Problem("invalid", "pieced is true or false")
    return _json([api.matched(depot, one["id"], one["revision"], one["selectors"], one.get("pieced", False))
                  for one in asked])


def quotes(depot, values, given) -> Answer:
    return _json([api.quoted(depot, one["id"], one["revision"]) for one in _revisions(given, IDS)])


def credits(depot, values, given) -> Answer:
    return _json(api.credits(depot, [(one["id"], one["revision"]) for one in _revisions(given, IDS)]))


def licenses(depot, values, given) -> Answer:
    return _json(api.licenses(depot, _ids(given)))


def notices(depot, values, given) -> Answer:
    return _json(api.notices(depot, _ids(given)))


def erasures(depot, values, given) -> Answer:
    return _json(api.erasures(depot, given.number("since", 0, default=0)))


def _route(method: str, pattern: str, handler: Callable) -> tuple[str, re.Pattern, Callable]:
    return method, re.compile(re.sub(r"\{(\w+)\}", r"(?P<\1>[^/]+)", pattern)), handler


ROUTES = [
    _route("GET", "/v1/health", health),
    _route("GET", "/v1/about", about),
    _route("GET", "/v1/snapshots", snapshots),
    _route("GET", "/v1/snapshots/{snapshot}", snapshot),
    _route("POST", "/v1/snapshots/{snapshot}/listing", listing),
    _route("GET", "/v1/snapshots/{snapshot}/listing-size", listing_size),
    _route("GET", "/v1/snapshots/{snapshot}/sample", sample),
    _route("POST", "/v1/snapshots/{snapshot}/texts", snapshot_texts),
    _route("POST", "/v1/snapshots/{snapshot}/held", held),
    _route("GET", "/v1/texts/{text}/revisions/{revision}/content", content),
    _route("POST", "/v1/contents", contents),
    _route("POST", "/v1/matches", matches),
    _route("POST", "/v1/quotes", quotes),
    _route("POST", "/v1/credits", credits),
    _route("POST", "/v1/licenses", licenses),
    _route("POST", "/v1/notices", notices),
    _route("GET", "/v1/erasures", erasures),
]
