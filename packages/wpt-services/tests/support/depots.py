"""A depot as the tests fill and read it: what the depot's web app does for a
person (its /api/ routes) and what the depot answers other services (its /v1/
routes, packages/depot/openapi.yaml), both over HTTP.

    Depot.new(file, name)      a new depot, served (services.py)
    Depot.open(file)           the depot of a file, served
    snapshot, listing, ...     what a service asks of the depot at an address, each named as the route it calls
"""

import json
import os
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

import httpx2

import services

PAGE = 4096  # the entries, and the texts, one request asks for
_clients = threading.local()  # one client per thread: a process started by fork makes its own


class DepotRefused(Exception):
    """The depot refused what it was asked."""


@dataclass(frozen=True)
class Declaration:
    """Who decides, and the confirmation every decision needs."""
    name: str
    email: str
    accepted: bool

    def sent(self) -> dict:
        return {"name": self.name, "email": self.email, "accepted": self.accepted}


@dataclass(frozen=True)
class NewText:
    """A text to add: a plain text (text), or an item of a kind (content, its JSON)."""
    text: str | None = None
    kind: str = "plain"
    content: str | None = None
    licenses: tuple = ()
    notice: str | None = None
    title: str | None = None
    authors: tuple | None = None
    tags: tuple = field(default_factory=tuple)
    address: str | None = None


def _client() -> httpx2.Client:
    if getattr(_clients, "process", None) != os.getpid():
        _clients.process, _clients.client = os.getpid(), httpx2.Client(timeout=300)
    return _clients.client


def _asked(method: str, url: str, body=None, **params) -> httpx2.Response:
    answer = _client().request(method, url, json=body, params={k: v for k, v in params.items() if v is not None})
    if answer.status_code >= 400:
        raise DepotRefused(f"{method} {url}: {answer.status_code}: {answer.text}")
    return answer


class Depot:
    """The depot served at address."""

    def __init__(self, address: str):
        self.address = address
        self._name = None

    @classmethod
    def new(cls, file, name: str) -> "Depot":
        return cls.open(services.new_depot(file, name))

    @classmethod
    def open(cls, file) -> "Depot":
        return cls(services.depot(file))

    def _api(self, method: str, path: str, body=None):
        found = _asked(method, f"{self.address}/api/{path}", body).json()
        while isinstance(found, dict) and found.get("state") in ("queued", "running"):  # a job: until it ends
            time.sleep(0.02)
            found = _asked("GET", f"{self.address}/api/jobs/{found['id']}").json()
        if isinstance(found, dict) and "state" in found:
            if found["state"] != "done":
                raise DepotRefused(str(found.get("problem")))
            return found["answer"]
        return found

    def name(self) -> str:
        if self._name is None:
            self._name = _asked("GET", f"{self.address}/v1/about").json()["name"]
        return self._name

    def change(self) -> int:
        return _asked("GET", f"{self.address}/v1/about").json()["change"]

    def add_license(self, id: str, name: str, text: str):
        self._api("POST", "licenses", {"id": id, "name": name, "text": text})

    def add(self, texts, me: Declaration) -> list[str]:
        """The texts added, under review: their ids."""
        found = []
        for one in texts:
            body = {"licenses": list(one.licenses), "tags": list(one.tags), "notice": one.notice, "title": one.title,
                    "authors": None if one.authors is None else list(one.authors), "address": one.address,
                    "declaration": me.sent()}
            body |= {"text": one.text} if one.content is None else {"kind": one.kind, "content": json.loads(one.content)}
            found.append(self._api("POST", "texts", body)["id"])
        return found

    def decide(self, status: str, texts, me: Declaration):
        """status: admitted or refused; texts: ids, or an SQL condition."""
        chosen = {"where": texts} if isinstance(texts, str) else {"ids": list(texts)}
        self._api("POST", "decisions", {"status": status, "selection": {"filter": chosen}, "declaration": me.sent()})

    def create_snapshot(self) -> dict:
        estimate = self._api("GET", "snapshots/new")["estimate"]
        made = self._api("POST", "snapshots", {"confirmed": True, "estimate": estimate})
        return self.snapshot(made["name"])

    def snapshots(self) -> list[dict]:
        """This depot's snapshots, the first made first."""
        return _asked("GET", f"{self.address}/v1/snapshots", limit=1000).json()[::-1]

    def snapshot(self, name: str) -> dict:
        """KeyError for a name the depot gave no snapshot."""
        found = _asked("GET", f"{self.address}/v1/snapshots", name=name).json()
        if not found:
            raise KeyError(name)
        return found[0]

    def content(self, text: str) -> str:
        """The text's content now."""
        [row] = self.sql(f"SELECT revision FROM texts WHERE id = '{text}'")
        return b"".join(content(self.address, text, row["revision"])).decode("utf-8")

    def change_content(self, text: str, to: str, me: Declaration):
        self._api("POST", f"texts/{text}/content", {"text": to, "declaration": me.sent()})

    def edit_credits(self, text: str, credits: dict, me: Declaration):
        self._api("POST", f"texts/{text}/credits", {**credits, "declaration": me.sent()})

    def edit_scores(self, texts: list[dict], me: Declaration):
        self._api("POST", "texts/scores", {"texts": texts, "declaration": me.sent()})

    def retag(self, texts, add: list[str], remove: list[str], me: Declaration):
        change = {"selection": {"filter": {"ids": list(texts)}}, "add": add, "remove": remove}
        estimate = self._api("POST", "texts/retag/estimate", change)
        self._api("POST", "texts/retag", {**change, "declaration": me.sent(), "confirmed": True, "estimate": estimate})

    def ask_erasure(self, reason: str, passages, me: Declaration) -> str:
        """passages: [(text, start, end)], start and end None for the whole text."""
        needles = [{"text": text, **({} if start is None else {"start": start, "end": end})}
                   for text, start, end in passages]
        return self._api("POST", "erasures", {"reason": reason, "needles": needles, "declaration": me.sent()})["id"]

    def decide_erasure(self, erasure: str, status: str, me: Declaration):
        self._api("POST", "erasures/decisions", {"erasures": [erasure], "status": status, "declaration": me.sent()})

    def sql(self, query: str) -> list[dict]:
        found = self._api("POST", "sql", {"query": query})
        return [row if isinstance(row, dict) else dict(zip(found["columns"], row)) for row in found["rows"]]


def snapshot(address: str, id: str) -> dict:
    return _asked("GET", f"{address}/v1/snapshots/{id}").json()


def listing_page(address: str, snapshot: str, after=None, limit: int = PAGE) -> dict:
    return _asked("POST", f"{address}/v1/snapshots/{snapshot}/listing", {"after": after, "limit": limit}).json()


def listing(address: str, snapshot: str, after=None, limit: int = PAGE) -> Iterator[dict]:
    """Every entry of the snapshot's listing after that place, in order."""
    while True:
        page = listing_page(address, snapshot, after, limit)
        yield from page["entries"]
        after = page["after"]
        if after is None:
            return


def listing_size(address: str, snapshot: str) -> dict:
    return _asked("GET", f"{address}/v1/snapshots/{snapshot}/listing-size").json()


def holds(address: str, snapshot: str, texts: list[str]) -> list[str]:
    return _asked("POST", f"{address}/v1/snapshots/{snapshot}/held", {"ids": texts}).json()


def content(address: str, text: str, revision: int, piece: int | None = None, span=None) -> Iterator[bytes]:
    start, end = span or (None, None)
    yield _asked("GET", f"{address}/v1/texts/{text}/revisions/{revision}/content", piece=piece, start=start,
                 end=end).content


def contents(address: str, asked) -> Iterator[bytes]:
    """The content of each (text, revision, piece or None), in order."""
    asked = list(asked)
    for at in range(0, len(asked), PAGE):
        body = {"asked": [{"id": text, "revision": revision, "piece": piece} for text, revision, piece in
                          asked[at:at + PAGE]]}
        data, place = _asked("POST", f"{address}/v1/contents", body).content, 0
        for _ in body["asked"]:
            line = data.index(b"\n", place)
            place = line + 1 + int(data[place:line])
            yield data[line + 1:place]


def matched(address: str, text: str, revision: int, selectors: list[dict], pieced: bool = False) -> list:
    return _asked("POST", f"{address}/v1/matches", {"asked": [
        {"id": text, "revision": revision, "selectors": selectors, "pieced": pieced}]}).json()[0]


def credits(address: str, texts) -> list[dict]:
    return _asked("POST", f"{address}/v1/credits",
                  {"asked": [{"id": text, "revision": revision} for text, revision in texts]}).json()


def licenses(address: str, named) -> list[dict]:
    return _asked("POST", f"{address}/v1/licenses", {"ids": list(named)}).json()


def notices(address: str, named) -> list[dict]:
    return _asked("POST", f"{address}/v1/notices", {"ids": list(named)}).json()


def erasures(address: str) -> dict:
    return _asked("GET", f"{address}/v1/erasures").json()


def texts(address: str, snapshot: str, named: list[str]) -> dict:
    return _asked("POST", f"{address}/v1/snapshots/{snapshot}/texts", {"ids": named}).json()


def sampled(address: str, snapshot: str, points: int) -> list[dict]:
    return _asked("GET", f"{address}/v1/snapshots/{snapshot}/sample", points=points).json()


def quoted(address: str, text: str, revision: int) -> list[str]:
    return _asked("POST", f"{address}/v1/quotes", {"asked": [{"id": text, "revision": revision}]}).json()[0]
