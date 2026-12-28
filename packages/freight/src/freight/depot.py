"""What the freight asks of the depot, over HTTP (peers/depot.yaml). Every
call only reads.

    Depot(address, patience, ...)
        health()                               nothing when the depot answers, Unavailable otherwise
        name()                                 the depot's name
        snapshot(name, owner)                  the row of a snapshot, the last made without a name; None without it
        listing(snapshot, after, limit)        (at most limit entries of its listing after a place, whether it ended)
        listing_size, sampled, texts, holds    what the depot gives for the snapshot
        content(text, revision, piece, span)   a content, as Spooled bytes
        contents(asked)                        (the length of each content, their bytes joined, Spooled)
        matched, quoted, credits, licenses, notices
        erasures(since)                        {mark, erasures: [{id, change, texts}]}
        close()
"""

from collections.abc import Callable, Sequence
from itertools import batched

import httpx2

from .peers.depot_client import Client
from .peers.depot_client import models
from .peers.depot_client.api.depot import get_about, get_health
from .peers.depot_client.api.erasures import list_erasures
from .peers.depot_client.api.snapshots import (find_held_texts, find_snapshot_texts, get_listing_size, list_snapshots,
                                               read_listing, read_sample)
from .peers.depot_client.api.texts import (find_credits, find_licenses, find_matches, find_notices, find_quoted_texts,
                                           get_content, read_contents)
from .peers.depot_client.types import UNSET
from .remote import PATIENT, PIECE, Cut, Remote, Spooled, whole

NAMED = 65536  # the most texts, licenses or notices one request names


def place(entry: dict) -> list:
    """An entry's place in the listing, [key, owner, number, piece (-1 for a whole text)]."""
    return [entry["key"], entry["owner"], entry["number"], -1 if entry["piece"] is None else entry["piece"]]


class Depot:
    """The depot at that address. folder: where an answer too long for memory is kept while it is used."""

    def __init__(self, address: str, patience: float = 0, timeout: httpx2.Timeout = PATIENT, folder=None):
        self.address, self.folder = address, folder
        self.remote = Remote("depot", Client(base_url=address, timeout=timeout), patience)

    def close(self):
        self.remote.close()

    def health(self):
        self.remote.call(get_health._get_kwargs, lambda _: None)

    def name(self) -> str:
        return self.remote.json(get_about._get_kwargs)["name"]

    def snapshot(self, name: str | None = None, owner: str | None = None) -> dict | None:
        found = self.remote.json(lambda: list_snapshots._get_kwargs(name=name or UNSET, owner=owner or UNSET, limit=1))
        return found[0] if found else None

    def listing(self, snapshot: str, after: list | None, limit: int) -> tuple[list[dict], bool]:
        """The next limit entries, whatever the depot's own pages hold, and whether the listing ended before
        them all."""
        found = []
        while len(found) < limit:
            body = models.ReadListingBody.from_dict({"after": after, "limit": limit - len(found)})
            page = self.remote.json(lambda: read_listing._get_kwargs(snapshot, body=body))
            found += page["entries"]
            after = page["after"]
            if after is None:
                break
        return found, len(found) < limit

    def listing_size(self, snapshot: str) -> dict:
        return self.remote.json(lambda: get_listing_size._get_kwargs(snapshot))

    def sampled(self, snapshot: str, points: int) -> list[dict]:
        return self.remote.json(lambda: read_sample._get_kwargs(snapshot, points=points))

    def _by_ids(self, texts: Sequence[str], request: Callable, body):
        """The answers to a request that names the texts, NAMED at a time."""
        for some in batched(texts, NAMED):
            asked = body(ids=list(some))
            yield self.remote.json(lambda: request(body=asked))

    def texts(self, snapshot: str, texts: Sequence[str]) -> dict[str, dict]:
        found = {}
        for one in self._by_ids(texts, lambda body: find_snapshot_texts._get_kwargs(snapshot, body=body),
                                models.FindSnapshotTextsBody):
            found |= one
        return {text: found[text] for text in texts if text in found}

    def holds(self, snapshot: str, texts: Sequence[str]) -> list[str]:
        return [one for page in self._by_ids(texts, lambda body: find_held_texts._get_kwargs(snapshot, body=body),
                                             models.FindHeldTextsBody) for one in page]

    def content(self, text: str, revision: int, piece: int | None = None, span: Sequence[int] | None = None) -> Spooled:
        """The text's content, one of its pieces, or its characters from span[0] to span[1], excluded."""
        start, end = (UNSET, UNSET) if span is None or piece is not None else span
        return self.remote.call(
            lambda: get_content._get_kwargs(text, revision, piece=UNSET if piece is None else piece, start=start,
                                            end=end), self._whole)

    def _whole(self, answer: httpx2.Response) -> Spooled:
        whole(answer)
        found = Spooled(self.folder)
        for piece in answer.iter_bytes(PIECE):
            found.write(piece)
        return found

    def contents(self, asked: Sequence[Sequence]) -> tuple[list[int], Spooled]:
        """The contents of [id, revision, piece (None for a whole text)] each, in order."""
        if not asked:
            return [], Spooled(self.folder)
        body = models.ReadContentsBody.from_dict(
            {"asked": [{"id": text, "revision": revision, "piece": piece} for text, revision, piece in asked]})
        return self.remote.call(lambda: read_contents._get_kwargs(body=body),
                                lambda answer: self._framed(answer, len(asked)))

    def _framed(self, answer: httpx2.Response, count: int) -> tuple[list[int], Spooled]:
        """The contents of an answer that gives each as a line of its length, then its bytes. Cut unless it holds
        exactly count of them."""
        sizes, found, head, left = [], Spooled(self.folder), b"", 0
        for piece in answer.iter_bytes(PIECE):
            at = 0
            while at < len(piece):
                if left:
                    taken = piece[at:at + left]
                    found.write(taken)
                    at, left = at + len(taken), left - len(taken)
                    continue
                end = piece.find(b"\n", at)
                head += piece[at:] if end < 0 else piece[at:end]
                if end < 0:
                    break
                if not head.isdigit():
                    raise Cut(f"a content's length is no number: {head[:40]!r}")
                left, head, at = int(head), b"", end + 1
                sizes.append(left)
        if len(sizes) != count or left or head:
            raise Cut(f"its answer ended after {len(sizes)} of {count} contents")
        return sizes, found

    def matched(self, text: str, revision: int, selectors: list[dict], pieced: bool = False) -> list:
        chosen = [{name: value for name, value in one.items() if value is not None} for one in selectors]
        body = models.FindMatchesBody.from_dict(
            {"asked": [{"id": text, "revision": revision, "selectors": chosen, "pieced": pieced}]})
        return self.remote.json(lambda: find_matches._get_kwargs(body=body))[0]

    def quoted(self, text: str, revision: int) -> list[str]:
        body = models.FindQuotedTextsBody.from_dict({"asked": [{"id": text, "revision": revision}]})
        return self.remote.json(lambda: find_quoted_texts._get_kwargs(body=body))[0]

    def credits(self, texts: Sequence[tuple[str, int]]) -> list[dict]:
        found = []
        for some in batched(texts, NAMED):
            body = models.FindCreditsBody.from_dict(
                {"asked": [{"id": text, "revision": revision} for text, revision in some]})
            found += self.remote.json(lambda: find_credits._get_kwargs(body=body))
        return found

    def licenses(self, named: Sequence[str]) -> list[dict]:
        return [one for page in self._by_ids(named, find_licenses._get_kwargs, models.FindLicensesBody) for one in page]

    def notices(self, named: Sequence[str]) -> list[dict]:
        return [one for page in self._by_ids(named, find_notices._get_kwargs, models.FindNoticesBody) for one in page]

    def erasures(self, since: int) -> dict:
        return self.remote.json(lambda: list_erasures._get_kwargs(since=since))
