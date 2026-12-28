"""What the freight asks of the dock, over HTTP (peers/dock.yaml).

    Dock(address, token, patience, ...)
        health()                        nothing when the dock answers, Unavailable otherwise
        record(key), put_record(key, record)   a JSON record, None without one; one stored: the record as stored
        keys(prefix), folders(prefix)   the keys of the files under a prefix; the names of the folders right under it
        holds(key)                      whether the dock holds a file
        fetch(key, sha256)              a file's bytes, checked
        fetch_into(key, sha256, path)   a file written at path, checked
        put(key, content, sha256)       bytes, or the local file at a path, stored: {key, sha256, bytes}
        delete(key)                     a file removed, nothing when there is none
        close()
"""

import hashlib
import os
from collections.abc import Iterator
from pathlib import Path

import httpx2

from .peers.dock_client import AuthenticatedClient
from .peers.dock_client import models
from .peers.dock_client.api.dock import get_health
from .peers.dock_client.api.files import delete_file, get_file, head_file, list_files, list_folders, put_file
from .peers.dock_client.api.records import get_record, put_record
from .peers.dock_client.types import UNSET, File
from .remote import PATIENT, PIECE, Problem, Remote, read_json, whole

PAGE = 10000  # the files one page of a listing names


class WrongFile(Exception):
    """A file of the dock is not the one its sha256 names: nothing of it was kept."""


class Dock:
    """The dock at that address, which knows the freight by token."""

    def __init__(self, address: str, token: str, patience: float = 0, timeout: httpx2.Timeout = PATIENT):
        self.address = address
        self.remote = Remote("dock", AuthenticatedClient(base_url=address, token=token, timeout=timeout), patience)

    def close(self):
        self.remote.close()

    def health(self):
        self.remote.call(get_health._get_kwargs, lambda _: None)

    def record(self, key: str) -> dict | None:
        try:
            return self.remote.json(lambda: get_record._get_kwargs(key=key))
        except Problem as error:
            if error.code == "not_found":
                return None
            raise

    def put_record(self, key: str, record: dict) -> dict:
        body = models.PutRecordBody.from_dict(record)
        return self.remote.json(lambda: put_record._get_kwargs(key=key, body=body))

    def keys(self, prefix: str) -> list[str]:
        found, after = [], UNSET
        while after is not None:
            page = self.remote.json(lambda: list_files._get_kwargs(prefix=prefix, after=after, limit=PAGE))
            found += [one["key"] for one in page["files"]]
            after = page["after"]
        return found

    def folders(self, prefix: str) -> list[str]:
        return self.remote.json(lambda: list_folders._get_kwargs(prefix=prefix))

    def holds(self, key: str) -> bool:
        try:
            self.remote.call(lambda: head_file._get_kwargs(key=key), lambda _: None)
        except Problem as error:
            if error.status == 404:  # an answer to HEAD has no body to name its code
                return False
            raise
        return True

    def fetch_into(self, key: str, sha256: str, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.part")  # path holds the whole file or nothing

        def read(answer: httpx2.Response):
            whole(answer)
            digest = hashlib.sha256()
            with open(part, "wb") as out:
                for piece in answer.iter_bytes(PIECE):
                    digest.update(piece)
                    out.write(piece)
            if digest.hexdigest() != sha256:
                raise WrongFile(f"the dock's file {key} has the sha256 {digest.hexdigest()}, not {sha256}")
        try:
            self.remote.call(lambda: get_file._get_kwargs(key=key), read)
            os.replace(part, path)
        finally:
            part.unlink(missing_ok=True)

    def fetch(self, key: str, sha256: str) -> bytes:
        def read(answer: httpx2.Response) -> bytes:
            whole(answer)
            data = answer.read()
            if hashlib.sha256(data).hexdigest() != sha256:
                raise WrongFile(f"the dock's file {key} is not the one of sha256 {sha256}")
            return data
        return self.remote.call(lambda: get_file._get_kwargs(key=key), read)

    def put(self, key: str, content: bytes | Path, sha256: str) -> dict:
        """The dock checks what it received against sha256: a file damaged on the way is sent again."""
        length = content.stat().st_size if isinstance(content, Path) else len(content)

        def request() -> dict:
            sent = _pieces(content) if isinstance(content, Path) else content
            made = put_file._get_kwargs(key=key, sha256=sha256, body=File(payload=sent))
            made["headers"]["Content-Length"] = str(length)
            return made
        return self.remote.call(request, read_json, again=("digest_mismatch",))

    def delete(self, key: str):
        self.remote.call(lambda: delete_file._get_kwargs(key=key), lambda _: None)


def _pieces(path: Path) -> Iterator[bytes]:
    with open(path, "rb") as held:
        while piece := held.read(PIECE):
            yield piece
