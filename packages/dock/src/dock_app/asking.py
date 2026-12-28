"""The dock's service as its own command asks it."""

import contextlib
import hashlib
import os
import shutil
import sys
import tempfile
from compression import zstd
from pathlib import Path
from urllib.parse import urlparse

import httpx

from dock.errors import CorruptFile, DockError, DockSettingError
from dock.files import sha256_file
from dock.settings import setting

ADDRESS, TOKEN = "DOCK", "DOCK_TOKEN"
CHUNK = 1 << 20


class Refused(DockError):
    """The service answered with a problem."""


class Unreachable(DockError):
    """The service did not answer."""


def address() -> str:
    found = setting(ADDRESS)
    if found is None:
        raise DockSettingError(f"{ADDRESS} is not set: it gives the address of the dock's service, "
                               f"such as http://127.0.0.1:8001")
    parsed = urlparse(found)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise DockSettingError(f"{ADDRESS} gives the http:// or https:// address of the dock's service, such as "
                               f"http://127.0.0.1:8001, not {found!r}: where the service keeps its files is "
                               f"DOCK_STORE, set for `dock serve`")
    return found.rstrip("/")


class Dock:
    def __init__(self):
        self.client = httpx.Client(base_url=address(), timeout=httpx.Timeout(30, read=None))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.client.close()

    @contextlib.contextmanager
    def _asked(self, method, path, **request):
        try:
            with self.client.stream(method, path, **request) as answer:
                if answer.is_error:
                    answer.read()
                    try:
                        problem = answer.json()
                        raise Refused(f"{problem['code']}: {problem['detail']}")
                    except (ValueError, KeyError, TypeError):
                        raise Refused(f"the service answered {answer.status_code}") from None
                yield answer
        except httpx.HTTPError as error:
            raise Unreachable(f"{self.client.base_url}: {type(error).__name__}: {error}") from None

    def find(self, prefix):
        after = {}
        while True:
            with self._asked("GET", "/v1/files", params={"prefix": prefix, "limit": 10_000, **after}) as answer:
                answer.read()
                page = answer.json()
            for file in page["files"]:
                yield {"key": file["key"], "bytes": file["stored_bytes"]}
            if page["after"] is None:
                return
            after = {"after": page["after"]}

    def fetch(self, key, sha256=None, out=None):
        """The file's bytes written to out, a new file, or to standard output.
        Nothing is written of a file that does not match sha256."""
        if out is None and sha256 is None:
            self._receive(key, sys.stdout.buffer)
            sys.stdout.buffer.flush()
            return
        if out is not None and Path(out).exists():
            raise FileExistsError(f"{out} exists: give a new file")
        folder = Path(out).absolute().parent if out is not None else None
        with tempfile.NamedTemporaryFile(dir=folder, prefix=".dock-", delete=False) as held:
            try:
                found = self._receive(key, held)
                if sha256 is not None and found != sha256:
                    raise CorruptFile(f"{key} reads back as {found}, not {sha256}")
                if out is None:
                    held.seek(0)
                    shutil.copyfileobj(held, sys.stdout.buffer, CHUNK)
                    sys.stdout.buffer.flush()
                else:
                    held.close()
                    os.chmod(held.name, 0o666 & ~_umask())  # as any new file, not as a private temporary one
                    os.replace(held.name, out)
            finally:
                held.close()
                Path(held.name).unlink(missing_ok=True)

    def _receive(self, key, file) -> str:
        digest = hashlib.sha256()
        with self._asked("GET", "/v1/file", params={"key": key}, headers={"Accept-Encoding": "zstd"}) as answer:
            pieces = answer.iter_raw(CHUNK)
            for piece in _decompressed(pieces, key) if answer.headers.get("content-encoding") == "zstd" else pieces:
                digest.update(piece)
                file.write(piece)
        return digest.hexdigest()

    def put(self, key, path) -> dict:
        token = setting(TOKEN)
        if token is None:
            raise DockSettingError(f"{TOKEN} is not set: writing on the dock needs a token of its administrator's")
        if not token.isascii() or not token.isprintable() or " " in token:  # else the refusal would show it
            raise DockSettingError(f"{TOKEN} holds a character no token has")
        with open(path, "rb") as file:
            headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/octet-stream",
                       "Content-Length": str(os.fstat(file.fileno()).st_size)}
            with self._asked("PUT", "/v1/file", params={"key": key, "sha256": sha256_file(path)}, headers=headers,
                             content=iter(lambda: file.read(CHUNK), b"")) as answer:
                answer.read()
                return answer.json()


def _decompressed(pieces, key):
    """The original bytes of zstd frames that come one after the other."""
    reader = zstd.ZstdDecompressor()
    begun = False
    try:
        for piece in pieces:
            while piece:
                if reader.eof:
                    reader = zstd.ZstdDecompressor()
                begun = True
                if data := reader.decompress(piece):
                    yield data
                piece = reader.unused_data if reader.eof else b""
    except zstd.ZstdError as error:
        raise CorruptFile(f"{key}: {error}") from None
    if begun and not reader.eof:
        raise CorruptFile(f"{key}: its bytes end too soon")


def _umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask
