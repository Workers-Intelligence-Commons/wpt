"""A call to another service, made again while that service does not answer.

A service does not answer when the connection fails, breaks or stays
silent, when an answer is cut short or cannot be read, and when the answer
says `unavailable` or is a proxy's 502, 503 or 504. The call is then made
again from its start, after a wait that grows from FIRST to LONGEST
seconds, for as long as the service's patience since the first failure;
then it raises Unavailable. Every call the freight makes can be made twice:
it reads, or it puts the same bytes in the same place.

Any other refusal is a Problem at once, with the code the service gave.

    Remote(name, client, patience)
        call(request, read, again)   what read makes of the answer to a request
        json(request)                the JSON of the answer
        close()                      end the waits: a call that would be made again raises Unavailable
    Spooled(folder)                  bytes gathered in memory, past IN_MEMORY in a file
    pieces(content)                  the bytes of a content, piece after piece
    whole(answer)                    Cut for an answer that does not say where it ends
"""

import json
import tempfile
import threading
import time
from collections.abc import Callable, Iterator

import httpx2

from .lines import WARNING, say

FIRST, LONGEST = 0.1, 10.0  # seconds before the second try, and at most between two
SILENT = (502, 503, 504)  # what a proxy answers for a service that does not
PIECE = 1 << 20  # bytes read or sent at once
IN_MEMORY = 32 << 20  # bytes of one answer kept in memory: a longer one goes to a file
# connecting is quick or fails; an answer may wait on a snapshot listed for the first time, or on a file of many
# gigabytes stored
PATIENT = httpx2.Timeout(connect=10, read=600, write=120, pool=None)
BRISK = httpx2.Timeout(connect=5, read=30, write=30, pool=None)


class Unavailable(Exception):
    """A service did not answer for as long as the freight waits for it: what was asked may be asked again."""


class Problem(Exception):
    """A service refused a call. code: the one its description gives, None when the answer named none; status: the
    answer's."""

    def __init__(self, said: str, code: str | None, status: int):
        super().__init__(said)
        self.code, self.status = code, status


class Cut(Exception):
    """An answer that ended early, or that cannot be read."""


class Spooled:
    """Bytes written once, then read once by pieces: in memory up to IN_MEMORY, else in a file of folder without a
    name, which goes with it."""

    def __init__(self, folder=None):
        self.size = 0
        self._file = tempfile.SpooledTemporaryFile(max_size=IN_MEMORY, dir=folder)

    def write(self, piece: bytes):
        self._file.write(piece)
        self.size += len(piece)

    def pieces(self) -> Iterator[bytes]:
        self._file.seek(0)
        while piece := self._file.read(PIECE):
            yield piece

    def close(self):
        self._file.close()


def pieces(content: bytes | Spooled) -> Iterator[bytes]:
    if isinstance(content, Spooled):
        yield from content.pieces()
    else:
        yield content


def whole(answer: httpx2.Response):
    """Checked before bytes nothing else tells the length of are read: an answer that ends with its connection
    passes for whole when it was cut short."""
    if "content-length" not in answer.headers and answer.headers.get("transfer-encoding", "").lower() != "chunked":
        raise Cut("nothing says where its answer ends, so one cut short would pass for whole")


def read_json(answer: httpx2.Response):
    answer.read()
    try:
        return json.loads(answer.content)
    except ValueError:
        raise Cut("its answer is not the JSON it announced") from None


class Remote:
    """The service called name, reached through a generated client. patience: the seconds a call is made again for a
    service that does not answer (0: asked once)."""

    def __init__(self, name: str, client, patience: float = 0):
        self.name, self.patience = name, patience
        self._http = client.get_httpx_client()
        self._closed = threading.Event()

    def call(self, request: Callable[[], dict], read: Callable[[httpx2.Response], object], again: tuple = ()):
        """What read makes of the answer, open and not read yet, to the request (the arguments the generated client
        gives its HTTP client, made anew for each try). again: codes of refusals that ask for the same call again.
        Unavailable, or Problem for a refusal."""
        since, wait = None, FIRST
        while True:
            try:
                arguments = request()
                with self._http.stream(**arguments) as answer:
                    if not answer.is_success:
                        raise self._problem(answer)
                    found = read(answer)
                if since is not None:
                    say(f"the {self.name} answers again")
                return found
            except (httpx2.TransportError, httpx2.DecodingError, Cut) as error:
                why = f"{type(error).__name__}: {error}"
            except Problem as error:
                if error.code != "unavailable" and error.status not in SILENT and error.code not in again:
                    raise
                why = str(error)
            now = time.monotonic()
            if since is None:
                since = now
                if self.patience:
                    say(f"the {self.name} does not answer ({why}): asked again for {self.patience:g} s", WARNING)
            left = since + self.patience - now
            if left <= 0 or self._closed.wait(min(wait, left)):
                raise Unavailable(f"the {self.name} does not answer: {why}")
            wait = min(2 * wait, LONGEST)

    def json(self, request: Callable[[], dict]):
        return self.call(request, read_json)

    def _problem(self, answer: httpx2.Response) -> Problem:
        answer.read()
        try:
            said = json.loads(answer.content)
            return Problem(f"the {self.name} says {said['code']}: {said['detail']}", said["code"], answer.status_code)
        except (ValueError, KeyError, TypeError):
            return Problem(f"the {self.name} answers {answer.status_code}", None, answer.status_code)

    def close(self):
        self._closed.set()
