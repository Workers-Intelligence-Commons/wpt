"""An answer written on a caller's connection.

An answer that fits in GATHERED bytes is sent at once with its length. A
longer one is sent as it is read, in the chunks of HTTP/1.1, whose end is
told: a caller sees an answer cut short as such. A caller of HTTP/1.0 reads
until the connection closes. Whatever fails before the first byte is sent is
answered as a problem; past it, the connection is closed.

An answer is compressed with zstd when the request's Accept-Encoding allows
it. None is kept by a cache on the way: an erasure may cut a text at any
time.
"""

import itertools
import json
import socket
import traceback
from collections.abc import Iterable, Iterator
from compression import zstd
from email.utils import formatdate
from http import HTTPStatus

from depot.lines import ERROR, say
from depot.parts import NoPart

from .routes import STATUSES, Answer, Asked, Problem, answer, problem_of

GATHERED = 1 << 20  # bytes sent at once, and the most of an answer made before its first byte is sent
SEND = 100  # seconds a caller may take to accept GATHERED bytes
LEVEL = 1  # the zstd level: the network is faster than a higher one
AGAIN = 3  # times a read an erasure cut is made again before its first byte is sent


def respond(depot: str, connection: socket.socket, asked: Asked) -> tuple[int, bool]:
    """Answer the request over the depot at that address: (the answer's
    status, whether the connection can carry another request)."""
    connection.settimeout(SEND)
    for left in reversed(range(AGAIN)):
        try:
            found = answer(depot, asked)
            blocks = _blocks(found.chunks)
            first = list(itertools.islice(blocks, 2))
        except NoPart:  # the text reads other parts now
            if left:
                continue
            return refuse(connection, asked, Problem("unavailable", "an erasure is cutting these texts: ask again"))
        except Exception as error:
            problem = problem_of(error)
            if problem is None:
                say(traceback.format_exc().rstrip(), ERROR)
                problem = Problem("internal", "the depot failed: its log says why")
            return refuse(connection, asked, problem)
        return found.status, _send(connection, asked, found, first, blocks)


def refuse(connection: socket.socket, asked: Asked, problem: Problem) -> tuple[int, bool]:
    """Answer with a problem: as respond."""
    status = STATUSES[problem.code]
    body = json.dumps({"status": status, "code": problem.code, "detail": problem.detail}, ensure_ascii=False)
    found = Answer(status, "application/problem+json")
    return status, _send(connection, asked, found, [body.encode("utf-8", "replace")], iter(()))


def _send(connection, asked: Asked, found: Answer, first: list[bytes], rest: Iterator[bytes]) -> bool:
    whole = len(first) < 2  # everything was made already
    lines = [f"HTTP/1.1 {found.status} {HTTPStatus(found.status).phrase}", f"Date: {formatdate(usegmt=True)}",
             "Cache-Control: no-store"]
    blocks: Iterable[bytes] = itertools.chain(first, rest)
    if found.kind is not None:
        lines.append(f"Content-Type: {found.kind}")
        if zstd_allowed(asked.encodings):
            lines.append("Content-Encoding: zstd")
            blocks = _compressed(blocks)
    close = asked.close or not (whole or asked.chunked)
    if whole:
        blocks = [b"".join(blocks)]
        if found.kind is not None:
            lines.append(f"Content-Length: {len(blocks[0])}")
    elif asked.chunked:
        lines.append("Transfer-Encoding: chunked")
        blocks = _chunked(blocks)
    if close:
        lines.append("Connection: close")
    head = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")
    try:
        for block in blocks:
            connection.sendall(head + block if head else block)
            head = b""
    except NoPart:  # an erasure cut a text meanwhile: the caller sees the answer cut short, and asks again
        return False
    except OSError as error:
        if not isinstance(error, (ConnectionError, TimeoutError)):  # the caller went away or stopped reading
            say(traceback.format_exc().rstrip(), ERROR)
        return False
    except Exception:
        say(traceback.format_exc().rstrip(), ERROR)
        return False
    return not close


def zstd_allowed(encodings: str) -> bool:
    """Whether an Accept-Encoding header allows zstd: named, or covered by *, and not at the weight 0."""
    weights = {}
    for one in encodings.lower().split(","):
        name, *parameters = (part.strip() for part in one.split(";"))
        weight = next((part[2:] for part in parameters if part.startswith("q=")), "1")
        try:
            weights[name] = float(weight)
        except ValueError:
            weights[name] = 0.0
    return weights.get("zstd", weights.get("*", 0.0)) > 0


def _blocks(chunks: Iterable[bytes]) -> Iterator[bytes]:
    """The same bytes in blocks of GATHERED bytes, the last one shorter, none when there is no byte."""
    held, size = [], 0
    for chunk in chunks:
        for at in range(0, len(chunk), GATHERED):
            piece = chunk[at:at + GATHERED] if len(chunk) > GATHERED else chunk
            if size + len(piece) > GATHERED:
                yield b"".join(held)
                held, size = [], 0
            held.append(piece)
            size += len(piece)
    if held:
        yield b"".join(held)


def _compressed(blocks: Iterable[bytes]) -> Iterator[bytes]:
    """The bytes as one zstd frame."""
    compressor = zstd.ZstdCompressor(LEVEL)
    for block in blocks:
        if made := compressor.compress(block):
            yield made
    yield compressor.flush()


def _chunked(blocks: Iterable[bytes]) -> Iterator[bytes]:
    for block in blocks:
        yield b"%x\r\n%b\r\n" % (len(block), block)
    yield b"0\r\n\r\n"
