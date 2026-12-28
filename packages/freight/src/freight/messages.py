"""The messages between the freight and the program it runs
(docs/api/freight.md, "The exchange with the code"), on byte streams: each
one line of JSON in UTF-8 ended by a line feed. A message that carries
bytes names their length in `bytes`, a whole number, and exactly that many
bytes follow the line.

    read(stream)                      the next message and its bytes, None at the stream's end
    write(stream, message, content)   one message, with its bytes when given
"""

import json

from .remote import Spooled, pieces


class BadMessage(Exception):
    """A line that is no message, or bytes cut short."""


def read(stream) -> tuple[dict, bytes | None] | None:
    """(message, its bytes or None) read from stream; None at the stream's
    end. BadMessage for a line that is no JSON object with a type, a
    `bytes` that is no length, or bytes shorter than it says."""
    line = stream.readline()
    if not line:
        return None
    try:
        message = json.loads(line)
    except ValueError:
        raise BadMessage(f"a line that is no message: {line[:200]!r}") from None
    if not isinstance(message, dict) or not isinstance(message.get("type"), str):
        raise BadMessage(f"a line that is no message: {line[:200]!r}")
    if "bytes" not in message:
        return message, None
    size = message["bytes"]
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise BadMessage(f"a message whose bytes is no length: {line[:200]!r}")
    content = stream.read(size)
    if len(content) != size:
        raise BadMessage(f"a {message['type']} message names {size} bytes and the stream ended after {len(content)}")
    return message, content


def write(stream, message: dict, content: bytes | Spooled | None = None):
    """Write message, and its bytes after it with their length in `bytes`. Spooled bytes are closed once written."""
    if content is not None:
        message = {**message, "bytes": content.size if isinstance(content, Spooled) else len(content)}
    stream.write(json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n")
    if content is not None:
        for piece in pieces(content):
            stream.write(piece)
    if isinstance(content, Spooled):
        content.close()
