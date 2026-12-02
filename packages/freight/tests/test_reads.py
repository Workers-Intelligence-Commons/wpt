"""The read log as written: it reads back as it was, joins another log of
the same snapshot flag by flag, credits and lets an erasure reach only the
texts whose content was read, stays compact when a job reads every text
of a large snapshot, and the messages it travels beside read back."""

import io

import pytest

from freight import messages
from freight.reads import BadLog, Log

SNAPSHOT = {"id": "fox-s1", "name": "s1", "owner": "fox", "change": 7, "digest": "d"}


def test_a_log_reads_back_as_written_and_joins_another_of_the_same_snapshot():
    log = Log()
    own = log.section("fox", SNAPSHOT)
    own.mark("fox-3", 2, "content")
    own.mark("fox-3", 2, "listed")
    own.mark("up-12", 1, "credits")
    other = Log()
    other.section("fox", SNAPSHOT).mark("fox-3", 2, "credits")
    other.section("fox", {**SNAPSHOT, "id": "fox-s0"}).mark("fox-1", 1, "listed")
    log.join(other)
    back = Log.from_bytes(log.to_bytes())
    assert list(back.entries()) == list(log.entries()) == [
        {"depot": "fox", "id": "fox-1", "revision": 1, "flags": ["listed"], "credited": False},
        {"depot": "fox", "id": "fox-3", "revision": 2, "flags": ["listed", "content", "credits"], "credited": True},
        {"depot": "fox", "id": "up-12", "revision": 1, "flags": ["credits"], "credited": False}]
    assert back.to_bytes() == log.to_bytes() and (back.revisions(), back.credited()) == (3, 1)
    # only a content read is reached: listing and credits are metadata
    assert back.reaches(["nobody-1", "fox-3"]) and not back.reaches(["fox-1", "up-12", "fox-2"])
    for flag in ("places", "quotes"):
        quoted = Log()
        quoted.section("fox", SNAPSHOT).mark("fox-4", 1, flag)
        assert quoted.reaches(["fox-4"]) and quoted.credited() == 1
    with pytest.raises(ValueError):
        own.mark("fox-3", 3, "places")  # one revision of a text in a snapshot
    with pytest.raises(BadLog):
        Log.from_bytes(b"not a log")


def test_a_log_of_every_text_of_a_large_snapshot_takes_about_a_bit_a_text_and_flag():
    log = Log()
    section = log.section("fox", SNAPSHOT)
    texts = 200_000
    for number in range(1, texts + 1):
        section.mark(f"fox-{number}", 1, "listed")
        section.mark(f"fox-{number}", 1, "content")
    assert len(log.to_bytes()) < texts * 6 / 8


def test_a_message_and_its_bytes_read_back_as_written():
    stream = io.BytesIO()
    messages.write(stream, {"type": "append", "path": "x"}, "café\n".encode())
    messages.write(stream, {"type": "close", "path": "x"})
    stream.seek(0)
    assert messages.read(stream) == ({"type": "append", "path": "x", "bytes": 6}, "café\n".encode())
    assert messages.read(stream) == ({"type": "close", "path": "x"}, None)
    assert messages.read(stream) is None


@pytest.mark.parametrize("written", [b"not json\n", b'{"no": "type"}\n', b'{"type": "write", "bytes": 9}\nshort',
                                     b'{"type": "write", "bytes": "9"}\n'])
def test_a_line_that_is_no_message_is_refused(written):
    with pytest.raises(messages.BadMessage):
        messages.read(io.BytesIO(written))
