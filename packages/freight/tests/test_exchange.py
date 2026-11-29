"""The messages between the freight and the programs of a request, and a
program's failures as the freight sees them."""

import io
import json

import pytest

from freight import code, messages
from freight import sandbox as sandboxes
from freight.exchange import Preparation, ProgramFailed


def test_a_message_and_its_content_read_back_as_written():
    stream = io.BytesIO()
    messages.write(stream, {"type": "take", "ref": 3}, "café\n".encode())
    messages.write(stream, {"type": "end"})
    stream.seek(0)
    assert messages.read(stream, messages.CONTENT) == ({"type": "take", "ref": 3, "bytes": 6}, "café\n".encode())
    assert messages.read(stream, messages.CONTENT) == ({"type": "end"}, None)
    assert messages.read(stream, messages.CONTENT) is None


def test_bytes_is_a_length_only_in_a_message_that_carries_content():
    # a program's file message may name its own `bytes`: no content follows it
    stream = io.BytesIO(b'{"type": "file", "path": "x", "bytes": 1048576}\n{"type": "done"}\n')
    assert messages.read(stream) == ({"type": "file", "path": "x", "bytes": 1048576}, None)
    assert messages.read(stream) == ({"type": "done"}, None)


@pytest.mark.parametrize("written", [b"not json\n", b'{"no": "type"}\n', b'{"type": "take", "bytes": 9}\nshort'])
def test_a_line_that_is_no_message_is_refused(written):
    with pytest.raises(messages.BadMessage):
        messages.read(io.BytesIO(written), messages.CONTENT)


def preparation(tmp_path, body: str) -> Preparation:
    """A preparation whose code is the Python function body, run unconfined."""
    text = "import json, sys\n\n\ndef main():\n" + "".join(f"    {line}\n" for line in body.splitlines())
    folder = code.write({"files": {"fake.py": text}, "entry": "fake:main"}, tmp_path / "code")
    return Preparation("fake", folder, "fake:main", {}, {}, tmp_path / "out", 1, sandboxes.chosen(sandboxes.NONE))


def test_a_program_that_says_failed_fails_the_job_with_its_reason(tmp_path):
    with pytest.raises(ProgramFailed, match="no vocabulary"):
        preparation(tmp_path, 'sys.stdin.readline()\n'
                              'print(json.dumps({"type": "failed", "reason": "no vocabulary"}), flush=True)')


def test_a_program_that_writes_no_message_or_ends_early_fails_the_job(tmp_path):
    with pytest.raises(ProgramFailed):
        preparation(tmp_path, 'sys.stdin.readline()\nprint("hello", flush=True)')
    ready = json.dumps({"type": "ready", "name": "fake", "version": "1", "unit": "tokens", "kinds": ["plain"],
                       "weighs": True})
    with preparation(tmp_path / "b", f'sys.stdin.readline()\nprint({ready!r}, flush=True)') as fake:
        with pytest.raises(ProgramFailed):
            fake.end()
