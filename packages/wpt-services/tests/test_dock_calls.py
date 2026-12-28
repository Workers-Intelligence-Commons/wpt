"""What WPT asks of the dock (wpt_services.dock), against a real one and
behind a proxy that loses answers: bytes streamed and checked, a dock that
stops answering, lines sent again, tokens."""

import hashlib
import http.server
import threading
import tracemalloc
import urllib.request

import pytest

import services
from wpt_services import dock as api
from wpt_services.errors import CorruptFile, DockUnavailable, MissingFile, Unauthorized

MIB = 1 << 20


class Proxy:
    """Passes each request to the dock at address, and its answer back, unless loses(method, path, how many times
    this was asked) says to close the connection halfway through the answer, or before one without a body."""

    def __init__(self, address, loses):
        seen = {}

        class Handler(http.server.BaseHTTPRequestHandler):
            def passed(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                asked = urllib.request.Request(address + self.path, data=body or None, method=self.command,
                                               headers={name: value for name, value in self.headers.items()
                                                        if name.lower() not in ("host", "accept-encoding")})
                with urllib.request.urlopen(asked) as answer:
                    data = answer.read()
                    seen[self.command, self.path] = seen.get((self.command, self.path), 0) + 1
                    lost = loses(self.command, self.path, seen[self.command, self.path])
                    self.close_connection = lost
                    if lost and not data:
                        return
                    self.send_response(answer.status)
                    for name, value in answer.headers.items():
                        if name.lower() not in ("content-length", "transfer-encoding", "connection", "date", "server"):
                            self.send_header(name, value)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data[:len(data) // 2] if lost else data)

            do_GET = do_PUT = do_POST = passed

            def log_message(self, *_):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.address = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def losing(dock):
    """losing(loses): the address of a proxy to the test's dock, which knows the tests' token."""
    proxies = []

    def make(loses):
        proxies.append(Proxy(dock, loses))
        return api.url(environ={"DOCK": proxies[-1].address, "DOCK_TOKEN": services.TOKEN})

    yield make
    for proxy in proxies:
        proxy.server.shutdown()
        proxy.server.server_close()


def test_a_large_file_is_sent_and_fetched_a_piece_at_a_time(dock, tmp_path):
    # a checkpoint or a corpus file may be larger than the memory: neither way may hold it whole
    source, back = tmp_path / "large.bin", tmp_path / "back.bin"
    source.write_bytes(b"".join(hashlib.sha256(bytes([n % 256, n // 256])).digest() * (MIB // 32) for n in range(64)))
    tracemalloc.start()
    try:
        stored = api.put_from(dock, "models/large.bin", source)
        kept = api.put_content_from(dock, source)
        api.fetch_into(dock, stored["key"], back, stored["sha256"])
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert back.read_bytes() == source.read_bytes()
    assert kept["sha256"] == stored["sha256"] and stored["bytes"] == 64 * MIB
    assert peak < 16 * MIB


def test_a_file_that_is_not_the_one_of_its_sha256_is_refused_and_the_one_there_stays(dock, tmp_path):
    api.put(dock, "corpora/a.parquet", b"other bytes")
    wanted = hashlib.sha256(b"the bytes a record names").hexdigest()
    there = tmp_path / "a.parquet"
    there.write_bytes(b"there before")
    with pytest.raises(CorruptFile, match="corpora/a.parquet"):
        api.fetch(dock, "corpora/a.parquet", wanted)
    with pytest.raises(CorruptFile):
        api.fetch_into(dock, "corpora/a.parquet", there, wanted)
    with pytest.raises(MissingFile):
        api.fetch_into(dock, "corpora/none.parquet", there, wanted)
    assert there.read_bytes() == b"there before" and list(tmp_path.glob("*.part")) == []


def test_an_answer_cut_short_is_never_taken_for_the_file(losing, tmp_path):
    data = b"tokens " * 10_000
    dock = losing(lambda method, path, time: method == "GET" and time <= 2)
    stored = api.put(dock, "corpora/a.parquet", data)
    with pytest.raises(DockUnavailable):  # asked once: nothing here waits
        api.fetch(dock, stored["key"], stored["sha256"])
    with api.patient(60):
        assert api.fetch_into(dock, stored["key"], tmp_path / "a", stored["sha256"])["bytes"] == len(data)
    assert (tmp_path / "a").read_bytes() == data


def test_lines_whose_answer_was_lost_are_sent_again_and_added_once(losing):
    lost = []
    dock = losing(lambda method, path, time: method == "POST" and not lost and not lost.append(path))
    api.write_record(dock, "20261228T000000Z-run", "start.json", b"{}\n")
    api.append_record(dock, "20261228T000000Z-run", "events.jsonl", b'{"line": 1}\n')
    with pytest.raises(DockUnavailable):  # the dock added the line, and this process cannot know it
        api.flush_records(dock)
    api.append_record(dock, "20261228T000000Z-run", "events.jsonl", b'{"line": 2}\n')
    api.flush_records(dock)
    assert api.read_record(dock, "20261228T000000Z-run", "events.jsonl") == b'{"line": 1}\n{"line": 2}\n'


def test_a_run_waits_for_a_dock_that_stopped_and_a_command_whose_dock_is_not_started_does_not(dock, tmp_path):
    stored = api.put(dock, "corpora/a", b"a")
    services.stop(dock, kill=True)
    with pytest.raises(DockUnavailable):  # nobody asked to wait
        api.fetch(dock, stored["key"], stored["sha256"])
    said = []
    back = threading.Timer(0.5, services.start_again, [dock])
    with api.patient(60, lambda text, level: said.append(text)):
        back.start()
        assert api.fetch(dock, stored["key"], stored["sha256"]) == b"a"
        back.join()
        never = api.url(environ={"DOCK": "http://127.0.0.1:9"})  # nothing listens there, and never did
        with pytest.raises(DockUnavailable):
            api.ready(never)
    assert len(said) == 2 and "does not answer" in said[0] and "answers again" in said[1]


def test_reading_needs_no_token_and_a_write_without_one_says_which_setting_holds_it(dock):
    stored = api.put(dock, "corpora/a", b"a")
    api.url(environ={"DOCK": dock})
    assert api.fetch(dock, stored["key"], stored["sha256"]) == b"a"
    with pytest.raises(Unauthorized, match="DOCK_TOKEN"):
        api.put(dock, "corpora/b", b"b")
    api.url(environ={"DOCK": dock, "DOCK_TOKEN": "not-the-one"})
    with pytest.raises(Unauthorized, match="DOCK_TOKEN") as refused:
        api.put(dock, "corpora/b", b"b")
    assert "not-the-one" not in str(refused.value)
