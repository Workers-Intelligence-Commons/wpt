"""The routes other services ask the depot (/v1/, depot_app.v1), asked over
HTTP and held to the depot's OpenAPI description (openapi.yaml)."""

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from compression import zstd
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import pytest

from depot import About, Declaration, Depot, NewText, api, pieces
from depot.schema import LONG
from depot_app.v1.workers import READERS, THREADS, Workers
from depot_app.v1.wire import zstd_allowed
from depot_app.web.server import Route, make_server
from described import Description

ME = Declaration("Ada Lovelace", "ada@example.org", True)
DESCRIBED = Description(Path(__file__).parents[1] / "openapi.yaml")
LONG_TEXT = "".join(f"line {n} of a long text, é\n" for n in range(LONG // 12))  # more than two pieces
PING = Route("GET", "/api/ping", lambda values, body: (200, {"ping": True}))  # stands for the web app's own routes


def quoting(source: str, exact: str) -> NewText:
    block = {"type": "excerpt", "source": source, "selector": {"type": "TextQuoteSelector", "exact": exact}}
    return NewText(kind="conversation", content=json.dumps({"messages": [
        {"role": "user", "content": [block]},
        {"role": "assistant", "content": [{"type": "text", "text": "Yes."}]}]}), licenses=("CC0-1.0",))


def filled(address: str) -> SimpleNamespace:
    """A depot that holds something for every route to answer: its address, its texts' ids and its two snapshots,
    the second made after an erasure cut one text and removed another whole."""
    depot = Depot.new(address, About("test-depot", "Ada Lovelace", "ada@example.org"))
    depot.add_license("CC0-1.0", "Creative Commons Zero v1.0 Universal", "The CC0 text.")
    [fox, dog, gone, long] = depot.add(
        [NewText(text="the quick fox", licenses=("CC0-1.0",), tags=("en",), title="Fox", authors=("Ann",),
                 notice="(c) Ann"),
         NewText(text="the lazy dog", licenses=("CC0-1.0",)), NewText(text="to remove", licenses=("CC0-1.0",)),
         NewText(text=LONG_TEXT, licenses=("CC0-1.0",), tags=("en", "long"))], ME)
    [talk] = depot.add([quoting(fox, "quick")], ME)
    depot.edit_scores([{"id": fox, "scores": [{"name": "rank", "value": 4, "content_version": 1}]}], ME)
    depot.decide("admitted", "true", ME)
    first = depot.create_snapshot()["id"]
    for needle in ((dog, 4, 9), (gone, None, None)):
        depot.decide_erasure(depot.ask_erasure("asked by its author", [needle], ME), "admitted", ME)
    second = depot.create_snapshot()["id"]
    return SimpleNamespace(address=depot.address, depot=depot, fox=fox, dog=dog, gone=gone, long=long, talk=talk,
                           first=first, second=second)


def ask(port: int, method: str, target: str, body=None, headers=None, connection=None):
    """(status, headers, bytes) of a request, a JSON body sent for a value."""
    own = connection or http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
        own.request(method, target, data, {**({} if body is None else {"Content-Type": "application/json"}),
                                           **(headers or {})})
        answer = own.getresponse()
        return answer.status, answer.headers, answer.read()
    finally:
        if connection is None:
            own.close()


@pytest.fixture(scope="module")
def held(tmp_path_factory):
    """filled, served: its port, its workers, and ask(operation id, body, **path and query values) -> the answer's
    status and body (a value for JSON), both the request and the answer held to the description."""
    found = filled(str(tmp_path_factory.mktemp("service") / "depot.sqlite"))
    workers = Workers(found.address)
    server = make_server([PING], None, workers=workers)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    found.port, found.workers = server.server_address[1], workers

    def call(asked, body=None, checked=True, **values):
        operation = next(one for one in DESCRIBED.operations if one.id == asked)
        target = operation.path.format(**{key: quote(str(value), safe="") for key, value in values.items()})
        query = "&".join(f"{key}={quote(str(value), safe='')}" for key, value in values.items()
                         if f"{{{key}}}" not in operation.path)
        target += f"?{query}" if query else ""
        sent = b"" if body is None else json.dumps(body).encode()
        if checked:
            DESCRIBED.check_request(operation.method, target, {"Content-Type": "application/json"}, sent)
        status, headers, answer = ask(found.port, operation.method, target, body)
        DESCRIBED.check_answer(operation, status, headers, answer)
        return status, json.loads(answer) if "json" in headers.get("Content-Type", "") else answer
    found.call = call
    yield found
    server.shutdown()
    server.server_close()
    workers.stop()


def framed(answer: bytes) -> list[bytes]:
    """The contents of an answer of /v1/contents."""
    found = []
    while answer:
        size, _, answer = answer.partition(b"\n")
        found.append(answer[:int(size)])
        assert len(found[-1]) == int(size)
        answer = answer[int(size):]
    return found


def test_every_route_of_the_description_answers_as_it_says_what_depot_api_reads(held):
    at, snap = held.address, held.first
    named = [held.long, held.dog, held.gone, "test-depot-999", "no id"]
    revisions = [{"id": held.fox, "revision": 1}, {"id": held.talk, "revision": 1}]
    selectors = [{"exact": "line 9 of"}, {"exact": "no such passage"}, {"exact": "long"}]
    content = {"text": held.long, "revision": 1}
    asked = {  # each operation: what it is asked, and what it answers
        "getHealth": ({}, b""),
        "getAbout": ({}, api.about(at)),
        "listSnapshots": ({}, [api.snapshot(at, held.second), api.snapshot(at, held.first)]),
        "getSnapshot": ({"snapshot": snap}, api.snapshot(at, snap)),
        "readListing": ({"snapshot": snap, "body": {}}, {"entries": list(api.listing(at, snap)), "after": None}),
        "getListingSize": ({"snapshot": snap}, api.listing_size(at, snap)),
        "readSample": ({"snapshot": snap, "points": 3}, list(api.sampled(at, snap, 3))),
        "findSnapshotTexts": ({"snapshot": snap, "body": {"ids": named}}, api.texts(at, snap, named)),
        "findHeldTexts": ({"snapshot": snap, "body": {"ids": named}}, [held.long, held.dog, held.gone]),
        "getContent": (content, LONG_TEXT.encode()),
        "readContents": ({"body": {"asked": revisions}},
                         b"".join(b"%d\n%b" % (len(one), one) for one in api.contents(at, [
                             [one["id"], 1, None] for one in revisions]))),
        "findMatches": ({"body": {"asked": [{**revisions[0], "selectors": [{"exact": "quick"}]},
                                            {"id": held.long, "revision": 1, "selectors": selectors, "pieced": True}]}},
                        [[[]], [[0], None, None]]),
        "findQuotedTexts": ({"body": {"asked": revisions}}, [[], [held.fox]]),
        "findCredits": ({"body": {"asked": [{"id": held.fox, "revision": 2}, revisions[1]]}},
                        api.credits(at, [[held.fox, 2], [held.talk, 1]])),
        "findLicenses": ({"body": {"ids": ["MIT", "CC0-1.0"]}},
                         [{"id": "CC0-1.0", "name": "Creative Commons Zero v1.0 Universal", "text": "The CC0 text."}]),
        "findNotices": ({"body": {"ids": [api.credits(at, [[held.fox, 1]])[0]["notice"], "none"]}},
                        [{"id": api.credits(at, [[held.fox, 1]])[0]["notice"], "text": "(c) Ann"}]),
        "listErasures": ({}, api.erasures(at)),
    }
    assert set(asked) == {one.id for one in DESCRIBED.operations}
    for name, (values, answer) in asked.items():
        assert held.call(name, **values) == (204 if name == "getHealth" else 200, answer), name
    assert len(asked["listErasures"][1]["erasures"]) == 2 and asked["findCredits"][1][0]["scores"]


def test_snapshots_are_chosen_by_name_by_owner_and_by_how_many(held):
    first, second = (api.snapshot(held.address, one) for one in (held.first, held.second))

    assert held.call("listSnapshots", limit=1) == (200, [second])
    assert held.call("listSnapshots", name=first["name"], owner="test-depot") in ((200, [first]), (200, [second, first]))
    assert held.call("listSnapshots", name="none") == held.call("listSnapshots", owner="another") == (200, [])


def test_a_listing_read_page_by_page_is_the_listing_read_at_once(held):
    whole = list(api.listing(held.address, held.first))
    for limit in (1, 3, len(whole)):
        entries, after = [], None
        while True:
            _, page = held.call("readListing", {"after": after, "limit": limit}, snapshot=held.first)
            entries += page["entries"]
            assert len(page["entries"]) <= limit
            if (after := page["after"]) is None:
                break
        assert entries == whole
    assert held.gone not in {one["id"] for one in whole}  # the erasure removed it whole
    assert [one["piece"] for one in whole if one["id"] == held.long]


def test_a_content_is_given_whole_by_piece_or_by_span(held):
    count = pieces.count(len(LONG_TEXT))
    assert count > 2

    each = [held.call("getContent", text=held.long, revision=1, piece=n)[1] for n in range(count)]
    assert b"".join(each) == LONG_TEXT.encode()
    asked = [{"id": held.long, "revision": 1, "piece": n} for n in reversed(range(count))] + [
        {"id": held.fox, "revision": 1, "piece": None}, {"id": held.long, "revision": 1}]
    assert framed(held.call("readContents", {"asked": asked})[1]) == [*reversed(each), b"the quick fox",
                                                                     LONG_TEXT.encode()]
    span = {"start": 20, "end": len(LONG_TEXT) - 7}  # longer than what is read of a span at a time
    assert held.call("getContent", text=held.long, revision=1, **span) == (200, LONG_TEXT[20:-7].encode())
    assert held.call("getContent", text=held.fox, revision=1, start=10, end=99) == (200, b"fox")
    assert held.call("getContent", text=held.fox, revision=1, start=50, end=99) == (200, b"")


def test_what_the_depot_does_not_hold_is_not_found_and_no_part_of_an_answer_is_sent(held):
    none = {"id": "test-depot-999", "revision": 1}
    for name, values in (("getSnapshot", {"snapshot": "none"}), ("getListingSize", {"snapshot": "none"}),
                         ("readSample", {"snapshot": "none", "points": 1}),
                         ("readListing", {"snapshot": "none", "body": {}}),
                         ("findSnapshotTexts", {"snapshot": "none", "body": {"ids": [held.fox]}}),
                         ("findHeldTexts", {"snapshot": "none", "body": {"ids": [held.fox]}}),
                         ("getContent", {"text": held.fox, "revision": 9}),
                         ("getContent", {"text": held.talk, "revision": 1, "piece": 0}),
                         ("getContent", {"text": held.long, "revision": 1, "piece": 99}),
                         ("getContent", {"text": held.fox, "revision": 10 ** 30}),
                         ("readContents", {"body": {"asked": [{"id": held.fox, "revision": 1}, none]}}),
                         ("findCredits", {"body": {"asked": [none]}}),
                         ("findCredits", {"body": {"asked": [{"id": held.fox, "revision": 10 ** 30}]}}),
                         ("findMatches", {"body": {"asked": [{**none, "selectors": []}]}})):
        status, problem = held.call(name, **values)
        assert (status, problem["code"]) == (404, "not_found"), (name, values)
    for method, target in (("GET", "/v1/none"), ("DELETE", "/v1/about"), ("GET", "/v1/contents"), ("POST", "/v1/about")):
        status, headers, answer = ask(held.port, method, target)
        assert (status, headers["Content-Type"]) == (404, "application/problem+json")
        assert json.loads(answer)["code"] == "not_found"


REVISION = {"id": "test-depot-1", "revision": 1}
BODIES = {  # bodies at the edges of what the description allows, some in and some out
    "readListing": [{"limit": 0}, {"limit": 65_537}, {"limit": "1"}, {"limit": True}, {"limit": 1.0}, {"limit": None},
                    {"after": None}, {"after": []}, {"after": "x"}, {"more": 1}, [], None],
    "findHeldTexts": [{}, {"ids": None}, {"ids": [1]}, {"ids": []}, {"ids": ["x"] * 65_536}, {"ids": ["x"] * 65_537},
                      {"ids": [], "more": 1}],
    "findLicenses": [{"ids": "x"}, {"ids": [None]}, {"ids": []}],
    "readContents": [{"asked": []}, {"asked": [REVISION] * 4097}, {"asked": [REVISION] * 4096},
                     {"asked": [{**REVISION, "piece": -1}]}, {"asked": [{**REVISION, "piece": None}]},
                     {"asked": [{**REVISION, "piece": "0"}]}, {"asked": [{**REVISION, "more": 1}]},
                     {"asked": [{"id": "test-depot-1"}]}, {"asked": [{"revision": 1}]}, {"asked": [1]},
                     {"asked": [{**REVISION, "revision": 0}]}, {"asked": [{**REVISION, "revision": 1.5}]}],
    "findMatches": [{"asked": []}, {"asked": [REVISION]}, {"asked": [{**REVISION, "selectors": [{}]}]},
                    {"asked": [{**REVISION, "selectors": [{"exact": "a", "prefix": 1}]}]},
                    {"asked": [{**REVISION, "selectors": [{"exact": "a", "note": 1}]}]},
                    {"asked": [{**REVISION, "selectors": [], "pieced": 1}]}, {"asked": [{**REVISION, "selectors": []}]}],
    "findQuotedTexts": [{"asked": []}, {"asked": [{**REVISION, "piece": 1}]}, {"asked": [REVISION]}],
    "findCredits": [{"asked": []}, {"asked": {}}, {"asked": [REVISION]}],
}


@pytest.mark.parametrize("name", BODIES)
def test_a_body_is_refused_exactly_when_the_description_does_not_allow_it(held, name):
    operation = next(one for one in DESCRIBED.operations if one.id == name)
    schema = DESCRIBED.read(operation.described["requestBody"])["content"]["application/json"]["schema"]
    path = {"snapshot": held.first} if "{snapshot}" in operation.path else {}
    for body in BODIES[name]:
        status, answer = ask_raw(held, operation, path, body)
        allowed = DESCRIBED.valid(schema, body)
        assert (status == 200) == allowed and (allowed or answer["code"] == "invalid"), (str(body)[:100], status)


def ask_raw(held, operation, path, body):
    status, headers, answer = ask(held.port, operation.method, operation.path.format(**path), json.dumps(body).encode())
    DESCRIBED.check_answer(operation, status, headers, answer)
    return status, json.loads(answer) if "json" in headers["Content-Type"] else answer


def test_a_query_a_place_or_a_body_that_cannot_be_read_is_invalid(held):
    for name, values in (("listSnapshots", {"limit": 0}), ("listSnapshots", {"limit": 1001}),
                         ("listSnapshots", {"limit": "x"}), ("readSample", {"snapshot": held.first}),
                         ("readSample", {"snapshot": held.first, "points": 0}), ("listErasures", {"since": -1}),
                         ("getContent", {"text": held.fox, "revision": 0}),
                         ("getContent", {"text": held.fox, "revision": "x"}),
                         ("getContent", {"text": held.fox, "revision": 1, "start": 1}),
                         ("getContent", {"text": held.long, "revision": 1, "piece": 0, "start": 0, "end": 1}),
                         ("readListing", {"snapshot": held.first, "body": {"after": ["x", "test-depot", 1, -1]}})):
        status, problem = held.call(name, checked=False, **values)
        assert (status, problem["code"]) == (400, "invalid"), (name, values)
    for body in (b"", b"{", b"\xff", b'{"ids": ["\\ud800"]}', b"[" * 100_000):
        assert ask(held.port, "POST", "/v1/licenses", body, {"Content-Type": "application/json"})[0] == 400


def test_numbers_past_what_the_depot_stores_are_answered_not_failed(held):
    far = 10 ** 30
    for body in ({"after": ["9" * 19, "zzz", far, far]}, {"after": ["-" + "9" * 19, "a", 0, -1]}):
        assert held.call("readListing", body, snapshot=held.first)[0] == 200
    assert held.call("listErasures", since=far)[1]["erasures"] == []
    assert held.call("findQuotedTexts", {"asked": [{"id": held.talk, "revision": far}]})[0] == 200
    assert held.call("findHeldTexts", {"ids": [f"test-depot-{far}"]}, snapshot=held.first) == (200, [])
    assert held.call("getContent", text=held.fox, revision=1, start=0, end=far) == (200, b"the quick fox")


def test_an_answer_is_compressed_only_for_a_caller_that_allows_it(held):
    target = f"/v1/texts/{held.long}/revisions/1/content"

    status, headers, answer = ask(held.port, "GET", target, headers={"Accept-Encoding": "gzip, zstd"})
    assert (status, headers["Content-Encoding"]) == (200, "zstd") and len(answer) < len(LONG_TEXT) // 2
    assert zstd.decompress(answer) == LONG_TEXT.encode()
    assert ask(held.port, "GET", target, headers={"Accept-Encoding": "zstd;q=0"})[1]["Content-Encoding"] is None
    status, headers, answer = ask(held.port, "GET", "/v1/none", headers={"Accept-Encoding": "zstd"})
    assert status == 404 and json.loads(zstd.decompress(answer))["code"] == "not_found"


@pytest.mark.parametrize("header, allowed", [("", False), ("zstd", True), ("br, ZSTD;q=0.5", True), ("*", True),
                                             ("*, zstd;q=0", False), ("gzip", False), ("zstd;q=x", False)])
def test_an_accept_encoding_allows_zstd(header, allowed):
    assert zstd_allowed(header) is allowed


def test_a_connection_carries_many_requests_and_one_that_cannot_be_read_ends_it(held):
    connection = http.client.HTTPConnection("127.0.0.1", held.port, timeout=60)
    connection.connect()
    kept = connection.sock
    for target, status in (("/v1/about", 200), (f"/v1/texts/{held.long}/revisions/1/content", 200), ("/v1/none", 404),
                           ("/v1/health", 204), ("/v1/about", 200)):
        assert ask(held.port, "GET", target, connection=connection)[0] == status
        assert connection.sock is kept
    status, headers, answer = ask(held.port, "POST", "/v1/contents", b"",
                                  {"Content-Length": str(1 << 40)}, connection)
    assert (status, headers["Connection"], json.loads(answer)["code"]) == (400, "close", "invalid")
    connection.close()


def test_a_caller_of_http_1_0_reads_a_long_answer_until_the_connection_closes(held):
    with socket.create_connection(("127.0.0.1", held.port), timeout=60) as connection:
        connection.sendall(f"GET /v1/texts/{held.long}/revisions/1/content HTTP/1.0\r\n\r\n".encode())
        with connection.makefile("rb") as answer:
            head, _, body = answer.read().partition(b"\r\n\r\n")
    assert b"chunked" not in head and body == LONG_TEXT.encode()


def test_callers_that_do_not_read_their_answers_hold_neither_the_web_app_nor_the_other_callers(held):
    body = json.dumps({"asked": [{"id": held.long, "revision": 1}] * 40}).encode()  # past what a connection buffers
    stuck = []
    try:
        for _ in range(READERS * THREADS // 2):
            connection = socket.create_connection(("127.0.0.1", held.port), timeout=60)
            stuck.append(connection)
            connection.sendall(b"POST /v1/contents HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        for connection in stuck:
            assert connection.recv(16).startswith(b"HTTP/1.1 200")  # its answer began
        assert ask(held.port, "GET", "/api/ping")[0] == 200
        assert held.call("getContent", text=held.fox, revision=1) == (200, b"the quick fox")
        assert held.call("getListingSize", snapshot=held.first)[0] == 200
    finally:
        for connection in stuck:
            connection.close()


def test_a_worker_that_died_is_started_again_at_the_next_request(held):
    assert held.call("getAbout")[0] == 200
    for one in (held.workers._lister, *held.workers._readers):
        one.start()
        one._process.kill()
        one._process.join()
    for name, values in (("getAbout", {}), ("getListingSize", {"snapshot": held.first})):
        assert held.call(name, **values)[0] == 200


def test_an_erasure_carried_out_while_the_service_runs_is_seen_at_the_next_request(tmp_path):
    found = filled(str(tmp_path / "depot.sqlite"))
    workers = Workers(found.address)
    server = make_server([], None, workers=workers)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        mark = json.loads(ask(port, "GET", "/v1/erasures")[2])["mark"]
        listed = json.loads(ask(port, "POST", f"/v1/snapshots/{found.first}/listing", {})[2])["entries"]
        assert found.fox in {one["id"] for one in listed}
        long = f"/v1/texts/{found.long}/revisions/1/content?piece=0"
        assert b"line 1 of" in ask(port, "GET", long)[2]

        start = LONG_TEXT.index("line 1 of")
        for needle in ((found.fox, None, None), (found.long, start, start + len("line 1 of"))):
            found.depot.decide_erasure(found.depot.ask_erasure("asked", [needle], ME), "admitted", ME)

        after = json.loads(ask(port, "GET", f"/v1/erasures?since={mark}")[2])
        assert after["mark"] > mark and [one["texts"] for one in after["erasures"]] == [[found.fox], [found.long]]
        left = json.loads(ask(port, "POST", f"/v1/snapshots/{found.first}/listing", {})[2])["entries"]
        assert found.fox not in {one["id"] for one in left}
        assert b"line 1 of" not in ask(port, "GET", long)[2]
    finally:
        server.shutdown()
        server.server_close()
        workers.stop()


SERVE = ("import sys\nfrom depot_app import main\nfrom depot_app.web import ui\n"
         "def missing():\n    raise ui.UiBuildFailed('no interface in this test')\n"
         "ui.built = missing\nif __name__ == '__main__':\n    sys.exit(main(['serve', '--port', '0']))\n")


@pytest.mark.skipif(sys.platform == "win32", reason="Ctrl+C is sent as a POSIX signal")
def test_the_serve_command_serves_until_ctrl_c_and_without_its_interface_serves_all_but_the_pages(tmp_path):
    found = filled(str(tmp_path / "depot.sqlite"))
    script = tmp_path / "serve.py"
    script.write_text(SERVE, encoding="utf-8")
    environ = {**os.environ, "DEPOT": found.address, "PYTHONUNBUFFERED": "1"}
    environ.pop("DEPOT_URL", None)
    process = subprocess.Popen([sys.executable, str(script)], cwd=tmp_path, env=environ, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stop = threading.Timer(120, process.kill)
    stop.start()
    try:
        line = process.stdout.readline()
        port = int(line.split("http://127.0.0.1:")[1].split("/")[0])
        assert ask(port, "GET", "/v1/health")[0] == 204
        assert ask(port, "GET", "/api/about")[0] == 200
        assert ask(port, "GET", "/")[0] == 404
        process.send_signal(signal.SIGINT)
        _, told = process.communicate()
    finally:
        stop.cancel()
        process.kill()
    assert process.returncode == 0 and "no interface in this test" in told
    deadline = time.monotonic() + 60
    while True:  # its workers ended with it: nothing holds the port
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            assert time.monotonic() < deadline
        except ConnectionRefusedError:
            break
