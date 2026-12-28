"""Files, contents, records and results, through the service."""

import hashlib
import json
import os
import random
import socket
import threading
from compression import zstd

import pytest

from dock import api
from dock.kinds import Bucket

MIB = 1 << 20
TEXT = b"".join(f"line {i} of a text that compresses well\n".encode() for i in range(150_000))  # about 6 MB
NOISE = random.Random(1).randbytes(11 * MIB)  # does not compress; goes to a bucket in 3 parts


def sha(data) -> str:
    return hashlib.sha256(data).hexdigest()


def code(answer) -> str:
    return answer.json()["code"]


@pytest.mark.parametrize("data", [TEXT, NOISE, b"", b"short"], ids=["text", "noise", "empty", "short"])
def test_a_file_comes_back_whole_in_part_and_compressed(dock, data):
    stored = dock.put("models/m/file", data, sha256=sha(data))
    assert stored.json() == {"key": "models/m/file", "sha256": sha(data), "bytes": len(data)}
    plain = dock.get("models/m/file", **{"Accept-Encoding": "identity"})
    assert plain.content == data and "content-encoding" not in plain.headers
    with dock.anyone.stream("GET", "/v1/file", params={"key": "models/m/file"},
                            headers={"Accept-Encoding": "zstd"}) as answer:
        sent = b"".join(answer.iter_raw())
    assert (zstd.decompress(sent) if data else sent) == data
    assert answer.headers.get("content-encoding") == ("zstd" if data else None)
    if data is TEXT:
        assert len(sent) < len(data) / 5
    assert dock.anyone.head("/v1/file", params={"key": "models/m/file"}).headers["content-length"] == str(len(data))


def test_any_range_gives_the_bytes_it_names_never_compressed(dock):
    dock.put("text", TEXT)
    dock.put("noise", NOISE[:3 * MIB])
    chosen = random.Random(2)
    for key, data in (("text", TEXT), ("noise", NOISE[:3 * MIB])):
        size = len(data)
        for _ in range(40):
            first = chosen.randrange(size)
            last = min(first + chosen.choice((0, 1, 1000, MIB, 3 * MIB)), size + 10)
            for asked, wanted in ((f"bytes={first}-{last}", data[first:last + 1]), (f"bytes={first}-", data[first:]),
                                  (f"bytes=-{size - first}", data[first:]))[:1 if chosen.random() < 0.8 else 3]:
                answer = dock.get(key, Range=asked, **{"Accept-Encoding": "zstd"})
                assert answer.status_code == 206 and "content-encoding" not in answer.headers
                assert answer.content == wanted
                start = size - len(wanted) if asked.startswith("bytes=-") else first
                assert answer.headers["content-range"] == f"bytes {start}-{start + len(wanted) - 1}/{size}"
    assert dock.get("text", Range=f"bytes=-{2 * len(TEXT)}").content == TEXT
    past = dock.get("text", Range=f"bytes={len(TEXT)}-")
    assert past.status_code == 416 and past.headers["content-range"] == f"bytes */{len(TEXT)}"
    for bad in ("bytes=5-2", "bytes=0-1,3-4", "lines=0-1", "bytes=-"):
        assert code(dock.get("text", Range=bad)) == "invalid"


def test_a_file_replaced_is_the_new_one_whether_or_not_it_shrinks(dock):
    for data in (b"a line\n" * 1000, os.urandom(500), b"another line\n" * 1000):
        dock.put("k/file", data)
        assert dock.get("k/file").content == data and dock.get("k/file", Range="bytes=0-9").content == data[:10]
        [listed] = dock.anyone.get("/v1/files", params={"prefix": "k/"}).json()["files"]
        assert listed["key"] == "k/file"
        dock.restart()
    assert dock.client.delete("/v1/file", params={"key": "k/file"}).status_code == 204
    assert dock.client.delete("/v1/file", params={"key": "k/file"}).status_code == 204  # absent: nothing to do
    assert code(dock.get("k/file")) == "not_found"
    assert dock.anyone.get("/v1/folders", params={"prefix": "k/"}).json() == []


def test_every_key_is_listed_once_in_order_page_after_page(dock):
    chosen, parts = random.Random(3), ("a", "a-b", "a.json", "b", "B", "_", "a.b")
    keys = {"/".join([*chosen.choices(parts, k=chosen.randint(0, 2)), chosen.choice((*parts, "a.zst"))])
            for _ in range(60)}
    for key in keys:
        assert dock.put(key, b"a line\n" * 100).status_code == 200, key  # compressed, so a name can also be a folder
    for prefix in ("", "a", "a/", "a.", "a-b/a", "none", "a.zst"):
        for limit in (1, 7, 1000):
            listed, after = [], {}
            while True:
                page = dock.anyone.get("/v1/files", params={"prefix": prefix, "limit": limit, **after}).json()
                assert len(page["files"]) <= limit
                listed += [file["key"] for file in page["files"]]
                if page["after"] is None:
                    break
                after = {"after": page["after"]}
            assert listed == sorted(key for key in keys if key.startswith(prefix))
    folders = dock.anyone.get("/v1/folders", params={"prefix": "a/"}).json()
    assert folders == sorted({key.split("/")[1] for key in keys if key.startswith("a/") and key.count("/") == 2})


def test_an_upload_that_does_not_match_its_sha256_changes_nothing(dock):
    dock.put("file", b"first")
    refused = dock.put("file", b"second", sha256=sha(b"third"))
    assert refused.status_code == 422 and dock.get("file").content == b"first"
    assert not list(dock.folder.iterdir())  # nothing is left of it


def half_an_upload(served, token, key, data):
    """An upload whose client stops in the middle."""
    host, port = served.url.removeprefix("http://").split(":")
    link = socket.create_connection((host, int(port)))
    link.sendall(f"PUT /v1/file?key={key} HTTP/1.1\r\nHost: {host}\r\nAuthorization: Bearer {token}\r\n"
                 f"Content-Length: {len(data)}\r\n\r\n".encode() + data[:len(data) // 2])
    return link


def test_an_upload_its_client_cuts_changes_nothing(dock, token):
    dock.put("file", b"first")
    half_an_upload(dock, token, "file", NOISE).close()
    dock.stop()  # ends once the request has
    assert not list(dock.folder.iterdir())
    dock.start()
    assert dock.get("file").content == b"first"


def test_an_upload_the_store_refuses_changes_nothing(dock, monkeypatch):
    dock.put("file", b"first")
    if isinstance(dock.kind, Bucket):
        real = dock.kind.client.upload_part

        def refused(**request):
            if request["PartNumber"] == 2:
                raise ConnectionError("the link dropped")
            return real(**request)
        monkeypatch.setattr(dock.kind.client, "upload_part", refused)
    else:
        def full(*_):
            raise OSError(28, "No space left on device")
        monkeypatch.setattr("dock.kinds.os.replace", full)
        monkeypatch.setattr("dock.kinds.atomic_copy", full)
    answer = dock.put("file", NOISE)
    assert code(answer) == "unavailable" and "No space" not in answer.text and "link" not in answer.text
    monkeypatch.undo()
    assert dock.get("file").content == b"first" and not list(dock.folder.iterdir())
    if isinstance(dock.kind, Bucket):
        assert "Uploads" not in dock.kind.client.list_multipart_uploads(Bucket="wic-test")
    assert dock.put("file", NOISE).status_code == 200 and dock.get("file").content == NOISE


def test_an_upload_the_service_dies_in_changes_nothing(program, token):
    import httpx

    writer = {"Authorization": f"Bearer {token}"}
    url = program.start().url
    assert httpx.put(f"{url}/v1/file?key=file", content=b"first", headers=writer).status_code == 200
    with half_an_upload(program, token, "file", NOISE):
        incoming = program.folder / "dock" / ".local" / "incoming"
        while not sum(path.stat().st_size for path in incoming.iterdir()):
            pass  # until some of it reached the service's own folder
        program.kill()
    url = program.start().url
    assert httpx.get(f"{url}/v1/file?key=file").content == b"first" and not list(incoming.iterdir())
    assert httpx.put(f"{url}/v1/file?key=file", content=NOISE, headers=writer).json()["sha256"] == sha(NOISE)


def test_readers_and_writers_of_one_key_only_ever_see_whole_files(dock):
    versions = [bytes([65 + i]) * 3_000_000 if i % 2 else random.Random(i).randbytes(1_500_000) for i in range(4)]
    known, wrong, done = {sha(data) for data in versions}, [], threading.Event()
    dock.put("file", versions[0])

    def write(data):
        for _ in range(4):
            if (answer := dock.put("file", data)).status_code != 200:
                wrong.append(answer.text)

    def read():
        while not done.is_set():
            try:
                answer = dock.get("file", **{"Accept-Encoding": "identity"})
            except Exception:  # replaced under a reader that had its first bytes: the answer is cut, never mixed
                continue
            if answer.status_code != 503 and sha(answer.content) not in known:
                wrong.append((answer.status_code, answer.content[:200]))

    readers = [threading.Thread(target=read) for _ in range(2)]
    writers = [threading.Thread(target=write, args=(data,)) for data in versions]
    for thread in readers + writers:
        thread.start()
    for thread in writers:
        thread.join(60)
    done.set()
    for thread in readers:
        thread.join(60)
    assert not wrong
    assert len(dock.anyone.get("/v1/files", params={"prefix": ""}).json()["files"]) == 1


def test_a_damaged_file_is_refused(dock):
    dock.put("file", TEXT)
    data = bytearray(dock.kind.read("file.zst")[0])
    data[:4] = b"none"  # what zstd knows a frame by
    dock.kind.write("file.zst", bytes(data))
    assert code(dock.get("file", **{"Accept-Encoding": "identity"})) == "corrupt"
    dock.client.put("/v1/record", params={"key": "record"}, json={"id": "one"})
    dock.kind.write("record", dock.kind.read("record")[0].replace(b"one", b"two"))
    assert code(dock.anyone.get("/v1/record", params={"key": "record"})) == "corrupt"
    dock.client.put("/v1/results/s/f", content=b"what it gave")
    dock.kind.write("cache/s/f", dock.kind.read("cache/s/f")[0].replace(b"what", b"that"))
    assert code(dock.anyone.get("/v1/results/s/f")) == "corrupt"


def test_a_record_holds_the_check_of_its_other_fields(dock):
    record = {"id": "é", "parts": [1, 2.5, None], "check": "whatever its writer says"}
    stored = dock.client.put("/v1/record", params={"key": "r/record.json"}, json=record).json()
    fields = {name: value for name, value in record.items() if name != "check"}
    written = json.dumps(fields, ensure_ascii=False, sort_keys=True, indent=1).encode()  # the bytes dock.api hashes
    assert stored == fields | {"check": sha(written)}
    assert dock.anyone.get("/v1/record", params={"key": "r/record.json"}).json() == stored
    for body in (b"not json", b'{"a": NaN}', b'{"a": 1e999}', b"[" * 100_000):
        assert code(dock.client.put("/v1/record", params={"key": "r"}, content=body)) == "invalid"


def test_a_result_says_what_made_it(dock):
    for made_by in ({}, {"made_by": "the-commit"}):
        stored = dock.client.put("/v1/results/builds/abc", params=made_by, content=TEXT).json()
        assert stored == {"key": "cache/builds/abc", "sha256": sha(TEXT), "bytes": len(TEXT)}
        for encoding in ("identity", "zstd"):
            answer = dock.anyone.get("/v1/results/builds/abc", headers={"Accept-Encoding": encoding})
            content = answer.content if answer.content == TEXT else zstd.decompress(answer.content)
            assert content == TEXT and answer.headers.get("made-by") == made_by.get("made_by")


def test_what_dock_api_wrote_is_read_through_the_service_and_the_reverse(program, token):
    import httpx

    held = (program.folder / "dock").as_uri()
    api.put(held, "corpora/c/text", TEXT)
    api.put(held, "corpora/c/noise", NOISE[:1000])
    api.put(held, "corpora/c/tar.zst", NOISE[1000:2000])  # its own name ends as a compressed file's does
    record = api.put_json(held, "corpora/c/corpus.json", {"id": "c"})
    api.put_result(held, "builds", "abc", b"what it gave", made_by="the-commit")
    content = api.put_content(held, b"content" * 999)
    url = program.start().url
    writer = httpx.Client(base_url=url, headers={"Authorization": f"Bearer {token}"})
    for key, data in (("corpora/c/text", TEXT), ("corpora/c/noise", NOISE[:1000]),
                      ("corpora/c/tar.zst", NOISE[1000:2000]), (content["key"], b"content" * 999)):
        assert writer.get("/v1/file", params={"key": key}).content == data
    assert writer.get("/v1/record", params={"key": "corpora/c/corpus.json"}).json() == record
    result = writer.get("/v1/results/builds/abc")
    assert (result.content, result.headers["made-by"]) == (b"what it gave", "the-commit")

    assert writer.put("/v1/file", params={"key": "corpora/c/tar.zst"}, content=b"new").status_code == 200
    assert writer.get("/v1/file", params={"key": "corpora/c/tar.zst"}).content == b"new"
    writer.delete("/v1/file", params={"key": "corpora/c/tar.zst"})
    assert writer.get("/v1/file", params={"key": "corpora/c/tar.zst"}).status_code == 404
    writer.put("/v1/file", params={"key": "models/m/w"}, content=TEXT)
    assert api.fetch(held, "models/m/w", sha(TEXT)) == TEXT
