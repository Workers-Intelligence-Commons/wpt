"""The dock command: find, fetch and put, asked of the service DOCK names."""

import hashlib
import io
import json
import sys

import pytest

from dock_app import main


@pytest.fixture
def asked(dock, tmp_path, monkeypatch, token):
    monkeypatch.chdir(tmp_path)  # no .env of the checkout is read
    monkeypatch.setenv("DOCK", dock.url)
    monkeypatch.setenv("DOCK_TOKEN", token)
    return tmp_path


def test_a_file_put_is_found_and_fetched_back_checked(asked, capsys, monkeypatch):
    data = b"the fox " * 1_000_000
    (asked / "fox.txt").write_bytes(data)
    assert main(["put", "deliveries/k/files/fox.txt", str(asked / "fox.txt")]) == 0
    stored = json.loads(capsys.readouterr().out)
    assert stored == {"key": "deliveries/k/files/fox.txt", "sha256": hashlib.sha256(data).hexdigest(),
                      "bytes": len(data)}

    assert main(["find", "deliveries/k/"]) == 0
    [found] = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert found["key"] == "deliveries/k/files/fox.txt" and found["bytes"] > 0

    assert main(["fetch", "deliveries/k/files/fox.txt", "--sha256", stored["sha256"], "--out",
                 str(asked / "back.txt")]) == 0
    assert (asked / "back.txt").read_bytes() == data
    for checked in ([], ["--sha256", stored["sha256"]]):
        with monkeypatch.context() as patched:
            out = io.TextIOWrapper(io.BytesIO())
            patched.setattr(sys, "stdout", out)
            assert main(["fetch", "deliveries/k/files/fox.txt", *checked]) == 0
            assert out.buffer.getvalue() == data


def test_a_fetch_refuses_a_missing_file_a_wrong_sha256_and_an_existing_out_file(asked, capsys):
    (asked / "a.txt").write_bytes(b"a")
    assert main(["put", "a", str(asked / "a.txt")]) == 0
    assert main(["fetch", "nothing-here"]) == 1
    assert "not_found" in capsys.readouterr().err
    assert main(["fetch", "a", "--sha256", "0" * 64, "--out", str(asked / "b.txt")]) == 1
    assert not (asked / "b.txt").exists() and capsys.readouterr().out == ""
    assert main(["fetch", "a", "--out", str(asked / "a.txt")]) == 1
    assert (asked / "a.txt").read_bytes() == b"a"


def test_a_file_that_does_not_fit_in_one_page_of_the_list_is_found(asked, dock, capsys, monkeypatch):
    for n in range(5):
        dock.put(f"k/{n}", b"x")
    real = dock.store.page
    monkeypatch.setattr(dock.store, "page", lambda prefix, after, limit: real(prefix, after, 2))
    assert main(["find", "k/"]) == 0
    assert [json.loads(line)["key"] for line in capsys.readouterr().out.splitlines()] == [f"k/{n}" for n in range(5)]


def test_the_command_says_what_to_set(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DOCK", raising=False)
    monkeypatch.delenv("DOCK_TOKEN", raising=False)
    assert main(["find", ""]) == 1
    assert "DOCK is not set" in capsys.readouterr().err
    for old in ("file:///home/me/dock", "s3://bucket/prefix", "/home/me/dock"):
        monkeypatch.setenv("DOCK", old)
        assert main(["find", ""]) == 1
        said = capsys.readouterr().err
        assert "http://" in said and "DOCK_STORE" in said
    monkeypatch.setenv("DOCK", "http://127.0.0.1:9")
    (tmp_path / "a").write_bytes(b"a")
    assert main(["put", "a", "a"]) == 1
    assert "DOCK_TOKEN is not set" in capsys.readouterr().err
    monkeypatch.setenv("DOCK_TOKEN", "sécret-token\n")
    assert main(["put", "a", "a"]) == 1
    said = capsys.readouterr().err
    assert "DOCK_TOKEN" in said and "cret" not in said
