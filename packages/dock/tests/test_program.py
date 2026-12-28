"""`dock serve`: what it needs to start, who may write, and what it never says."""

import hashlib
import signal
import subprocess
import sys

import httpx
import pytest

from dock.errors import DockSettingError
from dock.tokens import read_tokens

SERVE = [sys.executable, "-c", "from dock_app import entry; entry()", "serve", "--port", "0"]


def refusal(program, **settings):
    ended = subprocess.run(SERVE, capture_output=True, text=True, timeout=60, cwd=program.folder,
                           env=program.settings(**settings))
    assert ended.returncode == 1, ended.stderr
    return ended.stderr


@pytest.mark.parametrize("settings, says", [
    ({"DOCK_STORE": ""}, "DOCK_STORE is not set"),
    ({"DOCK_STORE": "/a/path"}, "DOCK_STORE is file:///path or s3://bucket/prefix"),
    ({"DOCK_STORE": "file:///nowhere/at/all"}, "does not exist"),
    ({"DOCK_STORE": "s3://bucket/p", "DOCK_ACCESS_KEY_ID": "of-the-old-name"},
     "DOCK_STORE_ACCESS_KEY_ID and DOCK_STORE_SECRET_ACCESS_KEY"),
    ({"DOCK_TOKENS": ""}, "DOCK_TOKENS is not set"),
    ({"DOCK_TOKENS": "/nowhere/tokens"}, "cannot be read"),
], ids=["no store", "a path", "no folder", "no keys", "no tokens", "no tokens file"])
def test_it_says_what_it_needs_to_start(program, settings, says):
    assert says in refusal(program, **settings)


def test_a_store_is_served_by_one_service_at_a_time_and_a_dead_one_leaves_it(program):
    program.start()
    assert "another dock service" in refusal(program)
    program.kill()
    program.start()


@pytest.mark.parametrize("stop", [signal.SIGTERM, signal.SIGINT])
def test_it_stops_when_asked(program, stop):
    program.start().process.send_signal(stop)
    program.process.wait(30)
    assert "Traceback" not in program.log.read_text()


def test_it_answers_unavailable_once_its_folder_is_gone(program):
    url = program.start().url
    assert httpx.get(f"{url}/v1/health").status_code == 204
    (program.folder / "dock").rename(program.folder / "gone")
    for path in ("/v1/health", "/v1/files?prefix=", "/v1/runs", "/v1/file?key=a"):
        answer = httpx.get(url + path)
        assert (answer.status_code, answer.json()["code"]) == (503, "unavailable")


def test_only_a_known_token_writes_and_none_is_ever_said(program, token):
    url = program.start().url
    for sent in (None, "Bearer", "Bearer not-a-token", f"Basic {token}", f"Bearer {token}x",
                 f"Bearer {hashlib.sha256(token.encode()).hexdigest()}"):
        answer = httpx.put(f"{url}/v1/file?key=a", content=b"data", headers={"Authorization": sent} if sent else {})
        assert answer.status_code == 401 and answer.headers["www-authenticate"] == "Bearer"
    assert httpx.put(f"{url}/v1/file?key=a", content=b"data",
                     headers={"Authorization": f"Bearer {token}"}).status_code == 200
    assert httpx.get(f"{url}/v1/files?prefix=").json()["files"][0]["key"] == "a"
    said = program.log.read_text()
    assert "tests: PUT /v1/file?key=a" in said and token not in said and "not-a-token" not in said


def test_a_bad_line_of_the_tokens_file_is_named_by_its_number_alone(tmp_path):
    good = hashlib.sha256(b"one").hexdigest()
    file = tmp_path / "tokens"
    file.write_text(f"# who writes\n\nfreight {good}\n", encoding="utf-8")
    assert read_tokens(file) == {good: "freight"}
    for bad in ("wpt the-token-itself", "the-token-itself", f"freight {hashlib.sha256(b'two').hexdigest()}",
                f"wpt {good}"):
        file.write_text(f"freight {good}\n{bad}\n", encoding="utf-8")
        with pytest.raises(DockSettingError, match="line 2") as refused:
            read_tokens(file)
        assert "the-token-itself" not in str(refused.value)
