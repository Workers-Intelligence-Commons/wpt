"""The dock's service as its callers meet it: over HTTP, on a free port, over a folder or a bucket."""

import contextlib
import hashlib
import os
import re
import socket
import subprocess
import sys
import threading
import time

import boto3
import httpx
import pytest
import uvicorn
from moto import mock_aws

from dock.kinds import Bucket, Folder
from dock.service import Service
from dock.store import Store

TOKEN = "a-token-of-the-tests"


class Served:
    """The service in this process, over the files of one kind. client asks
    it with a token, anyone without."""

    def __init__(self, kind, folder):
        self.kind, self.folder, self.server = kind, folder, None
        self.start()

    def start(self):
        self.store = Store(self.kind, self.folder)
        self.store.open()
        listening = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{listening.getsockname()[1]}"
        app = Service(self.store, {hashlib.sha256(TOKEN.encode()).hexdigest(): "tests"}).app
        self.server = uvicorn.Server(uvicorn.Config(app, log_config=None, access_log=False, http="httptools",
                                                    lifespan="off", timeout_graceful_shutdown=5))
        self.thread = threading.Thread(target=self.server.run, kwargs={"sockets": [listening]})
        self.thread.start()
        self.anyone = httpx.Client(base_url=self.url, timeout=60)
        self.client = httpx.Client(base_url=self.url, timeout=60, headers={"Authorization": f"Bearer {TOKEN}"})

    def stop(self):
        self.anyone.close()
        self.client.close()
        self.server.should_exit = True
        self.thread.join(30)
        self.store.close()

    def restart(self):
        """What the service knew is gone: only what its files say is left."""
        self.stop()
        self.start()

    def put(self, key, data, **query):
        return self.client.put("/v1/file", params={"key": key, **query}, content=data)

    def get(self, key, **headers):
        return self.anyone.get("/v1/file", params={"key": key}, headers=headers)


@pytest.fixture
def bucket(monkeypatch):
    """A client of an S3 that answers inside this process, and holds one bucket, wic-test."""
    for name, value in {"AWS_ACCESS_KEY_ID": "test", "AWS_SECRET_ACCESS_KEY": "test",
                        "AWS_DEFAULT_REGION": "us-east-1"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("AWS_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    with mock_aws():
        client = boto3.client("s3")
        client.create_bucket(Bucket="wic-test")
        yield client


@pytest.fixture(params=["folder", "bucket"])
def dock(request, tmp_path):
    if request.param == "folder":
        (tmp_path / "dock").mkdir()
        kind = Folder(tmp_path / "dock")
    else:
        kind = Bucket(request.getfixturevalue("bucket"), "wic-test", "some/prefix", part=5 << 20)  # S3's smallest part
    served = Served(kind, tmp_path / "incoming")
    yield served
    served.stop()


class Program:
    """`dock serve` as a program of its own, over tmp_path/dock."""

    def __init__(self, folder):
        self.folder, self.process = folder, None
        (folder / "dock").mkdir(exist_ok=True)
        (folder / "tokens").write_text(f"tests {hashlib.sha256(TOKEN.encode()).hexdigest()}\n", encoding="utf-8")
        self.log = folder / "serve.log"

    def settings(self, **more):
        kept = {name: value for name, value in os.environ.items() if not name.startswith("DOCK")}
        return {**kept, "DOCK_STORE": (self.folder / "dock").as_uri(), "DOCK_TOKENS": str(self.folder / "tokens"),
                **more}

    def start(self, port=0):
        before = self.log.stat().st_size if self.log.exists() else 0
        with open(self.log, "ab") as log:
            self.process = subprocess.Popen([sys.executable, "-c", "from dock_app import entry; entry()", "serve",
                                             "--port", str(port)], stderr=log, cwd=self.folder, env=self.settings())
        limit = time.monotonic() + 60
        while not (found := re.search(rb"listens on (http://\S+)", self.log.read_bytes()[before:])):
            assert self.process.poll() is None and time.monotonic() < limit, self.log.read_text()
            time.sleep(0.02)
        self.url = found[1].decode()
        return self

    def kill(self):
        self.process.kill()
        self.process.wait(30)


@pytest.fixture
def program(tmp_path):
    program = Program(tmp_path)
    yield program
    if program.process is not None:
        with contextlib.suppress(ProcessLookupError):
            program.process.kill()
        program.process.wait(30)


@pytest.fixture
def token():
    return TOKEN
