"""A stand-in for the dock: what the depot asks of it, answered from
memory over HTTP on a free port. It checks each request and each answer
against the copy of the dock's description the package keeps, and keeps
what was apart in `apart`. It says nothing of the real dock: how it
stores, how long it takes, how it fails on its own."""

import hashlib
import json
import threading
from compression import zstd
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import depot_app
from described import Apart, Description

DESCRIBED = Description(Path(depot_app.__file__).with_name("dock.openapi.yaml"))
TOKEN = "a-token-of-the-tests"


class StandInDock:
    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.records: dict[str, dict] = {}
        self.contents: dict[str, bytes] = {}
        self.asked: list[str] = []  # the operation of each request, in order
        self.apart: list[str] = []
        self.cut = False  # whether the bytes of a file are cut short
        dock = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _any(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                try:
                    operation, given = DESCRIBED.check_request(self.command, self.path, self.headers, body)
                    dock.asked.append(operation.id)
                    if operation.described.get("security") != [] and (
                            self.headers.get("Authorization") != f"Bearer {TOKEN}"):
                        status, kind, answer = problem("unauthorized", "writing needs a token")
                    else:
                        status, kind, answer = getattr(dock, operation.id)(given, body)
                    DESCRIBED.check_answer(operation, status, {"Content-Type": kind},
                                           b"" if self.command == "HEAD" else answer)
                except Apart as error:
                    dock.apart.append(str(error))
                    status, kind, answer = problem("invalid", str(error))
                self.send_response(status)
                if kind:
                    self.send_header("Content-Type", kind)
                if kind == "application/octet-stream" and "zstd" in self.headers.get("Accept-Encoding", ""):
                    answer = zstd.compress(answer)
                    self.send_header("Content-Encoding", "zstd")
                self.send_header("Content-Length", str(len(answer)))
                self.end_headers()
                if self.command != "HEAD":
                    cut = dock.cut and kind == "application/octet-stream"
                    self.wfile.write(answer[:len(answer) // 2] if cut else answer)
                    self.close_connection = self.close_connection or cut

            do_GET = do_PUT = do_HEAD = _any

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()

    # one method for each operation the depot asks, named as the description names it

    def listFolders(self, given, body):
        under = {key[len(given["prefix"]):].split("/")[0] for key in (*self.files, *self.records)
                 if key.startswith(given["prefix"]) and "/" in key[len(given["prefix"]):]}
        return answered(sorted(under))

    def getFile(self, given, body):
        return found(self.files.get(given["key"]))

    def putFile(self, given, body):
        return self._stored(self.files, given["key"], given["key"], given.get("sha256"), body)

    def headContent(self, given, body):
        kept = self.contents.get(given["sha256"])
        return (404, None, b"") if kept is None else (200, None, kept)

    def getContent(self, given, body):
        return found(self.contents.get(given["sha256"]))

    def putContent(self, given, body):
        return self._stored(self.contents, given["sha256"], f"contents/{given['sha256']}", given["sha256"], body)

    def getRecord(self, given, body):
        kept = self.records.get(given["key"])
        return problem("not_found", "no such record") if kept is None else answered(kept)

    def putRecord(self, given, body):
        kept = json.loads(body)
        self.records[given["key"]] = {**kept, "check": hashlib.sha256(body).hexdigest()}
        return answered(self.records[given["key"]])

    def _stored(self, where, name, key, told, body):
        sha256 = hashlib.sha256(body).hexdigest()
        if told not in (None, sha256):
            return problem("digest_mismatch", "other bytes came")
        where[name] = body
        return answered({"key": key, "sha256": sha256, "bytes": len(body)})


def answered(value):
    return 200, "application/json", json.dumps(value).encode()


def found(kept):
    return problem("not_found", "no such file") if kept is None else (200, "application/octet-stream", kept)


def problem(code, detail):
    status = DESCRIBED.statuses[code]
    return status, "application/problem+json", json.dumps({"status": status, "code": code, "detail": detail}).encode()
