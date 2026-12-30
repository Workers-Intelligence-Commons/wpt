"""A service whose every answer the test chooses, for what a real one gives
only rarely: a busy moment, another version, a limit.

    serving(answers)               the address of a service that answers (status, headers, body) =
                                   answers(method, path), for the with block
    healthy(version, state)        its answer to GET /v1/health
    problem(status, code, ...)     an error, as the services describe theirs"""

import contextlib
import http.server
import json
import threading


@contextlib.contextmanager
def serving(answers):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def answered(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            status, headers, body = answers(self.command, self.path)
            self.send_response(status)
            for name, value in {**headers, "Content-Length": str(len(body))}.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body if self.command != "HEAD" else b"")

        do_GET = do_PUT = do_POST = do_HEAD = answered

        def log_message(self, *_):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def healthy(version: str | None = "0.1.0", state: dict | None = None):
    headers = {} if version is None else {"Service-Version": version}
    return (204, headers, b"") if state is None else (200, headers, json.dumps(state).encode())


def problem(status: int, code: str, **headers):
    return status, headers, json.dumps({"code": code, "detail": "said by the test"}).encode()
