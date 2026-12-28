"""The contents of a snapshot's texts read by a distant caller: MB/s of
`/v1/contents` with REQUESTS requests at once, each of BATCH bytes of texts,
and the time the web app's own route takes meanwhile, beside MB/s of
IN_PROCESS processes that read the same texts through depot.api. The caller
and the service share this machine. It prints a Markdown report, and writes
it to --out when given.

    uv run python bench/contents.py --texts 80000 --runs 3
"""

import argparse
import http.client
import json
import multiprocessing
import statistics
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

from depot import About, Depot, NewText, api  # noqa: E402
from depot_app.v1.workers import Workers  # noqa: E402
from depot_app.web.server import Route, make_server  # noqa: E402

REQUESTS = 8
BATCH = 8 << 20  # bytes of texts a request asks for
IN_PROCESS = 4
CHARACTERS = 4900  # a text's, on average


def made(folder: Path, texts: int) -> tuple[Depot, str]:
    """A depot of plain texts, and the id of a snapshot of them all."""
    import random
    rng = random.Random(common.SEED)
    words = common.Words(rng)
    depot = Depot.new(str(folder / "depot.sqlite"), About(common.NAME, "Bench Person", "bench@example.org"))
    depot.db.backup_off()
    depot.add_license("CC0-1.0", "Creative Commons Zero v1.0 Universal", "The CC0 text.")
    for first in range(0, texts, common.BATCH):
        depot.add([NewText(text=words.text(rng.randint(200, 2 * CHARACTERS - 200)), licenses=("CC0-1.0",))
                   for _ in range(min(common.BATCH, texts - first))], common.ME)
    depot.decide("admitted", "true", common.ME)
    snapshot = depot.create_snapshot()["id"]
    depot.db.checkpoint()
    return depot, snapshot


def batches(address: str, snapshot: str) -> list[list]:
    """The entries of the listing as the bodies of requests, BATCH bytes of texts each at most."""
    found, held = [[]], 0
    for one in api.listing(address, snapshot):
        if held + one["bytes"] > BATCH and found[-1] or len(found[-1]) == 4096:
            found.append([])
            held = 0
        found[-1].append([one["id"], one["revision"], one["piece"]])
        held += one["bytes"]
    return found


def in_process(address: str, asked: list) -> int:
    return sum(map(len, api.contents(address, asked)))


def asked_over_http(port: int, bodies: list[list], encoding: str) -> tuple[int, float]:
    """(bytes received, seconds) of the bodies asked with REQUESTS connections."""
    waiting = iter([json.dumps({"asked": [{"id": a, "revision": b, "piece": c} for a, b, c in one]}) for one in bodies])
    lock = threading.Lock()

    def caller() -> int:
        connection, read, buffer = http.client.HTTPConnection("127.0.0.1", port, timeout=300), 0, bytearray(1 << 20)
        while True:
            with lock:
                body = next(waiting, None)
            if body is None:
                connection.close()
                return read
            connection.request("POST", "/v1/contents", body, {"Accept-Encoding": encoding})
            answer = connection.getresponse()
            assert answer.status == 200
            while got := answer.readinto(buffer):
                read += got
    start = time.perf_counter()
    with ThreadPoolExecutor(REQUESTS) as pool:
        read = sum(one.result() for one in [pool.submit(caller) for _ in range(REQUESTS)])
    return read, time.perf_counter() - start


class Web:
    """Asks the web app's process a route that reads one row, again and again, and keeps how long each took."""

    def __init__(self, port: int):
        self.port, self.took, self._ended = port, [], threading.Event()
        self._thread = threading.Thread(target=self._ask)

    def _ask(self):
        while not self._ended.wait(0.02):
            start = time.perf_counter()
            connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
            connection.request("GET", "/api/about")
            connection.getresponse().read()
            connection.close()
            self.took.append((time.perf_counter() - start) * 1000)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._ended.set()
        self._thread.join()

    def told(self) -> str:
        if not self.took:
            return "-"
        return f"{statistics.median(self.took):.1f} / {max(self.took):.1f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--texts", type=int, default=80_000)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--root", type=Path, help="the folder to make the depot in (a temporary one by default)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.root, ignore_cleanup_errors=True) as folder:
        depot, snapshot = made(Path(folder), args.texts)
        bodies = batches(depot.address, snapshot)
        total = sum(in_process(depot.address, one) for one in bodies)
        lines = [f"### Contents over HTTP: {args.texts:,} texts, {total / 1e6:,.0f} MB, {len(bodies)} requests",
                 "", common.machine(), "", "| Reader | MB/s of texts, median (each run) | web app, ms, median / worst |",
                 "|---|---|---|"]

        def told(name: str, took: list[float], web: str = "-"):
            rates = [total / one / 1e6 for one in took]
            lines.append(f"| {name} | {statistics.median(rates):,.0f} ({', '.join(f'{one:,.0f}' for one in rates)}) | "
                         f"{web} |")
        with multiprocessing.get_context("spawn").Pool(IN_PROCESS) as pool:
            took = []
            pool.starmap(in_process, [(depot.address, one) for one in bodies], 1)
            for _ in range(args.runs):
                start = time.perf_counter()
                pool.starmap(in_process, [(depot.address, one) for one in bodies], 1)
                took.append(time.perf_counter() - start)
        told(f"depot.api, {IN_PROCESS} processes", took)
        workers = Workers(depot.address)
        about = Route("GET", "/api/about", lambda values, body: (200, {"name": depot.name()}))
        server = make_server([about], None, workers=workers)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]
        try:
            with Web(port) as web:
                time.sleep(1)
            lines.append(f"| the web app alone | - | {web.told()} |")
            for encoding in ("identity", "zstd"):
                asked_over_http(port, bodies, encoding)
                with Web(port) as web:
                    took = [asked_over_http(port, bodies, encoding) for _ in range(args.runs)]
                told(f"/v1/contents, {REQUESTS} at once, {encoding}, {took[-1][0] / 1e6:,.0f} MB sent",
                     [seconds for _, seconds in took], web.told())
        finally:
            server.shutdown()
            server.server_close()
            workers.stop()
            depot.db.close()
    print("\n".join(lines))
    if args.out:
        args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
