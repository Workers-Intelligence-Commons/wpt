"""freight: the freight's command line (docs/api/freight.md). It has no web
page.

    freight serve [--host H] [--port N]   run the service: answer its callers and run its queue, until stopped
    freight sandbox                 run a probe in the sandbox the code of a request runs in, on this machine, and
                                    say whether it is confined (no network, no home folder)

These ask the service at FREIGHT:

    freight request FILE [--wait]   ask for the work of the request in the JSON file FILE and print its job; with
                                    --wait, wait until the job ends and print its delivery note
    freight jobs                    every job queued or running, then the latest that ended
    freight job ID [--follow]       one job's state; --follow prints it again as it changes, until it ends
    freight cancel ID               cancel a queued or running job
    freight deliveries              every delivery note on the dock, the last made first
    freight delivery KEY            one delivery's note
    freight reads KEY               one delivery's read log, an entry a line
    freight check                   apply the erasures carried out since the last check: delete the files of
                                    each delivery that read the content of a text one reached, and note it there
                                    (the service checks the same before every job)

Settings (environment or .env). To call: FREIGHT, the service's address, and
FREIGHT_TOKEN. To serve: FREIGHT_HOME, the freight's own folder;
FREIGHT_TOKENS, the file of its callers' tokens; DEPOT and DOCK, the
addresses of the depot it reads and of the dock it delivers on; DOCK_TOKEN;
and those docs/api/freight.md gives a default ("Settings"). Exit codes: 1
refused or failed, 2 a wrong command line.
"""

import argparse
import json
import signal
import sys
import threading
import time
import traceback
from urllib.parse import quote

from freight.lines import ERROR, say
from freight.settings import PORTS

FOLLOW = 1.0  # seconds between two looks at a job followed
OPEN = ("queued", "running")


def _print(value):
    print(json.dumps(value, indent=2, ensure_ascii=False))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="freight", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    served = commands.add_parser("serve", help="run the service")
    served.add_argument("--host", default="127.0.0.1", help="the address to listen on (this machine alone by default)")
    served.add_argument("--port", type=int, default=PORTS["FREIGHT"], help="the port, 0 for any free one")
    commands.add_parser("sandbox", help="check the sandbox the code of a request runs in")
    asked = commands.add_parser("request", help="ask for work")
    asked.add_argument("file")
    asked.add_argument("--wait", action="store_true")
    commands.add_parser("jobs", help="every job")
    one = commands.add_parser("job", help="one job's state")
    one.add_argument("id")
    one.add_argument("--follow", action="store_true")
    commands.add_parser("cancel", help="cancel a job").add_argument("id")
    commands.add_parser("deliveries", help="every delivery note")
    commands.add_parser("delivery", help="one delivery's note").add_argument("key")
    commands.add_parser("reads", help="one delivery's read log").add_argument("key")
    commands.add_parser("check", help="apply the erasures carried out since the last check")
    return parser


def serve(host: str, port: int) -> int:
    """Run the service until it is stopped: 0; 1 when its queue could no longer run."""
    from freight.runner import Runner
    from freight.service import Service
    from freight.settings import Settings, needed

    from .server import serve as listening
    from .tokens import Tokens

    settings = Settings.read()
    server = listening(Service(settings), Tokens(needed("FREIGHT_TOKENS")), host, port)
    runner, stop, broken = Runner(settings), threading.Event(), []

    def run():
        try:
            runner.run(stop)
        except Exception:  # noqa: BLE001 a service that no longer runs its queue ends, so whatever runs it sees it
            say(traceback.format_exc(), ERROR)
            broken.append(True)
            server.shutdown()

    def interrupted(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    running = threading.Thread(target=run, name="runner")
    running.start()
    try:
        say(f"listening on http://{host}:{server.server_port}")
        server.serve_forever()
    except KeyboardInterrupt:
        say("stopping; a job that runs resumes when the freight starts again")
    finally:
        stop.set()
        running.join()
        server.server_close()
    return 1 if broken else 0


def _ended(freight, job: dict) -> dict:
    while job["state"] in OPEN:
        job = freight.call("GET", f"/v1/jobs/{job['id']}", wait=60)
    return job


def _ask(args) -> int:
    from .caller import Freight

    freight = Freight()
    if args.command == "request":
        with open(args.file, encoding="utf-8") as held:
            job = freight.call("POST", "/v1/jobs", json.load(held))
        if args.wait:
            print(f"job {job['id']}: {job['state']}", file=sys.stderr)
            job = _ended(freight, job)
        _print(job["answer"] if args.wait and job["state"] == "done" else job)
        return 0 if job["state"] in (*OPEN, "done") else 1
    if args.command == "jobs":
        _print(freight.call("GET", "/v1/jobs"))
    elif args.command == "job":
        path = f"/v1/jobs/{quote(args.id, safe='')}"
        job = freight.call("GET", path)
        _print(job)
        while args.follow and job["state"] in OPEN:
            time.sleep(FOLLOW)
            now = freight.call("GET", path)
            if now != job:
                _print(now)
            job = now
    elif args.command == "cancel":
        _print(freight.call("POST", f"/v1/jobs/{quote(args.id, safe='')}/cancel"))
    elif args.command == "deliveries":
        _print(list(freight.pages("/v1/deliveries", "deliveries")))
    elif args.command == "delivery":
        _print(freight.call("GET", f"/v1/deliveries/{quote(args.key, safe='')}"))
    elif args.command == "reads":
        for one in freight.pages(f"/v1/deliveries/{quote(args.key, safe='')}/reads", "reads"):
            print(json.dumps(one, ensure_ascii=False))
    elif args.command == "check":
        _print(freight.call("POST", "/v1/erasure-checks"))
    return 0


def main(argv=None) -> int:
    args = _parser().parse_args(sys.argv[1:] if argv is None else argv)
    try:
        if args.command == "serve":
            return serve(args.host, args.port)
        if args.command == "sandbox":
            from freight import sandbox

            say(f"the sandbox runs code: {sandbox.check(sandbox.configured())}")
            return 0
        return _ask(args)
    except KeyboardInterrupt:
        return 1
    except Exception as error:  # noqa: BLE001 a refusal's reason, said once
        say(f"freight {args.command}: {type(error).__name__}: {error}", ERROR)
        return 1


def entry():
    sys.exit(main())
