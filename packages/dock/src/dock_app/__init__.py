"""dock: the dock's command line. `dock serve` runs the service; the others ask
it, at the address DOCK gives.

    dock serve [--host H] [--port P]
                                   the service, on the store DOCK_STORE names, for the callers DOCK_TOKENS lists
    dock find PREFIX               every file whose key starts with PREFIX, one JSON line each: {key, bytes},
                                   bytes what it takes on the dock
    dock fetch KEY [--sha256 S] [--out FILE]
                                   the file's bytes, on standard output or into FILE, which must not
                                   exist; checked against S when it is given
    dock put KEY FILE              FILE's bytes stored under KEY, replacing any earlier file; prints
                                   {key, sha256, bytes}. Needs DOCK_TOKEN

Settings are read from the environment, else from .env in the working folder.
Exit codes: 1 refused or failed, 2 a wrong command line.
"""

import argparse
import json
import logging
import sys
import time

from dock.errors import DockError


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="dock", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    serving = commands.add_parser("serve", help="run the service")
    serving.add_argument("--host", default="127.0.0.1", help="the address it listens on (default: this machine alone)")
    serving.add_argument("--port", type=int, default=8001, help="0 for a free one (default: 8001)")
    finding = commands.add_parser("find", help="every file whose key starts with a prefix")
    finding.add_argument("prefix")
    fetching = commands.add_parser("fetch", help="a file's bytes")
    fetching.add_argument("key")
    fetching.add_argument("--sha256")
    fetching.add_argument("--out", help="a new file to write them into (default: standard output)")
    putting = commands.add_parser("put", help="a file stored under a key")
    putting.add_argument("key")
    putting.add_argument("file")
    args = parser.parse_args(argv)

    lines = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    lines.converter = time.gmtime
    handler = logging.StreamHandler()
    handler.setFormatter(lines)
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        if args.command == "serve":
            from .serving import serve
            serve(args.host, args.port)
            return 0
        from . import asking
        with asking.Dock() as dock:
            if args.command == "find":
                for found in dock.find(args.prefix):
                    print(json.dumps(found))
            elif args.command == "fetch":
                dock.fetch(args.key, args.sha256, args.out)
            else:
                print(json.dumps(dock.put(args.key, args.file)))
    except (DockError, OSError) as error:
        logging.error("dock %s: %s: %s", args.command, type(error).__name__, error)
        return 1
    return 0


def entry():
    sys.exit(main())
