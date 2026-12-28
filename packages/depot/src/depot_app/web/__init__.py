"""depot serve [--host H] [--port N]: build the interface if needed, then
serve the depot DEPOT names on http://H:N/ until Ctrl+C: its web app, and the
routes other services ask (depot_app.v1).

The web server is the second controller of `depot`, beside its
subcommands:

    server.py   serves the built interface, the routes and their OpenAPI
                description (/api/openapi.json)
    ui.py       builds the interface (ui/ of the package) with Bun when its
                sources are newer than the last build
    routes.py   the routes, one per operation of the subcommands it serves
    readers.py  the processes that run a person's SQL, under a time limit
                and a memory cap
    queue.py    the routes over the jobs' queue
    snapshots.py  the routes over snapshots, and the job operations they
                queue
    translations.py  the language pairs and model files behind the
                Texts page's translation, fetched from Mozilla

A page is one TypeScript file in ui/src/pages/, over the routes.
"""

from depot.errors import DepotError
from depot.lines import ERROR, WARNING, say

from ..jobs import Jobs
from ..shared import opened, public_url
from ..v1.workers import Workers
from . import ui
from .routes import STATUSES, routes
from .server import make_server


def serve(port: int, host: str = "127.0.0.1") -> int:
    """Serve, and run the queued jobs (depot_app.jobs), until Ctrl+C: exit
    code 0, or 1 when the server cannot start (no depot, the port taken).
    Without the interface (no Bun, a failed build), it says why and serves
    every route but the pages, which no other service needs."""
    try:
        depot = opened()
        public_url()  # BadDepotSetting before the server starts
        try:
            static = ui.built()
        except ui.UiBuildFailed as error:
            say(f"depot serve: the pages are not served: {error}", WARNING)
            static = None
        jobs, workers = Jobs(depot.address, STATUSES), Workers(depot.address)
        server = make_server(routes(depot, jobs), static, port, host, workers)
    except (DepotError, OSError) as error:
        say(f"depot serve: {type(error).__name__}: {error}", ERROR)
        return 1
    shown = f"[{host}]" if ":" in host else host
    say(f"depot serve: {depot.address} on http://{shown}:{server.server_address[1]}/ (Ctrl+C stops it)")
    workers.start()
    jobs.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        jobs.stop()
        workers.stop()
        server.server_close()
    return 0
