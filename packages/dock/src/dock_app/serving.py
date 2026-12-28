"""The dock's service as a program: its settings, its socket and its end."""

import logging
import socket

import uvicorn

from dock.errors import DockSettingError
from dock.opening import open_store
from dock.service import Service
from dock.settings import setting
from dock.tokens import read_tokens

TOKENS = "DOCK_TOKENS"
LAST = 30  # seconds the requests under way have to end once the service is asked to stop


def serve(host, port):
    """Answer until the program is asked to stop."""
    path = setting(TOKENS)
    if path is None:
        raise DockSettingError(f"{TOKENS} is not set: it names the file of who may write, one a line, a name then the "
                               f"sha256 of its token")
    tokens = read_tokens(path)
    store = open_store()
    try:
        listening = socket.create_server((host, port), family=socket.AF_INET6 if ":" in host else socket.AF_INET,
                                         backlog=2048)
        shown = f"[{host}]" if ":" in host else host
        logging.info("the dock listens on http://%s:%d", shown, listening.getsockname()[1])
        uvicorn.Server(uvicorn.Config(Service(store, tokens).app, log_config=None, access_log=False, http="httptools",
                                      lifespan="off", timeout_graceful_shutdown=LAST)).run(sockets=[listening])
    except KeyboardInterrupt:
        pass  # asked to stop from its terminal, and stopped
    finally:
        store.close()
