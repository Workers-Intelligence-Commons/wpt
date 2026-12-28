"""The settings that name the services, each read from the environment,
else from a `.env` file:

    DOCK, FREIGHT              the address of the running service, such as http://127.0.0.1:8001
    DEPOT_URL, else DEPOT      the depot a request names, which WPT never asks itself
    DOCK_TOKEN, FREIGHT_TOKEN  the token the service knows the caller by: the dock needs it only to write
    DOCK_RETRY_SECONDS         how long a run waits for a dock that stopped answering (remote.patient)

DOCK named a folder or a bucket before the dock was a service, and the
freight had its folder FREIGHT_HOME alone: such a value is refused, with how
to start the service on the same place. No message repeats a value that may
hold a password, and none ever shows a token.
"""

import os
from ipaddress import ip_address
from urllib.parse import urlsplit

from wpt_utils.env import read_env_file

from .errors import DockSettingError, FreightSettingError, SettingError

ENV_FILE = ".env"
RETRY = 86_400.0  # seconds a run waits by default: a dock down for a night loses no run
PORTS = {"DEPOT": 8000, "DOCK": 8001, "FREIGHT": 8002}  # each service's usual port
ERRORS = {"DEPOT": SettingError, "DOCK": DockSettingError, "FREIGHT": FreightSettingError}


def setting(name: str, env_file=ENV_FILE, environ=None) -> str | None:
    """The value of the setting name in environ (default: the process's environment), else in env_file. An empty one
    counts as named nowhere."""
    environ = os.environ if environ is None else environ
    return environ.get(name) or read_env_file(env_file).get(name) or None


def address(name: str, env_file=ENV_FILE, environ=None) -> str:
    """The address of the running service the setting name (DEPOT, DOCK or FREIGHT) gives, without its last slash.
    SettingError (DockSettingError, FreightSettingError) without one, or for a value that is none."""
    found, usual = setting(name, env_file, environ), f"http://127.0.0.1:{PORTS[name]}"
    service, error = name.lower(), ERRORS[name]
    if found is None:
        had = name == "FREIGHT" and setting("FREIGHT_HOME", env_file, environ)
        how = (f"the freight is now a service of its own: start `freight serve`, which keeps FREIGHT_HOME as its "
               f"folder, then put FREIGHT={usual} in .env" if had else
               f"start the {service} with `{service} serve`, then put {name}={usual} in .env")
        raise error(f"{name} is not set: {how}")
    try:
        parsed = urlsplit(found)
        good = parsed.scheme in ("http", "https") and bool(parsed.hostname) and "@" not in parsed.netloc \
            and not parsed.query and not parsed.fragment
        plain = "@" not in found and not parsed.query  # it holds no password, so a message may repeat it
    except ValueError:
        parsed, good, plain = None, False, False
    if good:
        return found.rstrip("/")
    if name == "DOCK" and parsed is not None and parsed.scheme in ("file", "s3"):
        place = "folder" if parsed.scheme == "file" else "bucket"
        store = found if plain else "the value DOCK has now"
        keys = "" if place == "folder" else (", its keys in DOCK_STORE_ACCESS_KEY_ID and DOCK_STORE_SECRET_ACCESS_KEY "
                                             "instead of DOCK_ACCESS_KEY_ID and DOCK_SECRET_ACCESS_KEY")
        raise error(f"DOCK names a {place}, and the dock is now a service of its own: start it on the same {place} "
                    f"with DOCK_STORE={store}{keys}, by `dock serve`, then put DOCK={usual} and the token it knows "
                    "you by, DOCK_TOKEN, in .env. Everything it holds stays as it is")
    raise error(f"{name} names a running {service} by its http:// or https:// address: start it with `{service} "
                f"serve`, then put {name}={usual} in .env")


def token(name: str, env_file=ENV_FILE, environ=None) -> str | None:
    """The token beside DOCK or FREIGHT."""
    return setting(f"{name}_TOKEN", env_file, environ)


def retry(env_file=ENV_FILE, environ=None) -> float:
    """The seconds a run waits for a dock that stopped answering."""
    found = setting("DOCK_RETRY_SECONDS", env_file, environ)
    try:
        value = RETRY if found is None else float(found)
    except ValueError:
        value = -1.0
    if not 0 <= value < float("inf"):
        raise DockSettingError(f"DOCK_RETRY_SECONDS is a number of seconds, 0 or more: {found!r}")
    return value


def on_this_machine(address: str) -> bool:
    """Whether a service's address is this machine's own (localhost, 127.0.0.1, ::1): what it holds is then read
    without a network between."""
    host = urlsplit(address).hostname or ""
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return host == "localhost" or host.endswith(".localhost")
