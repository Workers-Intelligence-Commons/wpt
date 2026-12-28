"""The freight's settings (docs/api/freight.md, "Settings"), each read from
the environment, else from the `.env` file of the working folder.

    setting(name)        the value of a setting, None when it is named nowhere
    needed(name)         the same; SettingMissing when it is named nowhere
    address(name)        the address of a service a setting names; SettingWrong for anything but http(s)://
    seconds(name, most)  a number of seconds a setting gives, most by default
    whole(name)          a whole number of at least 1 a setting gives, None when it is named nowhere
    Settings.read()      what the service runs with
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

ENV_FILE = ".env"
RETRY = 600.0  # seconds a job tries again for a depot or a dock that stopped answering, by default
PORTS = {"DEPOT": 8000, "DOCK": 8001, "FREIGHT": 8002}  # the services an address names, each with its usual port


class SettingMissing(Exception):
    """A setting the freight needs is named nowhere."""


class SettingWrong(ValueError):
    """A setting holds a value the freight cannot use."""


def _env_file() -> dict[str, str]:
    """The KEY=VALUE lines of ENV_FILE, blank lines and # comments left out; {} without the file."""
    try:
        lines = Path(ENV_FILE).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return {}
    pairs = (line.split("=", 1) for line in map(str.strip, lines) if "=" in line and not line.startswith("#"))
    return {key.strip(): value.strip().strip("'\"") for key, value in pairs}


def setting(name: str, environ=None) -> str | None:
    """The value of the setting name in environ (default: the process's environment), else in ENV_FILE. An empty
    one counts as named nowhere."""
    environ = os.environ if environ is None else environ
    return environ.get(name) or _env_file().get(name) or None


def needed(name: str) -> str:
    found = setting(name)
    if found is None:
        raise SettingMissing(f"{name} is not set: put it in the environment or in {ENV_FILE}")
    return found


def address(name: str) -> str:
    """The address of the running service the setting name gives, without its last slash. The value refused is not
    repeated: it may hold a password."""
    found = needed(name)
    try:
        parsed = urlsplit(found)
        good = parsed.scheme in ("http", "https") and bool(parsed.hostname) and "@" not in parsed.netloc \
            and not parsed.query and not parsed.fragment
    except ValueError:
        good = False
    if not good:
        raise SettingWrong(f"{name} names a running {name.lower()} service by its http:// or https:// address, not by "
                           f"a file, a folder or a bucket: start it with `{name.lower()} serve`, then set {name} to "
                           f"its address, such as http://127.0.0.1:{PORTS[name]}")
    return found.rstrip("/")


def seconds(name: str, by_default: float) -> float:
    found = setting(name)
    try:
        value = by_default if found is None else float(found)
    except ValueError:
        value = -1.0
    if not 0 <= value < float("inf"):
        raise SettingWrong(f"{name} is a number of seconds, 0 or more: {found!r}")
    return value


def whole(name: str, environ=None) -> int | None:
    found = setting(name, environ)
    if found is None:
        return None
    if not (found.isascii() and found.isdigit()) or int(found) < 1:
        raise SettingWrong(f"{name} is a whole number of at least 1: {found!r}")
    return int(found)


@dataclass(frozen=True)
class Settings:
    """What the service runs with: home, its own folder; depot and dock, the addresses of the two services;
    public_depot, the depot's public address when it is another one (None: it is not); dock_token, the token the
    dock knows it by; retry, the seconds a job tries again for a service that stopped answering."""
    home: str
    depot: str
    dock: str
    dock_token: str = field(repr=False)
    public_depot: str | None = None
    retry: float = RETRY

    @classmethod
    def read(cls) -> "Settings":
        """SettingMissing or SettingWrong for one the freight cannot run with, those each job reads for itself
        (freight.readers, freight.sandbox) included, so a wrong one is told of before any job fails of it."""
        for name in ("FREIGHT_READERS", "FREIGHT_MEMORY", "FREIGHT_CPU_SECONDS"):
            whole(name)
        return cls(home=needed("FREIGHT_HOME"), depot=address("DEPOT"), dock=address("DOCK"),
                   dock_token=needed("DOCK_TOKEN"), public_depot=setting("DEPOT_URL"),
                   retry=seconds("FREIGHT_RETRY_SECONDS", RETRY))
