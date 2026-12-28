"""Where the dock's settings are read: the environment, else a `.env` file of
KEY=VALUE lines."""

import os
from pathlib import Path


def read_env_file(path) -> dict:
    """KEY=VALUE lines; blank lines and # comments are skipped."""
    pairs = {}
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return pairs
    for line in lines:
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            pairs[key.strip()] = value.strip().strip("'\"")
    return pairs


def setting(name, environ=None, env_file=".env") -> str | None:
    """The value of a setting, None when it is not set or empty."""
    environ = os.environ if environ is None else environ
    return environ.get(name) or read_env_file(env_file).get(name) or None
