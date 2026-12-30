"""The settings file WPT reads beside its environment: a `.env`
file of KEY=VALUE lines."""

from pathlib import Path


def read_env_file(path) -> dict:
    """KEY=VALUE lines; blank lines and # comments are skipped, and so is a line with no value: it sets nothing."""
    pairs = {}
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return pairs
    for line in lines:
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            if value := value.strip().strip("'\""):
                pairs[key.strip()] = value
    return pairs
