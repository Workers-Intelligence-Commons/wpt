# /// script
# requires-python = ">=3.14"
# dependencies = ["openapi-python-client==0.30.0", "ruff==0.17.8"]  # ruff: what the generator formats with
# ///
"""Generate the clients of the dock and the freight again, from the copies of
their OpenAPI descriptions in src/wpt_services/peers/:

    uv run packages/wpt-services/scripts/clients.py           write them
    uv run packages/wpt-services/scripts/clients.py --check   change nothing; exit code 1, naming the files, when
                                                              one is not what its copy gives

To follow a new version of one of them, replace its copy first. Nothing in
the generated folders is changed by hand."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

PEERS = Path(__file__).resolve().parents[1] / "src" / "wpt_services" / "peers"


# the generator's own two, but blind to git's ignore rules: those of one machine would leave files unformatted
HOOKS = ["ruff check . --fix-only --extend-select=I --no-respect-gitignore", "ruff format . --no-respect-gitignore"]


def generate(peer: str, folder: Path):
    with tempfile.TemporaryDirectory() as scratch:
        config = Path(scratch) / "config.json"
        config.write_text(json.dumps({"post_hooks": HOOKS}), encoding="utf-8")
        subprocess.run([Path(sys.executable).with_name("openapi-python-client"), "generate", "--path",
                        PEERS / f"{peer}.yaml", "--meta", "none", "--output-path", folder, "--overwrite",
                        "--config", config], check=True,
                       env={"PATH": str(Path(sys.executable).parent), "RUFF_NO_CACHE": "true"}, stdout=sys.stderr)


def files(folder: Path) -> dict[str, bytes]:
    return {one.relative_to(folder).as_posix(): one.read_bytes() for one in folder.rglob("*")
            if one.is_file() and "__pycache__" not in one.parts}


wrong = []
for peer in ("dock", "freight"):
    kept = PEERS / f"{peer}_client"
    if "--check" not in sys.argv[1:]:
        generate(peer, kept)
        continue
    # beside the kept one, so that the generator formats it by the same rules
    with tempfile.TemporaryDirectory(dir=PEERS, prefix="check-") as scratch:
        made = Path(scratch) / kept.name
        generate(peer, made)
        here, there = files(kept), files(made)
        wrong += [f"{kept.name}/{name}" for name in sorted(here.keys() | there.keys())
                  if here.get(name) != there.get(name)]
if wrong:
    sys.exit("not what the copies of the descriptions give, run packages/wpt-services/scripts/clients.py: "
             + ", ".join(wrong))
