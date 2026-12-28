# /// script
# requires-python = ">=3.14"
# dependencies = ["openapi-python-client==0.30.0"]
# ///
"""Generate the clients of the dock and the freight again, from the copies of
their OpenAPI descriptions in src/wpt_services/peers/:

    uv run packages/wpt-services/scripts/clients.py

To follow a new version of one of them, replace its copy first. Nothing in
the generated folders is changed by hand."""

import subprocess
import sys
from pathlib import Path

PEERS = Path(__file__).resolve().parents[1] / "src" / "wpt_services" / "peers"

for peer in ("dock", "freight"):
    subprocess.run([Path(sys.executable).with_name("openapi-python-client"), "generate", "--path",
                    PEERS / f"{peer}.yaml", "--meta", "none", "--output-path", PEERS / f"{peer}_client",
                    "--overwrite"], check=True, env={"PATH": str(Path(sys.executable).parent), "RUFF_NO_CACHE": "true"})
