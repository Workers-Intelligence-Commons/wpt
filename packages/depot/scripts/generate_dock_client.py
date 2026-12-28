"""Make the client of the dock again (depot_app.dock_client) from the copy
of the dock's OpenAPI description the package keeps
(src/depot_app/dock.openapi.yaml). From the package's folder:

    uv run --no-project scripts/generate_dock_client.py

To follow a newer dock, copy its openapi.yaml over that copy, then run
this. The generated files are never edited by hand."""

import shutil
import subprocess
from pathlib import Path

GENERATOR = "openapi-python-client==0.30.0"
APP = Path(__file__).resolve().parents[1] / "src" / "depot_app"

subprocess.run(["uvx", "--from", GENERATOR, "openapi-python-client", "generate", "--path", APP / "dock.openapi.yaml",
                "--meta", "none", "--output-path", APP / "dock_client", "--overwrite"], check=True)
shutil.rmtree(APP / "dock_client" / ".ruff_cache", ignore_errors=True)  # what the generator leaves
