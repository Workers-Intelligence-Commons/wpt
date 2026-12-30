"""Every copy of a service's OpenAPI description is the one the service
installed here publishes: WPT's own copies, which its clients are generated
from, and those the services hold of each other.

    uv run python packages/wpt-services/scripts/copies.py

One line per copy that differs, and exit code 1 when there is one."""

import sys
from importlib.resources import files

OWN = "wpt_services"
COPIES = {(OWN, "peers/dock.yaml"): "dock", (OWN, "peers/freight.yaml"): "freight",
          ("depot_app", "dock.openapi.yaml"): "dock",
          ("freight", "peers/depot.yaml"): "depot", ("freight", "peers/dock.yaml"): "dock"}

wrong = [f"{package}/{path} is not the description of the {service} installed here: "
         + ("copy it again, then run packages/wpt-services/scripts/clients.py" if package == OWN else
            f"the {package.removesuffix('_app')} and the {service} that uv.lock names do not go together")
         for (package, path), service in COPIES.items()
         if (files(package) / path).read_bytes() != (files(service) / "openapi.yaml").read_bytes()]
if wrong:
    sys.exit("\n".join(wrong))
