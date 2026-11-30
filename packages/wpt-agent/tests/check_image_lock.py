"""Check by hand that a real base and its dated archive keep the promise of an
image lock, after a change of base image, of apt or of the snapshot hosts.

    uv run packages/wpt-agent/tests/check_image_lock.py [BASE]

BASE: the Dockerfile's base, ubuntu:24.04 by default. In a temporary
repository it locks a tiny image that installs `hello`, builds it from the
lock, and checks that every package came in at its pinned version, that apt
reads the lock's archive date, and that bash's licenses were read from its
copyright file. It needs Docker and the network, takes minutes (the dated
archive is slow), removes the images it tagged, and prints what failed;
exit code 1 when something did. It lives beside the tests, which may build a
throwaway repository with its own data folder; pytest does not collect it.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

from wpt_agent import images
from wpt_orders import Orders

DOCKERFILE = """ARG BASE={base}
FROM ${{BASE}}
ARG PACKAGES="hello"
RUN apt-get update && apt-get install -y --no-install-recommends ${{PACKAGES}} && rm -rf /var/lib/apt/lists/* \\
    && echo ${{PACKAGES}} > /packages.txt
"""


def check(base) -> list[str]:
    """What does not hold, for a tiny image on base."""
    failed = []
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "data" / "images" / "tiny").mkdir(parents=True)
        (root / "data" / "images" / "tiny" / "Dockerfile").write_text(DOCKERFILE.format(base=base))
        images.lock(root, "tiny")
        tag = images.tag(root, "tiny")
        try:
            repo = Orders(root)  # only the service layer reads the files under data/
            pinned = repo.generated("image-lock", "tiny")
            licenses = repo.generated("image-licenses", "tiny")["packages"]
            if repo.check():
                failed.append(f"the lock files do not match their schemas: {repo.check()}")
            if not licenses.get("bash", {}).get("licenses"):
                failed.append("bash's licenses were not read from its machine-readable copyright file")
            images.build(root, "tiny")
            shown = subprocess.run(["docker", "run", "--rm", "--network", "none", tag, "sh", "-c",
                                    "cat /packages.txt; apt-config dump APT::Snapshot"],
                                   capture_output=True, text=True, check=True).stdout
            if f"hello={pinned['packages']['hello']}" not in shown.split():
                failed.append(f"hello was not installed at its pinned version: {shown!r}")
            if f'APT::Snapshot "{pinned["snapshot"]}";' not in shown:
                failed.append(f"apt does not read the lock's archive date: {shown!r}")
        finally:
            subprocess.run(["docker", "rmi", "-f", tag], capture_output=True)
    return failed


if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else "ubuntu:24.04"
    problems = check(base)
    for problem in problems:
        print(f"FAILED {problem}")
    print(f"{base}: {'the lock does not hold' if problems else 'the lock holds: pinned versions, archive date, licenses'}")
    sys.exit(1 if problems else 0)
