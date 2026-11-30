"""Check by hand that a real base and its dated archive keep the promise of an
image lock, after a change of base image, of apt or of the snapshot hosts.

    uv run packages/wpt-agent/tests/check_image_lock.py [BASE [OLD_BASE]]

BASE: the Dockerfile's base, ubuntu:24.04 by default. In a temporary
repository it locks a tiny image that installs `hello`, builds it from the
lock, and checks that every package came in at its pinned version, that apt
reads the lock's archive date, and that bash's licenses were read from its
copyright file. OLD_BASE: a base whose apt predates APT::Snapshot and would
read today's archive, debian:bookworm-slim (Debian 12) by default; it checks
that lock refuses it and writes no lock, and that build refuses it even when
a lock names it. It needs Docker and the network, takes minutes (the dated
archive is slow), removes the images it tagged, and prints what failed;
exit code 1 when something did. It lives beside the tests, which may build a
throwaway repository with its own data folder; pytest does not collect it.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from wpt_agent import ImageError
from wpt_agent import images
from wpt_orders import Orders

DOCKERFILE = """ARG BASE={base}
FROM ${{BASE}}
ARG PACKAGES="hello"
RUN apt-get update && apt-get install -y --no-install-recommends ${{PACKAGES}} && rm -rf /var/lib/apt/lists/* \\
    && echo ${{PACKAGES}} > /packages.txt
"""

# what lock and build say of a base whose apt reads today's archive
IGNORES_SNAPSHOT = "not the dated archive"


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


def check_refused(base) -> list[str]:
    """What does not hold, for a tiny image on a base whose apt ignores
    APT::Snapshot: a lock of it would pin nothing, so lock refuses it and
    writes nothing, and build refuses it even when a lock names it."""
    failed = []
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "data" / "images" / "tiny").mkdir(parents=True)
        dockerfile = root / "data" / "images" / "tiny" / "Dockerfile"
        dockerfile.write_text(DOCKERFILE.format(base=base))
        try:
            images.lock(root, "tiny")
            failed.append("lock did not refuse the base")
        except ImageError as refused:
            if IGNORES_SNAPSHOT not in str(refused):
                failed.append(f"lock refused the base for another reason: {refused}")
        if (dockerfile.parent / "lock.json").exists():
            failed.append("lock wrote a lock.json")
        digest = subprocess.run(["docker", "image", "inspect", "--format", "{{index .RepoDigests 0}}", base],
                                capture_output=True, text=True, check=True).stdout.strip()
        (dockerfile.parent / "lock.json").write_text(json.dumps(
            {"base": digest, "snapshot": "20260101T000000Z", "packages": {"hello": "2.10-3"}}))
        tag = images.tag(root, "tiny")
        try:
            images.build(root, "tiny")
            failed.append("build did not refuse the base a lock names")
        except ImageError as refused:
            if IGNORES_SNAPSHOT not in str(refused):
                failed.append(f"build refused the base for another reason: {refused}")
        finally:
            subprocess.run(["docker", "rmi", "-f", tag], capture_output=True)
    return failed


if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else "ubuntu:24.04"
    old_base = sys.argv[2] if len(sys.argv) > 2 else "debian:bookworm-slim"
    problems = check(base)
    refusals = check_refused(old_base)
    for problem in problems:
        print(f"FAILED {base}: {problem}")
    for problem in refusals:
        print(f"FAILED {old_base}: {problem}")
    print(f"{base}: {'the lock does not hold' if problems else 'the lock holds: pinned versions, archive date, licenses'}")
    print(f"{old_base}: {'not refused as it should be' if refusals else 'refused by lock and build, its apt ignoring the archive date'}")
    sys.exit(1 if problems or refusals else 0)
