# /// script
# requires-python = ">=3.14"
# dependencies = ["wpt-utils"]
#
# [tool.uv.sources]
# wpt-utils = { path = "../packages/wpt-utils", editable = true }
# ///
"""The own tests of the depot, the dock and the freight: each service's
suite in a pytest of its own, with the settings of its own pyproject.toml,
since the services share nothing, not even the names of their test modules.
Options: common.py."""

from common import PROJECT, SERVICES, UV, Part, execute, main
from wpt_utils.lines import say
from wpt_utils.parallel import limit


def run(given) -> bool:
    count, why = limit(None, "test workers")
    say(why)
    results = [execute([[UV, "run", "pytest", "-c", f"{service}/pyproject.toml", "-q", "-rs", "-n", str(count),
                         f"{service}/tests"]]) for service in SERVICES]  # each one, even after one that failed
    return all(results)


PART = Part("service_tests", lambda path: path in PROJECT or path.startswith(tuple(f"{one}/" for one in SERVICES)), run)

if __name__ == "__main__":
    main(PART)
