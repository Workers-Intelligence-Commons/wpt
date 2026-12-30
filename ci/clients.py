# /// script
# requires-python = ">=3.14"
# dependencies = ["wpt-utils"]
#
# [tool.uv.sources]
# wpt-utils = { path = "../packages/wpt-utils", editable = true }
# ///
"""What WPT knows of the services is what they say: each generated client of
wpt-services is what its copy of the service's description gives, and every
copy, WPT's and those the services hold of each other, is the description of
the service this WPT installs. Options: common.py."""

from common import UV, Part, execute, main, under

SCRIPTS = "packages/wpt-services/scripts/"

PART = Part("clients", under("packages/wpt-services/"),
            lambda given: all([execute([[UV, "run", "python", f"{SCRIPTS}copies.py"]]),
                               execute([[UV, "run", f"{SCRIPTS}clients.py", "--check"]])]))

if __name__ == "__main__":
    main(PART)
