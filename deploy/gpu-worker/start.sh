#!/bin/sh
# The gpu worker's start (compose.yaml beside it, and skypilot.yaml): uv,
# then the worker, run by Python 3.14 with the only library the worker itself
# needs (cryptography, for its certificate); its jobs get their own
# environment. The server files are /start/start.sh, /start/wpt_worker and
# /start/wpt_utils (the form of its printed lines).
set -e
export PYTHONUNBUFFERED=1
# When launched inside a container whose PID 1 owns the container console
# (such as SkyPilot over SSH on RunPod), mirror stdout and stderr to PID 1's
# console while keeping our own streams intact for `sky logs`.
if [ "$$" -ne 1 ] && [ -w /proc/1/fd/1 ] && [ -w /proc/1/fd/2 ]; then
    p1_out="$(stat -Lc '%d:%i' /proc/1/fd/1 2>/dev/null || true)"
    my_out="$(stat -Lc '%d:%i' /proc/self/fd/1 2>/dev/null || true)"
    if [ -n "$p1_out" ] && [ "$p1_out" != "$my_out" ]; then
        fifo_dir="$(mktemp -d /tmp/wpt-console.XXXXXX)"
        mkfifo "$fifo_dir/out" "$fifo_dir/err"
        tee -a /proc/1/fd/1 < "$fifo_dir/out" &
        tee -a /proc/1/fd/2 < "$fifo_dir/err" >&2 &
        exec >"$fifo_dir/out" 2>"$fifo_dir/err"
        rm -rf "$fifo_dir"
    fi
fi
if [ ! -f /start/wpt_worker/server.py ]; then
    echo "start.sh: /start/wpt_worker holds no gpu worker: copy packages/wpt-worker/src/wpt_worker from the repository beside compose.yaml" >&2
    exit 2
fi
if [ ! -f /start/wpt_utils/lines.py ]; then
    echo "start.sh: /start/wpt_utils holds no lines.py: copy packages/wpt-utils/src/wpt_utils from the repository beside compose.yaml" >&2
    exit 2
fi
# torch.compile, which wpt train uses wherever it can, needs a C++ compiler, which the public image lacks
command -v g++ >/dev/null || { apt-get update -qq && apt-get install -y -qq --no-install-recommends g++; } ||
    echo "start.sh: g++ could not be installed: runs train uncompiled, and a run with --compile stops" >&2
# a node of a cluster the manager rented in one request: its private address is its rank's line of the nodes'
# list, printed (with its rank) for the manager and given to the worker for its key
if [ "${SKYPILOT_NUM_NODES:-1}" -gt 1 ]; then
    rank="${SKYPILOT_NODE_RANK:-0}"
    WPT_WORKER_PRIVATE="$(printf '%s\n' "$SKYPILOT_NODE_IPS" | sed -n "$((rank + 1))p")"
    export WPT_WORKER_PRIVATE
    echo "wpt-node $rank $WPT_WORKER_PRIVATE"
fi
# the image's Python refuses a plain install (PEP 668), and this machine exists only for the worker
pip install --no-cache-dir --break-system-packages uv==0.13.5
exec uv run --no-project --python 3.14 --with "cryptography>=46,<51" python -u -c \
    "import sys; sys.path.insert(0, '/start'); from wpt_worker.server import main; sys.exit(main())"
