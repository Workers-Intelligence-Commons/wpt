"""Check by hand, on a machine with a CUDA GPU, that the cap of
wpt_utils.device.keep_to_gpu_memory holds: PyTorch's allocator raises an
out-of-memory error before it holds more than the GPU's own memory, where
the NVIDIA driver's sysmem fallback on Windows would let it spill into the
machine's memory. Run it after a change of PyTorch or of the driver.

    uv run packages/wpt-utils/tests/check_memory_cap.py

It caps the first GPU as a gpu worker's job does, then allocates blocks of
256 MiB until the allocator refuses one, timing each, and frees them all.
It fails when no out-of-memory error came, when PyTorch came to hold more
than the GPU's memory, or when a block took more than ten times the first
one (a spill). It takes seconds and the whole GPU while it runs; exit code
1 when something failed. pytest does not collect it.
"""

import sys
import time

import torch

from wic_utils.lines import say
from wpt_utils.device import keep_to_gpu_memory

BLOCK = 256 * 2 ** 20
GIB = 2 ** 30


def check() -> list[str]:
    """What does not hold, on the first GPU."""
    if not torch.cuda.is_available():
        return ["no CUDA GPU: nothing to check"]
    device = torch.device("cuda", 0)
    say(keep_to_gpu_memory(device))
    _, total = torch.cuda.mem_get_info(device)
    held, times, refused = [], [], False
    try:
        while len(held) * BLOCK < 3 * total:  # well past the GPU's memory, where a spill would go
            start = time.perf_counter()
            try:
                held.append(torch.ones(BLOCK // 4, dtype=torch.float32, device=device))
                torch.cuda.synchronize(device)
            except torch.OutOfMemoryError:
                refused = True
                break
            times.append(time.perf_counter() - start)
        reserved = torch.cuda.max_memory_reserved(device)
    finally:
        held.clear()
        torch.cuda.empty_cache()
    say(f"{len(times)} blocks of 256 MiB, {reserved / GIB:.2f} GiB held at most of {total / GIB:.2f} GiB; "
        f"the slowest took {max(times, default=0) * 1000:.1f} ms, the first {times[0] * 1000 if times else 0:.1f} ms")
    failed = []
    if not refused:
        failed.append("no out-of-memory error came before three times the GPU's memory")
    if reserved > total:
        failed.append(f"PyTorch held {reserved / GIB:.2f} GiB, more than the GPU's {total / GIB:.2f} GiB")
    if len(times) > 2 and max(times[1:]) > 10 * max(times[0], 1e-3):
        failed.append("a block took more than ten times the first: it may have spilled into the machine's memory")
    return failed


if __name__ == "__main__":
    problems = check()
    for problem in problems:
        say(f"FAILED {problem}")
    say("the cap does not hold" if problems else "the cap holds: an out-of-memory error before the GPU's memory")
    sys.exit(1 if problems else 0)
