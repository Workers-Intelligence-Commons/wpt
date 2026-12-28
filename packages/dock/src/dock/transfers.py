"""The parts of files this process sends to a bucket or fetches from it, several
at once, as dock.sizing's rule allows for all of them together."""

import collections
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait

from .sizing import POLL, SETTLE, SHARE, Sizing

# parts sent at once by every upload of this process together: R2 gives each connection a few MiB/s, so a link fills
# only with many connections at once
UPLOADS = 32
DOWNLOADS = max(1, int((os.cpu_count() or 1) * SHARE))  # parts fetched, and decompressed, at once in all


class _NotStarted(Exception):
    """A part that never started because another part of its upload failed."""


class Transfers:
    def __init__(self, limit, settle=SETTLE):
        self.sizing, self.settle = Sizing(limit), settle
        self.executor = ThreadPoolExecutor(limit, thread_name_prefix="transfer")
        self.changed = threading.Condition()
        self.started = []  # the monotonic time each part in flight started

    def run(self, send, numbers) -> list:
        """send(number) for each of numbers, results in their order. The
        first failure is raised once every part already started has ended;
        the parts not started by then never start."""
        failed = threading.Event()
        futures = [self.executor.submit(self._one, send, number, failed) for number in numbers]
        try:
            return [future.result() for future in futures]
        except BaseException as error:
            self._stop(failed)
            for future in futures:
                future.cancel()
            wait(futures)
            if isinstance(error, _NotStarted):  # a part waiting before the failing one: raise the failure itself
                errors = (future.exception() for future in futures if not future.cancelled())
                raise next(found for found in errors if found is not None and not isinstance(found, _NotStarted))
            raise

    def in_order(self, fetch, parts):
        """fetch(part) for each of parts, results in their order, fetched
        ahead of the reader. A part is in flight until the reader took it, so
        what a slow reader leaves waiting counts. A reader's next part always
        starts, whatever else runs, so no reader waits for another."""
        held, parts, more = collections.deque(), iter(parts), True
        try:
            while True:
                while more and (moment := self._start(always=not held)) is not None:
                    try:
                        part = next(parts)
                    except StopIteration:
                        more = False
                        self._end(moment)
                        break
                    held.append((self.executor.submit(fetch, part), moment))
                if not held:
                    return
                future, moment = held[0]
                data = future.result()
                held.popleft()
                self._end(moment)
                yield data
        finally:
            for future, moment in held:
                future.cancel()
                future.add_done_callback(lambda _, moment=moment: self._end(moment))

    def _start(self, always=False):
        """The moment a part starts now, None when it may not."""
        with self.changed:
            now = time.monotonic()
            unseen = sum(now - started < self.settle for started in self.started)
            if not self.sizing.may_start(len(self.started), unseen) and not always:
                return None
            self.started.append(now)
            return now

    def _end(self, moment):
        with self.changed:
            self.started.remove(moment)
            self.changed.notify_all()

    def _stop(self, failed):
        with self.changed:
            failed.set()
            self.changed.notify_all()

    def _one(self, send, number, failed):
        with self.changed:
            while True:
                if failed.is_set():
                    raise _NotStarted()
                if (moment := self._start()) is not None:
                    break
                self.changed.wait(POLL)  # a part's end wakes it sooner
        try:
            return send(number)
        except BaseException:
            self._stop(failed)
            raise
        finally:
            self._end(moment)


_made, _making = {}, threading.Lock()


def _shared(name, limit) -> Transfers:
    with _making:
        if name not in _made:
            _made[name] = Transfers(limit)
        return _made[name]


def uploads() -> Transfers:
    """The parts this process sends."""
    return _shared("uploads", UPLOADS)


def downloads() -> Transfers:
    """The parts this process fetches."""
    return _shared("downloads", DOWNLOADS)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_made.clear)  # a forked process has none of the threads
