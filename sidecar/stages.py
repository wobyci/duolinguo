"""Run the stages of a frame pipeline side by side, each on its own thread.

Stages hand items to each other through Pipes (queues, bounded or not). If a
stage fails, the others stop at their next get() or put(), and join() raises the
first error. A stage blocked outside a pipe (say, reading from a process) is not
woken by that: pass join() an on_failure callback that unblocks it, for example
by killing the process.

    stages = Stages()
    frames = stages.pipe(16)
    stages.start("decode", decode, frames)
    stages.start("track", track, frames)
    stages.join(on_failure=kill_processes)

with stages.timer(name): adds the time a stage spends working to
stages.seconds[name]. Each name should be timed by one thread only. Pipe.waited
is the time consumers spent waiting in get(), so a stage that starves the next
one shows up too.
"""

import queue
import threading
import time
from collections import defaultdict
from contextlib import contextmanager

POLL_S = 0.1    # how often a waiting stage checks whether another one has failed


class Stopped(Exception):
    """Raised inside a stage when another stage has failed."""


class Pipe:
    """A queue between two stages that gives up when the pipeline stops."""

    def __init__(self, stop: threading.Event, size: int = 0):
        self._queue = queue.Queue(size)     # size 0: unbounded
        self._stop = stop
        self.waited = 0.0

    def put(self, item) -> None:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=POLL_S)
                return
            except queue.Full:
                pass
        raise Stopped

    def get(self):
        started = time.perf_counter()
        try:
            while not self._stop.is_set():
                try:
                    return self._queue.get(timeout=POLL_S)
                except queue.Empty:
                    pass
            raise Stopped
        finally:
            self.waited += time.perf_counter() - started


class Stages:
    def __init__(self):
        self.stop = threading.Event()
        self.seconds = defaultdict(float)   # stage name -> time spent working
        self._threads: list[threading.Thread] = []
        self._errors: list[tuple[str, BaseException]] = []

    def pipe(self, size: int = 0) -> Pipe:
        return Pipe(self.stop, size)

    @contextmanager
    def timer(self, name: str):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] += time.perf_counter() - started

    def start(self, name: str, function, *args) -> None:
        """Run function(*args) on a new thread."""
        def run():
            try:
                function(*args)
            except Stopped:
                pass
            except BaseException as error:  # noqa: BLE001 - reported by join()
                self._errors.append((name, error))
                self.stop.set()

        thread = threading.Thread(target=run, name=name, daemon=True)
        self._threads.append(thread)
        thread.start()

    def join(self, on_failure=None) -> None:
        """Wait for every stage. If one fails, call on_failure() once, wait for the rest
        and raise the first error."""
        unblocked = False
        try:
            for thread in self._threads:
                while thread.is_alive():
                    thread.join(POLL_S)
                    if self._errors and not unblocked and on_failure is not None:
                        unblocked = True
                        on_failure()
        except BaseException:   # Ctrl+C while waiting: stop the stages too
            self.stop.set()
            if not unblocked and on_failure is not None:
                on_failure()
            raise
        if self._errors:
            name, error = self._errors[0]
            raise RuntimeError(f"stage {name} failed: {error!r}") from error
