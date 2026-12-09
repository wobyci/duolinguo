"""sidecar/stages.py: items flow through threaded stages in order, and a failure stops them all.

No GPU or models needed.
"""

import threading
import time

import pytest

from sidecar.stages import Stages, Stopped


def test_items_flow_through_in_order():
    stages = Stages()
    first, second = stages.pipe(4), stages.pipe(4)
    seen = []

    def produce():
        for item in range(100):
            with stages.timer("produce"):
                pass
            first.put(item)
        first.put(None)

    def double():
        while (item := first.get()) is not None:
            second.put(item * 2)
        second.put(None)

    def collect():
        while (item := second.get()) is not None:
            seen.append(item)

    for name, function in (("produce", produce), ("double", double), ("collect", collect)):
        stages.start(name, function)
    stages.join()
    assert seen == [2 * item for item in range(100)]
    assert set(stages.seconds) == {"produce"}


def test_a_failure_stops_the_others_and_is_raised():
    stages = Stages()
    full = stages.pipe(1)
    empty = stages.pipe()
    stopped = []

    def blocked_on_put():
        try:
            while True:
                full.put("item")    # blocks once the pipe holds one item
        except Stopped:
            stopped.append("put")
            raise

    def blocked_on_get():
        try:
            empty.get()
        except Stopped:
            stopped.append("get")
            raise

    def fails():
        time.sleep(0.2)
        raise ValueError("broken stage")

    for name, function in (("put", blocked_on_put), ("get", blocked_on_get), ("fails", fails)):
        stages.start(name, function)
    with pytest.raises(RuntimeError, match="stage fails failed.*broken stage"):
        stages.join()
    assert sorted(stopped) == ["get", "put"]


def test_on_failure_unblocks_a_stage_outside_the_pipes():
    stages = Stages()
    released = threading.Event()
    calls = []

    def waits_on_something_else():
        released.wait(10)       # like a read from a process that has to be killed

    def fails():
        raise OSError("pipe broke")

    def unblock():
        calls.append("unblock")
        released.set()

    stages.start("waits", waits_on_something_else)
    stages.start("fails", fails)
    started = time.perf_counter()
    with pytest.raises(RuntimeError, match="pipe broke"):
        stages.join(on_failure=unblock)
    assert calls == ["unblock"]
    assert time.perf_counter() - started < 5


def test_pipe_records_waiting_time():
    stages = Stages()
    pipe = stages.pipe()

    def late():
        time.sleep(0.3)
        pipe.put("late")

    stages.start("late", late)
    assert pipe.get() == "late"
    stages.join()
    assert pipe.waited >= 0.25
