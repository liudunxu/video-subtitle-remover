"""Request-local measurements and cooperative cancellation for the processing thread."""
import time
from contextlib import contextmanager
from contextvars import ContextVar


class JobCancelled(Exception):
    """Stop at a processing boundary and unwind normal resource cleanup."""


_cancel = ContextVar("cancel", default=None)
_timings = ContextVar("timings", default=None)


@contextmanager
def job_scope(cancel=None, queue_seconds=0.0):
    times = dict(queue=queue_seconds, ocr=0.0, inference=0.0, encoding=0.0)
    event_token = _cancel.set(cancel)
    timing_token = _timings.set(times)
    try:
        yield times
    finally:
        _timings.reset(timing_token)
        _cancel.reset(event_token)
        for key in times:
            times[key] = round(times[key], 6)


def check_cancelled():
    event = _cancel.get()
    if event is not None and event.is_set():
        raise JobCancelled()


@contextmanager
def measure(stage):
    times = _timings.get()
    if times is None:
        yield
        return
    if stage != "encoding":
        check_cancelled()
    start = time.perf_counter()
    try:
        yield
    finally:
        times[stage] += time.perf_counter() - start
