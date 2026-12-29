"""One set of evaluation weights for serial API jobs. Never cache request wrappers."""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

_enabled = ContextVar('reuse_weights', default=False)
_cached = None


def clear():
    global _cached
    _cached = None


def _check_memory():
    if _cached is not None:
        from backend.tools.hardware_accelerator import available_memory
        device, _, _ = _cached
        if (available_memory(device) or 0) < (2 << 30):
            clear()


@contextmanager
def model_session():
    # The HTTP worker holds PROCESS_LOCK. Standalone model users keep private weights.
    _check_memory()
    token = _enabled.set(True)
    try:
        yield
    except BaseException:
        clear()
        raise
    finally:
        _enabled.reset(token)
        _check_memory()


def load_weights(device, kind, paths, load):
    global _cached
    if not _enabled.get():
        return load()
    files = []
    for name in paths:
        path = Path(name).resolve()
        stat = path.stat()
        files.append((path, stat.st_ino, stat.st_size, stat.st_mtime_ns))
    key = (kind, tuple(files))
    if _cached is not None and _cached[:2] == (device, key):
        return _cached[2]
    clear()
    weights = load()
    _cached = device, key, weights
    _check_memory()
    return weights
