from contextlib import contextmanager  # Fork: bind the active worker stream.
from functools import wraps
from threading import local  # Fork: defer stream resolution to each worker.

import mlx.core as mx

# Fork: keep the worker's own stream and avoid allocating one at import time.
_thread_local_streams = local()


def _get_generation_stream():
    stream = getattr(_thread_local_streams, "active", None)
    if stream is not None:
        return stream
    device = mx.default_device()
    stream = getattr(_thread_local_streams, "stream", None)
    if stream is None or stream.device != device:
        stream = mx.default_stream(device)
        _thread_local_streams.stream = stream
    return stream


def __getattr__(name):
    if name == "generation_stream":
        return _get_generation_stream()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@contextmanager
def generation_stream_scope(stream=None):
    """Use the explicit batch stream for nested generation work, when supplied."""
    previous = getattr(_thread_local_streams, "active", None)
    active = _get_generation_stream() if stream is None else stream
    _thread_local_streams.active = active
    try:
        with mx.stream(active):
            yield
    finally:
        _thread_local_streams.active = previous


def on_generation_stream(function):
    """Run every generator step and cleanup on the generation stream."""
    # Fork: inherit a batch's explicit stream and restore the caller on yield.

    @wraps(function)
    def generate(*args, **kwargs):
        iterator = function(*args, **kwargs)
        try:
            while True:
                with generation_stream_scope():
                    try:
                        value = next(iterator)
                    except StopIteration as done:
                        return done.value
                # Restore the caller's stream before returning control to it.
                yield value
        finally:
            with generation_stream_scope():
                iterator.close()

    return generate
