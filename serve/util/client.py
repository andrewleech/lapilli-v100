"""(Lapilli) The client that a thread prepares a request for, told to what works for it without knowing of requests (the image encoder).
Once the client has left, the preparation ends at the next place where it can."""
from __future__ import annotations

import contextlib
import threading

from serve.engine.errors import ClientGone

_client = threading.local()


@contextlib.contextmanager
def asked_by(cancel: threading.Event):
    """What this thread does from here on is for a client that sets `cancel` when it leaves."""
    _client.left = cancel
    try:
        yield
    finally:
        _client.left = None


def client_left() -> threading.Event | None:
    """The event that the client of this thread's work sets when it leaves; None: the work is for no client in particular."""
    return getattr(_client, "left", None)


def check_client() -> None:
    """ClientGone once the client has left."""
    left = client_left()
    if left is not None and left.is_set():
        raise ClientGone
