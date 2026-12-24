"""(Lapilli) --web-port (and --web-host with it) is refused at start, after Basalt's own checks of the two flags
(serve/server.py, check_web_listener): the page of Lapilli calls every route it uses on the port it was opened on, so on a port of
its own it would not work, and its routes would stay on --port, the one a tunnel or --host 0.0.0.0 publishes (serve/handler.py,
WEB_PATHS). The same for "web-port" and "web-host" in a --config file: both land in the same options."""
from __future__ import annotations

WEB_PORT_REFUSED = ("--web-port: Lapilli does not take it yet. Its page calls all its routes on the server's port (the models, "
                    "the chat, the voice, the images, the conversations): on a port of its own the page would not work, and "
                    "those routes would stay on --port. The split comes in a later version. Until then, keep the server on "
                    "this PC with --host 127.0.0.1 (the default), or open it with a key, --api-key. The same goes for "
                    "--web-host, and for \"web-port\" and \"web-host\" in a --config file.")


def refuse_web_port(a, fail) -> None:
    """The start's last word on the two flags: `fail` (serve/server.py's: the message, then exit 2) when --web-port is given."""
    if a.web_port is not None:
        fail(WEB_PORT_REFUSED)
