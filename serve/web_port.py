"""(Lapilli) The page on a port of its own (--web-port): which of the two ports answers each route, in one table.

Basalt's serve() (serve/handler.py) then opens two listeners: "web", the page's, and "api", the one a tunnel or --host 0.0.0.0
publishes. Each answers 404 for the other's routes. Basalt's list named its console's routes and left all the rest to the API:
what Lapilli's page calls (the conversations, the models, the voice, the settings, the images) answered on the published port and
not on the page's. Here every route has its side. One without a side answers on neither port, and serve/tests/test_web_port.py,
which reads the routes in the handler's code, fails until it has one.

The page's scripts call their own routes where the page was opened, and the API's at the address the server writes in the page
(window.BT_API_ORIGIN): Api.vers() in serve/web/lapilli-refus.js, as Basalt's chat does.
"""
from __future__ import annotations

from serve.security import host_name, url_host

WEB, API, BOTH = "web", "api", "both"

ROUTES = {
    # The pages, what they read and what they change. A client with the key, through a tunnel, must reach none of it.
    WEB: frozenset({
        "", "/dashboard", "/api-monitor",                    # Lapilli's page; Basalt's console and its Requests view
        "/status", "/api/state/stream", "/api/logs", "/api/logs/stream", "/api/monitor", "/api/monitor/clear",
        "/api/pricing", "/api/totals-reset", "/api/docs/search", "/api/docs/read",
        "/api/salty/config", "/api/salty/propose", "/api/salty/save",
        "/api/config/read", "/api/config/check", "/api/config/merge", "/api/config/save",
        # the model controls
        "/load", "/unload", "/sleep", "/wake", "/pause", "/models/load", "/models/unload",
        "/v1/load", "/v1/unload", "/v1/vram", "/v1/trace", "/v1/cache/clear",
        # Lapilli's page: the engine's settings, the catalog's models, the look for a newer version
        "/api/engine-settings", "/api/update-check",
        "/api/models", "/api/models/install", "/api/models/install/cancel", "/api/models/install/clear", "/api/models/remove",
        # the conversations and the gallery the server keeps
        "/api/conversations/share", "/api/conversations/list", "/api/conversations/get", "/api/conversations/put",
        "/api/conversations/delete",
        "/api/galerie/list", "/api/galerie/fichier", "/api/galerie/put", "/api/galerie/delete", "/api/galerie/restore",
        # the Images tab, the voice
        "/api/images", "/api/images/install", "/api/images/install/cancel", "/api/images/jobs",
        "/api/voice", "/api/voice/ws", "/api/voice/talk", "/api/voice/sample", "/api/voice/install", "/api/voice/install/cancel",
        "/api/voice/remove", "/api/voice/people", "/api/voice/people/sound", "/api/voice/people/remove",
    }),
    # What programs call: OpenAI's, Anthropic's, llama.cpp's, vLLM's and KoboldCpp's routes, and the figures (Prometheus reads them).
    API: frozenset({
        "/v1/chat/completions", "/v1/completions", "/v1/completions/stream", "/v1/responses", "/v1/messages",
        "/v1/messages/count_tokens",
        "/v1/models", "/models", "/v1/status", "/v1/answer_now", "/v1/images/generations",
        "/v1/audio/transcriptions", "/v1/audio/speech",
        "/tokenize", "/detokenize", "/apply-template", "/props", "/slots", "/metrics",
        "/lora-adapters", "/v1/load_lora_adapter", "/v1/unload_lora_adapter",
        "/api/v1/generate", "/api/extra/generate/stream", "/api/extra/tokencount", "/api/extra/version",
    }),
    # What a proxy in front of the API reads as much as a watcher of the page, and the API's own documentation.
    BOTH: frozenset({"/health", "/api/health", "/openapi.json", "/docs", "/redoc"}),
}
# The same for what lies under a path: a file, a job, a model by its name. A route named above keeps its own side.
UNDER = {
    WEB: ("/web/", "/fonts/", "/api/images/jobs/", "/api/voice/talk/"),
    API: ("/v1/models/", "/models/", "/v1/responses/"),
}
V1 = "/v1/"                 # any other path under it is the API's to refuse, in the words OpenAI's clients read


def side(path: str) -> str | None:
    """Which port answers `path` (a route as request_path() gives it): WEB, API or BOTH; None for one the table does not know."""
    for name, routes in ROUTES.items():
        if path in routes:
            return name
    for name, starts in UNDER.items():
        if path.startswith(starts):
            return name
    return API if path.startswith(V1) else None


def serves(path: str, surface: str | None) -> bool:
    """Whether the listener `surface` ("web" or "api") answers `path`. None is the one port of a server without --web-port: it
    answers everything, but a path under /api/config that is no route (as Basalt's: a 404, not a request for a model)."""
    if (path == "/api/config" or path.startswith("/api/config/")) and side(path) is None:
        return False
    return surface is None or side(path) in (surface, BOTH)


def document(spec: dict, surface: str | None, host: str | None, api_at: tuple[str | None, int] | None) -> dict:
    """The OpenAPI document as the listener `surface` gives it: a program that reads it, and "Try it out" in /docs, ask each route where
    it answers. On the API's port, only the routes answered there; on the page's, the API's routes at `api_at`: its own address, or the
    name this reader used (`host`, its Host header), and its port."""
    if surface is None:
        return spec
    if surface == API:
        return {**spec, "paths": {path: item for path, item in spec["paths"].items() if serves(path, API)}}
    api = [{"url": f"//{url_host(api_at[0] or host_name(host))}:{api_at[1]}/"}]          # http or https, as the document was read
    return {**spec, "paths": {path: item if serves(path, WEB) else {**item, "servers": api} for path, item in spec["paths"].items()}}
