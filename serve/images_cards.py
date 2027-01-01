"""(Lapilli) Who has the cards. What leaves them before a chat model loads (give_cards), or when another program takes them (leave_cards):
the image server (serve/images.py), the voice's ear and its voices on a card (serve/voice.py). And the chat models that leave the cards
for a job of the image server, through the router (on_lent_cards). give_cards is set on each replica of each model as it starts
(serve/server.py); leave_cards is the router's (Router.pause, Router.sleep_control)."""
from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import time

from serve.engine.errors import GpuBusy
from serve.util import vram


def image_cards(v: str) -> str:
    """--images-card: one card's number or several, each once ("0,1")."""
    cards = [c.strip() for c in v.split(",")]
    if not all(c.isascii() and c.isdigit() for c in cards) or len({int(c) for c in cards}) != len(cards):
        raise argparse.ArgumentTypeError(f"{v!r}: a card's number, or several different ones (0,1)")
    return ",".join(cards)


def server_cards(images) -> frozenset:
    """The cards of the image server, one or several (--images-card)."""
    return frozenset(int(c) for c in str(images.cfg.card).split(","))


def port_taken(port: int) -> bool:
    """Whether a program listens on this port of this machine. A port just given back is free, although the system keeps its last connections
    for a moment: they do not stop sd-server."""
    try:
        socket.create_connection(("127.0.0.1", port), timeout=0.2).close()       # Windows tries a closed port again for two seconds
        return True
    except OSError:
        return False


def free_ports(first: int, n: int) -> int:
    """The first of `n` ports in a row that nobody has, from `first` on: the other Lapilli may have several, one for each of its cards."""
    return next((p for p in range(first, min(first + 100, 65537 - n)) if not any(map(port_taken, range(p, p + n)))), first)


def on_lent_cards(images, job) -> None:
    """(v0.18) An image job borrows its cards from the router (serve/router_loans.py). First come, first served: the requests for a model of
    these cards that came before it go first, with their answers; those that come after wait for this job, and go before the next one. So
    neither waits for ever, and a model loaded for a request is not ended before its answer. With several chat models loaded at once, the
    image server's cards, and only those: the others go on serving and loading. With one at a time, every card."""
    router = images.router
    router.shown()                                       # ServerStarting before the start has checked a model: the checks read the cards' memory
    images.check_port()                                  # said before a chat model leaves its card for nothing
    job.state = "waiting"                                # for its cards: a chat request or a load may hold them
    loan = router.lend(server_cards(images) if router.max_loaded > 1 else None)
    try:
        while not loan.held:
            idle = router.wait_idle(loan, 0.5)
            if job.cancel:
                return images._finish(job, "cancelled", "cancelled while waiting for the cards")
            if idle:
                job.started = job.started or time.time()
                if router.loaded_on(loan):
                    job.state = "switching"              # their engines leave it
                if not router.take(loan):
                    time.sleep(0.1)
        if loan.ended:
            print(f"[server] {', '.join(s.model for s in loan.ended)} unloaded: card {images.cfg.card} makes images", flush=True)
        images._share(job, loan)
    finally:
        router.give_back(loan)


def with_room(images, job, loan=None) -> list:
    """(v0.18) Of the image server's several cards, those that can take a job, the one that has its model first. On a card where the voice or
    another program holds the memory, or on a smaller one, sd-server would leave a part of the model in the RAM, and a batch ends with its
    slowest card. So a card needs room for the model's files, or as much as the card with the most. Its free memory is read before its
    sd-server starts, and kept while that one lives. Every card, when no memory can be read; else none that cannot be. With `loan`, the
    memory of the chat model that just left is waited for: it comes back within a moment."""
    name = job.params["model"]
    size = images._files_size(images.files().get(name, {})) >> 20

    def has(x) -> bool:
        return x.alive() and x.model == name

    def look() -> list:
        for x in images.lanes:
            if not x.alive():
                x.free = vram.free_mib(x.card)
        known = [x.free for x in images.lanes if x.free is not None]
        most = max(known, default=0) - 1024             # two empty cards do not read exactly the same
        return [x for x in images.lanes if not known or has(x) or x.free is not None and x.free >= min(size or most, most)]

    room, still = look(), 0
    for _ in range(12 if loan is not None and loan.ended else 0):
        if len(room) == len(images.lanes) or still == 4:        # the same for a second: another program holds the rest
            break
        before = [x.free for x in images.lanes]
        time.sleep(0.25)
        room = look()
        still = still + 1 if before == [x.free for x in images.lanes] else 0
    for x in images.lanes:
        if x not in room and not x.short:
            why = "its memory cannot be read" if x.free is None else f"{x.free / 1024:.1f} GiB free, the model's files are {size / 1024:.1f} GiB"
            print(f"[server] card {x.card} makes no image for now: {why}", flush=True)
        x.short = x not in room
    return sorted(room, key=lambda x: not has(x))


def give_cards(router, s) -> None:
    """What leaves the cards before this model loads: the image server, the voice's ear if it sits on one of them. (v0.18) With several
    models loaded at once, the image server only when it is on a card of this one, and never while it makes an image there: a load that did
    not take a turn of the router is refused. Before it wakes, parked in RAM by the model cache, the same: the driver puts its memory back
    where it was, so the image server leaves that card, and the voice only if room lacks there (Service._wake_vram_check)."""
    images, voice = router.images, router.voice

    def making() -> GpuBusy:
        cards = server_cards(images)
        card = min(cards & set(getattr(s, "gpu_indices", None) or ()) or cards)
        return GpuBusy(f"card {card} is working for the Images tab: try again when it is done")

    def release() -> None:
        if images is not None:
            while router.lent(s):
                if not s.booting:
                    raise making()
                time.sleep(0.1)                         # the load of the start waits: refused, it would end the server (boot_error)
            if router.max_loaded == 1 or server_cards(images) & router.cards(s):
                images.release_gpu()
        if voice is not None:
            voice.leave(getattr(s, "gpu_indices", None))

    def wakes(short: list | None = None) -> None:
        if images is not None and not short and server_cards(images) & router.cards(s):
            if images.making():
                raise making()
            images.release_gpu()
        if voice is not None and short:
            voice.leave(short)
    if images is not None or voice is not None:
        s.release_gpu, s.before_wake = release, wakes


def leave_cards(router) -> str:
    """(v0.18) Another program takes the cards until POST /wake: once the chat models have left them, the image server and what the voice
    runs on a card do too. No image is being made: one under way has its cards, and the router answered "busy". "unloaded" when one of them
    left, "busy" when one would not end (asked again, it is tried again), else "not loaded"."""
    images, voice, woken = (getattr(router, k, None) for k in ("images", "voice", "end_woken"))
    leaving = [woken] if woken is not None else []       # and a parked model that an adapter woke
    if images is not None:
        leaving.append(images.release_gpu)
    if voice is not None:
        leaving.append(lambda: voice.leave("all", "the program that asked for it"))
    results = []
    for leave in leaving:
        try:
            results.append("unloaded" if leave() else "not loaded")
        except (OSError, subprocess.SubprocessError) as e:
            print(f"[server] warning: a card is still held: {e}", file=sys.stderr, flush=True)
            results.append("busy")
    return next((r for r in ("busy", "unloaded") if r in results), "not loaded")


def cards_given(router) -> str:
    """(v0.18) How another program has the cards, or is taking them: "pause" (POST /pause), "sleep" (POST /sleep for every model), "" when
    it has not. Until POST /wake the voice starts nothing on a card (serve/voice.py) and the page says Paused (serve/page_extras.py)."""
    if getattr(router, "paused", False):
        return "pause"
    return "sleep" if getattr(router, "slept", None) or getattr(router, "_sleep_control", False) else ""
