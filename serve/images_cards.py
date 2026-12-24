"""(Lapilli) What leaves the cards before a chat model loads (give_cards): the image server (serve/images.py), the voice's ear if
it sits on one of the model's cards (serve/voice.py). Set on each replica of each model as it starts (serve/server.py)."""
from __future__ import annotations


def give_cards(router, s) -> None:
    """What leaves the cards before this model loads: the image server, the voice's ear if it sits on one of them."""
    images, voice = router.images, router.voice

    def release() -> None:
        if images is not None:
            images.release_gpu()
        if voice is not None:
            voice.leave(getattr(s, "gpu_indices", None))
    if images is not None or voice is not None:
        s.release_gpu = release
