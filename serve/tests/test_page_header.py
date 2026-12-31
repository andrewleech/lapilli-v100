"""(Lapilli, v0.18) The header's status on a phone. The pill keeps its first word and cuts the rest ("Writing ·…"): a state whose first
word says nothing alone ("Server unrea…") has a short form there, and keeps its own words in a wider window."""
from __future__ import annotations

import json
import unittest

from serve.tests.page_in_node import NODE, play

PHONE = "c.matchMedia = (q) => ({matches: /max-width: 560px/.test(q), addEventListener() {}});"
FRENCH = "const kept = c.localStorage.getItem; c.localStorage.getItem = (k) => (k === 'lapilli-langue' ? 'fr' : kept(k));"
PILL = """
  const pill = elements["pastille-texte"] = {textContent: "", appendChild(x) { this.textContent += x.textContent; }};
  run("Imagier.pastille = () => null");
"""
GUARDED = "requests(/metrics/).at(-1).ok({ok: false, status: 401, json: async () => ({})}); await wait();"
# three readings in a row that get no answer: the page says so at the third
SILENT = """for (let i = 0; i < 3; i++) {
  requests(/metrics/).at(-1).ok(Promise.reject(new TypeError("Failed to fetch"))); await wait(); run("relever()"); await wait(); }"""


def shown(metrics: dict) -> str:
    return f"run({json.dumps(f'dessinerPastille({json.dumps(metrics)})')});"


def holds(loaded: str) -> str:
    """The image server holds the cards, the chat model is unloaded."""
    return shown({"live": {"state": "unloaded"}, "images": {"server": "ready", "loaded": loaded}})


@unittest.skipUnless(NODE, "node is not installed")
class TheStatusOfAPhone(unittest.TestCase):
    def said(self, gesture: str, phone: bool, french: bool) -> str:
        got = play(f"{PILL}{gesture}\nreturn {{text: pill.textContent}};", before=(PHONE if phone else "") + (FRENCH if french else ""))
        self.assertEqual(got["broken"], [])
        return got["text"]

    def test_a_state_of_several_words_is_short_on_a_phone_alone(self):
        for gesture, wide, short in ((GUARDED, ("API key required", "Clé d'API requise"), ("Key required", "Clé requise")),
                                     (SILENT, ("Server unreachable", "Serveur injoignable"), ("Unreachable", "Injoignable")),
                                     (holds("image"), ("Image model loaded", "Modèle d'images chargé"), ("Image model", "Mode images")),
                                     (holds("video"), ("Video model loaded", "Modèle vidéo chargé"), ("Video model", "Mode vidéo"))):
            for french in (False, True):
                with self.subTest(state=wide[french]):
                    self.assertEqual(self.said(gesture, False, french), wide[french])
                    self.assertEqual(self.said(gesture, True, french), short[french])

    def test_the_about_window_opens_on_the_whole_phrase(self):
        """On a phone too: it said "Unreachable" until the next reading, then "Server unreachable"."""
        opened = """const said = []; ctx.Apropos.ouvert = () => true; ctx.Apropos.identite = (x) => said.push(x.texte); run("identiteApropos()");"""
        for french, whole in ((False, "Server unreachable"), (True, "Serveur injoignable")):
            with self.subTest(state=whole):
                got = play(f"{PILL}{SILENT}\n{opened}\nreturn {{said}};", before=PHONE + (FRENCH if french else ""))
                self.assertEqual(got, {"said": [whole], "broken": []})

    def test_the_other_states_say_the_same_everywhere(self):
        for live, english in (({"state": "idle"}, "Idle"), ({"state": "loading", "load": {"percent": 42}}, "Loading · 42%"),
                              ({"state": "generating", "tok_s": 88.4}, "Writing · 88.4 tokens/s"), ({"state": "asleep"}, "Asleep")):
            for phone in (False, True):
                with self.subTest(state=english, phone=phone):
                    self.assertEqual(self.said(shown({"live": live}), phone, False), english)

    def test_the_speed_gives_way_where_there_is_no_room(self):
        """(v0.19) Beside five tabs on a phone, "Writing · 73.1 tok…" said neither the speed nor its unit."""
        writing = shown({"live": {"state": "generating", "tok_s": 88.4}})
        for room, english, french in ((20, "Writing · 88.4 tokens/s", "Écriture · 88,4\u00a0jetons/s"), (10, "Writing · 88/s", "Écriture · 88/s"),
                                      (4, "Writing", "Écriture")):
            narrow = f"ctx.document.createElement = () => ({{textContent: '', clientWidth: {room}, get scrollWidth() {{ return this.textContent.length; }}}});\n"
            for spoken in (english, french):
                with self.subTest(room=room, said=spoken):
                    self.assertEqual(self.said(narrow + writing, True, spoken == french), spoken)


if __name__ == "__main__":
    unittest.main()
