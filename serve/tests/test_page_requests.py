"""(Lapilli, v0.18) A conversation that holds an image goes on with a model that reads text only (another model chosen in About, or
"Image input" turned off): the page sends every message with the whole conversation, and the server refused each one, for an image
sent long before. The model now reads that there was one, as it already does for an image this browser no longer keeps."""
from __future__ import annotations

import json
import unittest

from serve.tests.page_in_node import NODE, play

GESTURES = r"""
  run(`sante = {model: "m", max_context: 8192, images: IMAGES}; santeLue = true; mesures = {engine: {model: SERVED}, live: {state: "idle"}};
    convs = [{id: "a", titre: "A", modifie: 1, messages: [
      {role: "user", texte: "what is it?", images: [{nom: "cat.png", image: "data:image/png;base64,AAAA"}, {nom: "old.png", image: null}], temps: 1},
      {role: "assistant", texte: "A cat.", temps: 1, meta: []}]}];
    courante = "a";`);
  await send("and its color?");
  const sent = chats()[0].body.messages;
  chats()[0].ok(answer("Grey."));
  await wait();
  return {sent, last: run("convs[0].messages.at(-1).texte"), kept: run("convs[0].messages[0].images[0].image")};
"""
IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
GONE = {"type": "text", "text": '[image "old.png": no longer kept by this browser]'}

FROZEN = r"""
  const waits = [], pill = [];
  document.hidden = false;
  ctx.poserPastille = (state, text) => pill.push(text);
  ctx.setTimeout = (f, ms) => setTimeout(f, ms > 1000 ? 1e6 : 1);
  ctx.AbortSignal = {timeout: (ms) => { waits.push(ms); return AbortSignal.timeout(5); }};                  // the page's seconds, gone at once
  ctx.fetch = (url, o = {}) => new Promise((ok, ko) => { if (o.signal) o.signal.addEventListener("abort", () => ko(o.signal.reason)); });
  run(`vue = ${JSON.stringify(VIEW)}`);
  requests(/metrics/).at(-1).ok({ok: false, status: 500, json: async () => ({})});    // the last answer; the next readings get none
  await wait(300);
  return {pill, waits: [...new Set(waits)]};
"""

CUT = r"""
  run(`sante = {model: "m", max_context: 8192}; santeLue = true; convs = []; courante = null`);
  await send("hello");
  chats()[0].ok(stream({choices: [{delta: {content: "Half a wo"}}]}, END));
  await wait();
  const m = run("convs[0].messages.at(-1)");
  return {text: m.texte, error: m.erreur ?? null, line: m.meta[0], free: run("!enCours")};
"""


@unittest.skipUnless(NODE, "node is not installed")
class AnImageInTheConversation(unittest.TestCase):
    def content(self, images: bool, served: str = "m") -> list:
        got = play(GESTURES.replace("IMAGES", json.dumps(images)).replace("SERVED", json.dumps(served)))
        self.assertEqual((got["broken"], got["last"]), ([], "Grey."))
        self.assertEqual(got["kept"], IMAGE["image_url"]["url"])           # the conversation keeps it, for a model that reads it
        self.assertEqual([m["role"] for m in got["sent"]], ["user", "assistant", "user"])
        return got["sent"][0]["content"]

    def test_a_model_that_reads_images_gets_it(self):
        self.assertEqual(self.content(True), [{"type": "text", "text": "what is it?"}, IMAGE, GONE])

    def test_a_model_that_reads_text_only_is_told(self):
        self.assertEqual(self.content(False), [{"type": "text", "text": "what is it?"},
                                               {"type": "text", "text": '[image "cat.png": this model reads text only]'}, GONE])

    def test_the_model_before_does_not_speak_for_the_one_just_chosen(self):
        self.assertEqual(self.content(False, "another")[1], IMAGE)          # /health has not been read again yet: the server says


@unittest.skipUnless(NODE, "node is not installed")
class AServerThatAnswersNoMore(unittest.TestCase):
    def test_the_pill_does_not_keep_its_last_word(self):
        """A frozen machine, a Wi-Fi link that dropped: the connection stays open and nothing comes, for minutes or for good. One reading
        waits for the one before, so the pill went on saying "Ready"."""
        for view, wait in (("discussion", 10000), ("experts", 60000)):          # the expert map is hundreds of KB: a slow link brings it, in time
            with self.subTest(view):
                got = play(FROZEN.replace("VIEW", json.dumps(view)))
                self.assertEqual((got["broken"], got["pill"], got["waits"]), ([], ["Server unreachable"], [wait]))

    def test_an_answer_cut_in_the_middle_is_not_a_finished_one(self):
        """(v0.19) The server killed, or its machine off, while it answers: for the browser the answer ends there, and the page showed it as
        one that ended by itself."""
        for end, error, line in (("cut", "The link to the server was cut before the end.", "Error"),
                                 ('{choices: [{delta: {}, finish_reason: "stop"}]}', None, "about 1 token")):
            with self.subTest(end):
                got = play(CUT.replace("END", end))
                self.assertEqual(got, {"text": "Half a wo", "error": error, "line": line, "free": True, "broken": []})


if __name__ == "__main__":
    unittest.main()
