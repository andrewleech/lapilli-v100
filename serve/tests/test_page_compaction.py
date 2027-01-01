"""(Lapilli, v0.18) A message that waits for a summary is sent once the summary is written, whatever is clicked meanwhile. Another
conversation could be opened, begun or the same one deleted while the page summarized one: the message then never left, and the page
stayed "writing" until it was reloaded (its Stop button had nothing to stop)."""
from __future__ import annotations

import unittest

from serve.tests.page_in_node import NODE, play

GESTURES = r"""
  run(`sante = {model: "m", max_context: 8192}; santeLue = true;
    const turn = (i) => [{role: "user", texte: "q" + i, temps: 1}, {role: "assistant", texte: "a" + i, ecrits: 1500, lus: 1000 + 1200 * i, temps: 1, meta: []}];
    convs = [{id: "a", titre: "A", modifie: 2, messages: [1, 2, 3, 4, 5].flatMap(turn)}, {id: "b", titre: "B", modifie: 1, messages: turn(1)}];
    courante = "a"; const a = convs[0];`);
  await send("and then?");
  const summary = {asked: chats().length, writing: run("!!compactage")};
  run(CLICK);                                                               // while the summary is being written
  chats()[0].ok(SUMMARY);
  await wait();
  for (const d of requests(/tokenize/)) d.ok(json({tokens: [1, 2]}));
  await wait();
  const sent = chats().length - 1;
  if (sent) chats()[1].ok(answer("The answer."));
  await wait();
  return {summary, sent, stuck: run("!!enCours || !!compactage"), last: run("a.messages.at(-1).texte"), open: run("courante"),
          compacted: run("a.messages.filter(estNoeud).length")};
"""


@unittest.skipUnless(NODE, "node is not installed")
class WhileASummaryIsWritten(unittest.TestCase):
    def test_the_message_is_sent_and_the_page_is_free_again(self):
        for click in ("", 'choisirConv("b")', "nouvelleConv()", 'supprimerConv("a")', 'supprimerConv("b")',
                      'courante = "b"; dessinerFil()'):                    # the last: a deletion's "Undo" opens its conversation again
            with self.subTest(click):
                got = play(GESTURES.replace("CLICK", repr(click)).replace("SUMMARY", 'answer("A summary.")'))
                self.assertEqual(got.pop("summary"), {"asked": 1, "writing": True})
                self.assertEqual(got, {"sent": 1, "stuck": False, "last": "The answer.", "broken": [], "compacted": 1,
                                       "open": "b" if click.startswith("courante") else "a"})

    def test_half_a_summary_is_no_summary(self):
        """(v0.19) The link cut while it is written: the first words of a summary stood for the whole conversation from then on."""
        got = play(GESTURES.replace("CLICK", '""').replace("SUMMARY", 'stream({choices: [{delta: {content: "They spoke of"}}]}, cut)'))
        self.assertEqual((got["compacted"], got["stuck"], got["broken"]), (0, False, []))


if __name__ == "__main__":
    unittest.main()
