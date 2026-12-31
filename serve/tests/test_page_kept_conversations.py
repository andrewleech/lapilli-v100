"""(Lapilli, v0.18) A message sent before the page has read what the server keeps ("Keep conversations and images on the server") is
kept too. The list, once there, took the place of whatever the page held: a conversation begun meanwhile vanished with its answer, from
the page and from the server; so did what was said in the open one while this browser's own joined the list, or while it was read."""
from __future__ import annotations

import json
import unittest

from serve.tests.page_in_node import NODE, play

OLD = {"id": "x1", "titre": "OLD", "modifie": 5, "messages": [{"role": "user", "texte": "q", "temps": 1},
                                                              {"role": "assistant", "texte": "a", "temps": 1, "meta": []}]}
GESTURES = r"""
  const server = {x1: OLD}, copy = (o) => JSON.parse(JSON.stringify(o)), print = (c) => String(JSON.stringify(c).length);
  let held = null;
  // the server's side: everything asked is answered, but one route (`but`), until it is asked again without it
  const serve = async (but = null) => {
    if (!but && held) { asked.push(held); held = null; }
    for (let k = 0; k < 8; k++) {
      for (const d of asked.splice(0)) {
        const route = (/api\/conversations\/(\w+)/.exec(d.url) || [])[1];
        if (route && route === but) held = d;
        else if (route === "list") d.ok(json({shared: true, period: "p1", rev: 11, deleted: [],
          conversations: Object.values(server).map((c) => ({id: c.id, titre: c.titre, modifie: c.modifie, empreinte: print(c)}))}));
        else if (route === "put") {
          const c = server[d.body.conversation.id] = copy(d.body.conversation);
          d.ok(json({kept: "page", rev: 12, empreinte: print(c)}));
        }
        else if (route === "get") { const l = d.body.ids.map((i) => server[i]).filter((c) => c);
          d.ok(json({conversations: l, empreintes: Object.fromEntries(l.map((c) => [c.id, print(c)])), rev: 12})); }
        else if (/chat\/completions/.test(d.url)) chat = d;
      }
      await wait(5);
    }
  };
  let chat = null;
  const metrics = (shared) => run(`Partage.mesures({shared: ${shared}, period: "p1", rev: 10})`);
  const say = async (text) => { await send(text); chat = chats()[0]; }, end = async () => { chat.ok(answer("The answer.")); await wait(); };
  run(`sante = {model: "m", max_context: 8192}; santeLue = true;`);
  if (WHEN === "before the first reading") { await say("hello"); await end(); metrics(true); }
  else if (WHEN === "the switch went off since") { await say("hello"); await end(); metrics(false); }
  else { metrics(true); await serve(BUT); await say("hello"); await serve(); await end(); }
  await serve();
  metrics(WHEN !== "the switch went off since");                            // the next reading changes nothing
  await serve();
  const texts = (c) => (c ? c.messages.map((m) => m.texte) : null), of = (l) => l.find((c) => c.messages.some((m) => m.texte === "hello"));
  const own = JSON.parse(stock["lapilli.conversations"] || "[]");
  return {page: texts(of(run("convs"))), open: run("courante") === (of(run("convs")) || {}).id, server: texts(of(Object.values(server))),
          browser: texts(of(own)), old: texts(server.x1).length};
"""

NOT_THERE = r"""
  const sent = [], said = [], annonce = ctx.annonce;
  let there = true;                                                         // the server has it
  const serve = async () => {
    for (let k = 0; k < 8; k++) {
      for (const d of asked.splice(0)) {
        const route = (/api\/conversations\/(\w+)/.exec(d.url) || [])[1];
        if (route === "list") d.ok(json({shared: true, period: "p1", rev: there ? 11 : 21, deleted: there ? [] : DELETED,
          conversations: there ? [{id: "x1", titre: "OLD", modifie: 5, empreinte: "e"}] : []}));
        else if (route === "get") d.ok(json({conversations: [OLD], empreintes: {x1: "e"}, rev: 11}));
        else if (route === "put") { sent.push(d.body.conversation); d.ok(json({kept: "page", rev: 22, empreinte: "e"})); }
      }
      await wait(5);
    }
  };
  ctx.annonce = (...x) => { said.push(x[1]); return annonce(...x); };
  const reading = async (rev) => { run(`Partage.mesures({shared: true, period: "p1", rev: ${rev}})`); await serve(); return run("convs.map((c) => c.messages.length)"); };
  const before = await reading(10);
  there = false; said.length = 0;
  return {before, after: await reading(20), sent: sent.map((c) => c.messages.length), said};
"""

AWAY = r"""
  const server = {x1: OLD}, copy = (o) => JSON.parse(JSON.stringify(o)), print = (c) => String(JSON.stringify(c).length), merges = [];
  let away = false, rev = 11, chat = null;
  const serve = async () => {
    for (let k = 0; k < 8; k++) {
      for (const d of asked.splice(0)) {
        const route = (/api\/conversations\/(\w+)/.exec(d.url) || [])[1], c = d.body && d.body.conversation;
        if (/chat\/completions/.test(d.url)) chat = d;
        else if (!route) continue;
        else if (away) d.ok(Promise.reject(new TypeError("Failed to fetch")));
        else if (route === "list") d.ok(json({shared: true, period: "p1", rev, deleted: [],
          conversations: Object.values(server).map((x) => ({id: x.id, titre: x.titre, modifie: x.modifie, empreinte: print(x)}))}));
        else if (route === "get") d.ok(json({conversations: [server.x1], empreintes: {x1: print(server.x1)}, rev}));
        else if (route === "put") {                                         // as serve/page_conversations.py: put()
          merges.push(!!d.body.merge);
          if (d.body.merge && server[c.id].modifie >= c.modifie) d.ok(json({kept: "server", rev}));
          else { server[c.id] = copy(c); d.ok(json({kept: "page", rev: ++rev, empreinte: print(c)})); }
        }
      }
      await wait(5);
    }
  };
  const reading = async () => { run(`Partage.mesures({shared: true, period: "p1", rev: ${rev}})`); await serve(); };
  run(`sante = {model: "m", max_context: 8192}; santeLue = true;`);
  await reading();
  await send("hello"); await serve();
  away = true;
  chat.ok(answer("The answer.")); await wait(); await serve();
  const lost = server.x1.messages.map((m) => m.texte).includes("The answer.");
  away = false; merges.length = 0;
  MEANWHILE;
  await reading(); await reading();                                          // it answers again; the next reading has nothing left to do
  return {lost, merges, server: server.x1.messages.at(-1).texte, page: run("convs[0].messages.at(-1).texte")};
"""


@unittest.skipUnless(NODE, "node is not installed")
class TheServerIsAwayWhenAnAnswerEnds(unittest.TestCase):
    def go(self, meanwhile: str) -> dict:
        got = play(AWAY.replace("OLD", json.dumps(OLD), 1).replace("MEANWHILE", meanwhile), {"partage-actif": True, "partage-periode": "p1", "courante": "x1"})
        self.assertEqual((got.pop("broken"), got.pop("lost")), ([], False))
        return got

    def test_the_answer_goes_when_it_is_back(self):
        """(v0.19) Restarted while an answer ended, the server never got it, unless something else changed in the conversation: another
        device, or this browser once closed, had the question alone."""
        for meanwhile in ("", "rev = 40"):                                  # the same server, or one that has started again
            with self.subTest(meanwhile):
                self.assertEqual(self.go(meanwhile), {"merges": [True], "server": "The answer.", "page": "The answer."})

    def test_what_another_device_wrote_since_is_not_written_over(self):
        there = 'server.x1.modifie = Date.now() + 9999; server.x1.messages.push({role: "user", texte: "from the phone", temps: 1}); rev = 40'
        self.assertEqual(self.go(there), {"merges": [True], "server": "from the phone", "page": "The answer."})


@unittest.skipUnless(NODE, "node is not installed")
class OpenHereAndNoLongerThere(unittest.TestCase):
    def go(self, deleted: list) -> tuple:
        got = play(NOT_THERE.replace("DELETED", json.dumps(deleted)).replace("OLD]", json.dumps(OLD) + "]"),
                   {"partage-actif": True, "partage-periode": "p1", "courante": "x1"})
        self.assertEqual((got["broken"], got["before"]), ([], [2]))
        return got["after"], got["sent"], got["said"]

    def test_deleted_on_another_device_it_goes(self):
        self.assertEqual(self.go(["x1"]), ([], [], ["Conversation deleted on another device"]))

    def test_lost_by_the_server_it_goes_back_there(self):
        """A server that starts again after a power cut may not read the file it was writing: the page had the only copy left, and threw it
        away as "deleted on another device"."""
        self.assertEqual(self.go([]), ([2], [2], []))


@unittest.skipUnless(NODE, "node is not installed")
class SentBeforeTheListIsThere(unittest.TestCase):
    def go(self, when: str, but: str = "", stock: dict | None = None) -> dict:
        script = GESTURES.replace("OLD", json.dumps(OLD), 1).replace("WHEN", json.dumps(when)).replace("BUT", json.dumps(but))
        got = play(script, stock or {"partage-actif": True, "partage-periode": "p1", "courante": "x1"})
        self.assertEqual(got.pop("broken"), [])
        return got

    def test_a_conversation_begun_meanwhile_is_kept(self):
        for when, but in (("before the first reading", ""), ("while the list is read", "list"), ("while the open one is read", "get")):
            with self.subTest(when):
                self.assertEqual(self.go(when, but), {"page": ["hello", "The answer."], "open": True, "server": ["hello", "The answer."],
                                                      "browser": None, "old": 2})

    def test_it_stays_in_the_browser_when_the_server_no_longer_keeps_them(self):
        self.assertEqual(self.go("the switch went off since"), {"page": ["hello", "The answer."], "open": True, "server": None,
                                                                "browser": ["hello", "The answer."], "old": 2})

    def test_one_that_goes_on_while_this_browsers_own_join_is_sent_again(self):
        whole = ["q", "a", "hello", "The answer."]
        got = self.go("while its own join", "put", {"conversations": [OLD], "courante": "x1"})
        self.assertEqual(got.pop("browser")[:3], whole[:3])                 # its own list, as it was when the server's took over
        self.assertEqual(got, {"page": whole, "open": True, "server": whole, "old": 4})


if __name__ == "__main__":
    unittest.main()
