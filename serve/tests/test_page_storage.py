"""(Lapilli, v0.18) The page in a browser that blocks its storage (cookies refused, some private windows), or has no room left."""
from __future__ import annotations

import json
import subprocess
import unittest

from serve.tests.page_in_node import NODE, WEB, play

BEGIN = r"""
  const said = [], annonce = ctx.annonce, shut = () => { throw Object.assign(new Error("The operation is insecure."), {name: "SecurityError"}); };
  const full = (room) => (k, v) => { if (v.length > room) throw Object.assign(new Error("full"), {name: "QuotaExceededError"}); stock[k] = v; };
  const ask = async (text) => { const n = chats().length; await send(text); chats()[n].ok(answer("Yes.")); await wait(); };
  const list = () => run("convs.map((c) => c.titre)");
  ctx.annonce = (...x) => { said.push(x[1]); return annonce(...x); };
  run(`sante = {model: "m", max_context: 8192, images: true}; santeLue = true;`);
  const photos = (n, size) => run(`pieces = [...Array(${n})].map((_, i) => ({nom: i + ".jpg", image: "data:image/jpeg;base64," + "A".repeat(${size}), l: 1, h: 1}))`);
  const kinds = (c) => c.body.messages.filter((m) => m.role === "user").map((m) => (Array.isArray(m.content) ? m.content.map((p) => p.type) : "text"));
"""
BLOCKED = BEGIN + r"""
  Object.assign(ctx.localStorage, {getItem: shut, setItem: shut});
  run("memoire.lire('cle', '')");                                           // the page's first reading says it
  elements["cle-api"].value = "secret"; elements["cle-api"].onchange();
  said.length = 0;
  for (const t of ["one", "two", "three"]) { run("nouvelleConv()"); await ask(t); }
  photos(1, 900);
  await ask("what is it?");
  run("Partage.dessiner()");
  return {list: list(), sent: kinds(chats().at(-1)), key: run("entetes().Authorization"), said, note: elements["convs-note"].textContent};
"""
FULL = BEGIN + r"""
  ctx.localStorage.setItem = full(ROOM);
  photos(3, 1500);
  await ask("look");
  await ask("and now?");
  const kept = JSON.parse(stock["lapilli.conversations"] || "[]").flatMap((c) => c.messages[0].images.map((i) => !!i.image));
  return {sent: kinds(chats().at(-1)), shown: run("convs[0].messages[0].images.map((i) => !!i.image)"), kept, said};
"""
# two conversations, then so much room left beside them
FEW = BEGIN + r"""
  for (const t of ["one", "two"]) { run("nouvelleConv()"); await ask(t); }
  const room = (more) => { ctx.localStorage.setItem = full(stock["lapilli.conversations"].length + more); }, name = (c) => c.titre + " " + c.messages.length;
  const here = () => ({shown: run("convs").map(name), kept: JSON.parse(stock["lapilli.conversations"]).map(name)});
"""
# what another tab of this browser does, with the list it knows: each one writes the whole of its own
TABS = BEGIN + r"""
  const tab = (key, value, from = " ") => {                                   // this page's list begins with a space
    const newValue = stock["lapilli." + key] = (key === "conversations" ? from : "") + JSON.stringify(value);
    listeners.storage?.at(-1)({key: "lapilli." + key, newValue});
  };
  const old = (list) => tab("conversations", list, "");                       // that of v0.17 does not
  const written = [], set = ctx.localStorage.setItem;
  ctx.localStorage.setItem = (k, v) => { set(k, v); if (k === "lapilli.conversations") written.push(v[0]); };
  const kept = () => JSON.parse(stock["lapilli.conversations"]), theirs = (id, modifie = Date.now() + 1000, texte = id) =>
    ({id, titre: id, modifie, messages: [{role: "user", texte, images: [], fichiers: []}]});
  const texts = (id) => run(`convs.find((c) => c.id === ${JSON.stringify(id)}).messages.map((m) => m.texte)`);
  await ask("mine");
  const mine = kept()[0], more = {...mine, modifie: mine.modifie + 500, messages: [...mine.messages, {role: "user", texte: "there", images: [], fichiers: []}]};
"""
# the language button, then the page it opens: lapilli-langue.js alone, in a page that is nothing but its two buttons
LANGUAGE = r"""
const vm = require("vm"), src = require("fs").readFileSync(process.argv[1] + "/lapilli-langue.js", "utf8");
const page = (hash) => {
  const buttons = ["en", "fr"].map((v) => ({dataset: {v}, setAttribute() {}, addEventListener(_, f) { this.click = f; }}));
  const c = {location: {hash, pathname: "/", search: "", reload() { c.again = c.location.hash; }}, history: {replaceState() {}},
    document: {documentElement: {dataset: {theme: "dark"}}, querySelectorAll: () => [], getElementById: () => ({querySelectorAll: () => buttons})}};
  Object.defineProperty(c, "localStorage", {get() { throw new Error("blocked"); }});
  vm.runInContext(src, vm.createContext(c));
  return {c, buttons, language: vm.runInContext("LANGUE", c), theme: c.document.documentElement.dataset.theme};
};
const first = page(""), out = [first.language];
first.buttons[1].click();
const then = page(first.c.again || "");
process.stdout.write(JSON.stringify([...out, first.c.again, then.language, then.theme]));
"""


@unittest.skipUnless(NODE, "node runs the page")
class Blocked(unittest.TestCase):
    def test_nothing_is_lost_while_the_page_is_open(self):
        """Each writing failed as on a full storage: the page removed every image, then every conversation but one, to make room."""
        got = play(BLOCKED)
        self.assertEqual(got, {"list": ["three", "two", "one"], "sent": ["text", ["text", "image_url"]], "key": "Bearer secret",
                               "said": ["Conversations not kept"], "note": "Only until this page closes: this browser blocks storage.",
                               "broken": []})

    def test_the_language_button_works(self):
        r = subprocess.run([NODE, "-e", LANGUAGE, str(WEB)], capture_output=True, text=True, timeout=30)
        self.assertEqual((r.stderr, json.loads(r.stdout or "null")), ("", ["en", "#sure/fr/dark", "fr", "dark"]))


@unittest.skipUnless(NODE, "node runs the page")
class Full(unittest.TestCase):
    def test_the_model_gets_every_image_just_sent(self):
        """The ones the browser had no room for were removed from the message itself, before it was sent: of six photos the model saw four."""
        for room, kept, said in ((4000, [False, True, True], ["Images removed from the browser"]),
                                 (300, [], ["Browser storage full"])):
            with self.subTest(room=room):
                got = play(FULL.replace("ROOM", str(room)))
                self.assertEqual(got, {"sent": [["text"] + ["image_url"] * 3, "text"], "shown": [True] * 3, "kept": kept, "said": said, "broken": []})

    def test_one_that_has_no_room_takes_none_from_the_others(self):
        """Too long by itself for what was left, it had all the others removed and was not kept either; the next one was then kept alone."""
        got = play(FEW + """
          room(900);
          await ask("long" + "x".repeat(5000));                              // the conversation "two" goes on, too long to be kept
          const grown = here();
          run("nouvelleConv()"); await ask("three");
          return {grown, then: here(), said, reload: run("memoire.rechargee(Partage)")};""")
        self.assertEqual(got, {"reload": "Browser storage is full: reloading loses what it could not keep.",      # said also when the others were kept
                               "grown": {"shown": ["two 4", "one 2"], "kept": ["two 2", "one 2"]},
                               "then": {"shown": ["three 2", "two 4", "one 2"], "kept": ["three 2", "two 2", "one 2"]},
                               "said": ["Browser storage full"], "broken": []})

    def test_the_oldest_give_their_place_to_one_that_fits(self):
        got = play(FEW + """
          room(20);
          run("nouvelleConv()"); await ask("three");
          return {...here(), said};""")
        self.assertEqual(got, {"shown": ["three 2", "two 2"], "kept": ["three 2", "two 2"], "said": ["Made room in the browser"], "broken": []})


@unittest.skipUnless(NODE, "node runs the page")
class Typed(unittest.TestCase):
    def test_what_is_typed_outlives_a_reload(self):
        """F5, or the page's own "Reload" when it was updated, left the field empty."""
        got = play("""
          const typed = () => { for (const f of listeners.pagehide || []) f({}); return ctx.tab["lapilli.saisie"]; };
          const found = elements.saisie.value;
          elements.saisie.value = "and then"; const left = typed();
          await send("and then");
          return {found, left, sent: typed()};""",
                   before='c.tab = {"lapilli.saisie": "one\\ntwo"}; c.sessionStorage = {getItem: (k) => c.tab[k] ?? null, setItem(k, v) { c.tab[k] = v; }};')
        self.assertEqual(got, {"found": "one\ntwo", "left": "and then", "sent": "", "broken": []})


@unittest.skipUnless(NODE, "node runs the page")
class TwoTabs(unittest.TestCase):
    """Each tab wrote the list it had read as it opened: the last one to write dropped the conversations begun in the others."""

    def go(self, gestures: str, stock: dict | None = None) -> dict:
        got = play(TABS + gestures, stock)
        self.assertEqual(got.pop("broken"), [])
        return got

    def test_what_each_one_began_is_kept(self):
        got = self.go("""
          tab("conversations", [theirs("theirs")]);
          const seen = list();
          run("nouvelleConv()"); await ask("again");
          return {seen, kept: kept().map((c) => c.titre).sort()};""")
        self.assertEqual(got, {"seen": ["theirs", "mine"], "kept": ["again", "mine", "theirs"]})

    def test_one_gone_on_in_another_tab_goes_on_here(self):
        got = self.go("""
          tab("conversations", [more]);
          const then = texts(mine.id);
          tab("conversations", [{...mine, messages: []}]);                   // written by one that had not heard yet
          return {then, still: texts(mine.id)};""")
        self.assertEqual(got, {"then": ["mine", "Yes.", "there"], "still": ["mine", "Yes.", "there"]})

    def test_the_one_being_written_here_is_left_alone(self):
        got = self.go("""
          await send("and?");
          tab("conversations", [more]); tab("supprimee", {id: mine.id, t: 1});
          chats()[1].ok(answer("So.")); await wait();
          return {here: texts(mine.id), kept: kept()[0].messages.map((m) => m.texte)};""")
        self.assertEqual(got, {"here": ["mine", "Yes.", "and?", "So."], "kept": ["mine", "Yes.", "and?", "So."]})

    def test_one_deleted_in_any_tab_does_not_come_back(self):
        got = self.go("""
          tab("conversations", [theirs("theirs"), mine]);
          tab("supprimee", {id: mine.id, t: 1});
          const there = [list(), said.splice(0), run("courante")];
          run("supprimerConv('theirs')");
          return {there, here: list(), told: JSON.parse(stock["lapilli.supprimee"]).id};""")
        self.assertEqual(got, {"there": [["theirs"], ["Conversation deleted in another tab"], None], "here": [], "told": "theirs"})

    def test_a_page_come_back_to_reads_them_again(self):
        got = self.go("""
          stock["lapilli.conversations"] = JSON.stringify([theirs("theirs")]);
          const back = (persisted) => { listeners.pageshow?.at(-1)({persisted}); return list(); };
          return {opened: back(false), back: back(true)};""")
        self.assertEqual(got, {"opened": ["mine"], "back": ["theirs", "mine"]})

    def test_a_page_of_v0_17_still_open_drops_none(self):
        """It hears nothing of the others: what was begun or went on here was gone from the browser once this tab closed."""
        got = self.go("""
          written.length = 0;
          old([theirs("theirs")]);
          const begun = kept().map((c) => c.titre);
          old([theirs("theirs"), {...mine, messages: [], modifie: 1}]);
          const on = kept().find((c) => c.id === mine.id).messages.length, answers = written.splice(0);
          tab("conversations", [theirs("theirs"), mine]);                      // this version's is not answered: never a loop
          const none = written.splice(0);
          stock["lapilli.conversations"] = JSON.stringify([theirs("aside")]);  // written while this page was put aside
          listeners.pageshow?.at(-1)({persisted: true});
          return {begun, on, answers, none, aside: kept().map((c) => c.titre).sort()};""")
        self.assertEqual(got, {"begun": ["theirs", "mine"], "on": 2, "answers": [" ", " "], "none": [], "aside": ["aside", "mine", "theirs"]})

    def test_no_room_for_both_lists_loses_nothing_more(self):
        got = self.go("""
          const room = JSON.stringify([theirs("theirs")]).length + 40;
          ctx.localStorage.setItem = full(room);
          old([theirs("theirs")]);
          return {kept: kept().map((c) => c.titre), here: list(), said};""")
        self.assertEqual(got, {"kept": ["theirs"], "here": ["theirs", "mine"], "said": []})

    def test_no_room_for_the_images_loses_no_conversation(self):
        """The two lists were written with the images this browser had already left out, so not at all."""
        got = self.go("""
          ctx.localStorage.setItem = full(4000);
          photos(3, 1300); await ask("look");                                  // the first one stays out of what is kept
          old([theirs("theirs")]);
          return {kept: kept().map((c) => c.titre), said};""")
        self.assertEqual(got, {"kept": ["theirs", "mine"], "said": ["Images removed from the browser"]})

    def test_one_too_long_to_keep_does_not_lose_the_others(self):
        """The two lists were written with the conversation that has no room, so not at all: its last kept version goes in its place."""
        got = self.go("""
          run("nouvelleConv()"); await ask("other");
          ctx.localStorage.setItem = full(stock["lapilli.conversations"].length + 900);
          await ask("long" + "x".repeat(5000));
          old([theirs("theirs")]);
          return {kept: kept().map((c) => c.titre + " " + c.messages.length)};""")
        self.assertEqual(got, {"kept": ["theirs 1", "other 2", "mine 2"]})

    def test_one_deleted_here_does_not_come_back_with_its_list(self):
        got = self.go("""
          const all = [theirs("theirs", 5), theirs("on", 5), theirs("undone", 5), mine], read = () => run("memoire.conversations().liste").map((c) => c.titre);
          tab("conversations", all);
          for (const id of ["theirs", "on", "undone"]) run(`supprimerConv("${id}")`);
          run("memoire.supprimee('undone', false)");                           // what Undo does
          stock["lapilli.conversations"] = JSON.stringify(all);
          const opened = read();                                               // by a page that opens then
          old([theirs("theirs", 5), theirs("on"), mine]);                      // one of them went on in that tab since
          return {opened, here: list(), kept: kept().map((c) => c.titre)};""")
        self.assertEqual(got, {"opened": ["undone", "mine"], "here": ["on", "mine"], "kept": ["on", "mine"]})

    def test_none_of_it_when_the_server_keeps_them(self):
        self.assertEqual(play(TABS.split("  await ask(")[0] + """
          tab("conversations", [theirs("theirs")]);
          old([theirs("theirs")]);
          return {list: list(), written};""", {"partage-actif": True}), {"list": [], "written": [], "broken": []})


if __name__ == "__main__":
    unittest.main()
