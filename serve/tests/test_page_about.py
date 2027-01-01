"""(Lapilli, v0.18) The About window, in node over a stub DOM (serve/tests/page_in_node.py)."""
from __future__ import annotations

import json
import unittest

from serve.tests.page_in_node import NODE, play

COPY = r"""
  // a page opened by plain http from another device: no clipboard API; under an open window, the rest of the page is inert
  const page = {in: []}, dialog = {in: []}, button = {focus() { document.activeElement = this; }, querySelector: () => null,
    closest: (what) => (OPEN && what === "dialog" ? dialog : null)};
  let clipboard = "before", said = null;
  for (const box of [page, dialog]) box.appendChild = (e) => { box.in.push(e); };
  document.body = page; document.activeElement = button;
  document.createElement = () => ({style: {}, setAttribute() {}, remove() {},
    select() { if ((OPEN ? dialog : page).in.includes(this)) document.activeElement = this; }});
  document.execCommand = () => {                                            // it says true with nothing selected too
    if (WORKS && document.activeElement !== button) clipboard = document.activeElement.value;
    return WORKS;
  };
  ctx.annonce = (kind) => { said = kind; };
  await ctx.copier("http://10.0.0.2:8080/v1", button);
  return {clipboard, said, focus: document.activeElement === button};
"""

READ = r"""
  const part = (html) => ({html, isEqualNode: (other) => !!other && other.html === html, remove() {}}),
    list = () => ({childNodes: [], cloneNode: list, append(...x) { this.childNodes = [...this.childNodes, ...x]; },
                   set innerHTML(html) { this.childNodes = html.split(/(?=<d[td]>)/).map(part); }}),
    facts = elements["faits-api"] = list(), again = () => { ctx.dessinerApropos({engine: {model: "m"}}); return [...facts.childNodes]; };
  const first = again(), second = again();
  return {addresses: first.filter((x) => x.html.includes("data-copier")).length, the_same_elements: second.every((x, i) => x === first[i])};
"""

# a page opened on a section whose card comes later: the section shown, the address, what the browser keeps
OBSERVED = r"""
  c.MutationObserver = function (f) { c.changed = f; return {observe() {}}; };
  c.history.replaceState = (a, b, url) => { c.location.hash = url.slice(url.indexOf("#")); };
  const card = (id, hidden) => (document.getElementById("rub-" + id).children = [{hidden, classList: {contains: () => true}}])[0];
  card("moteur", false); c.voice = card("voix", true);
  for (const id of ["moteur", "voix"]) {
    document.getElementById("rub-" + id).classList = {toggle(_, on) { if (on) c.shown = id; }};
    document.getElementById("ap-r-" + id).addEventListener = (_, f) => { c["click_" + id] = f; };
  }
  c.location.hash = "#apropos/voix";
"""
SECTION = r"""
  const at = () => [ctx.shown, ctx.location.hash, JSON.parse(stock["lapilli.apropos.rubrique"])], meanwhile = at();
  ctx.voice.hidden = false; ctx.changed();
  const then = at();
  ctx.click_moteur();
  return {meanwhile, then, chosen: at()};
"""

# what the page writes in an element it finds by its name: its words, its HTML, its children
WRITTEN = r"""
  c.written = [];
  const find = document.getElementById, seen = {};
  document.createTextNode = (words) => ({textContent: words});
  document.getElementById = (id) => (seen[id] ??= new Proxy(find(id), {
    set(el, k, value) { if (k === "textContent" || k === "innerHTML") c.written.push(id); el[k] = value; return true; },
    get(el, k) { return k !== "replaceChildren" ? el[k] : (...x) => { c.written.push(id); el.textContent = x.map((y) => y.textContent).join(""); }; },
  }));
"""
SECONDS = r"""
  const found = document.getElementById;                                    // the page's own, that notes what is written
  found("d-liste").children = [{dataset: {cle: "temperature"}, querySelector: found}];
  run(`mesures = {live: {state: "idle"}, engine: {model: "m"}}; reglagesMoteur = {supported: true, state: {status: "ok"},
    context: {value: 8192, serving: 4096, choices: [8192], source: FROM}, vision: {value: "on", available: true, source: FROM},
    drafts: {value: "on", available: true, source: FROM}, lora: {available: false, why_not: "no"},
    defaults: [{key: "temperature", source: FROM === "page" ? "page" : "launch", value: 0.5}]}`);
  const read = () => { ctx.written.length = 0; run("dessinerReglagesMoteur(); dessinerApropos(mesures)"); return [...new Set(ctx.written)]; };
  return {written_at_first: read().length > 8, then: read()};
"""


@unittest.skipUnless(NODE, "node runs the page")
class ItsWords(unittest.TestCase):
    def test_the_same_words_are_not_written_again_every_second(self):
        """Written again all the same, they let go of a selection, and Safari took the window back up: the end of a section could not be read."""
        for source in ("page", "command line"):
            with self.subTest(source=source):
                self.assertEqual(play(SECONDS.replace("FROM", json.dumps(source)), before=WRITTEN), {"written_at_first": True, "then": [], "broken": []})


@unittest.skipUnless(NODE, "node runs the page")
class ItsSection(unittest.TestCase):
    def test_a_second_reload_comes_back_to_the_same_one(self):
        """Voice has its cards a moment after the window is open: "Model and engine", shown meanwhile, took its place in the address."""
        self.assertEqual(play(SECTION, {"apropos.rubrique": "voix"}, ("lapilli-apropos.js",), OBSERVED),
                         {"meanwhile": ["moteur", "#apropos/voix", "voix"], "then": ["voix", "#apropos/voix", "voix"],
                          "chosen": ["moteur", "#apropos/moteur", "moteur"], "broken": []})


@unittest.skipUnless(NODE, "node runs the page")
class ItsCopyButtons(unittest.TestCase):
    def test_they_copy_from_another_device_too(self):
        """They said "Copied to the clipboard", and the clipboard still held what was there before."""
        for is_open in (True, False):
            for works in (True, False):
                with self.subTest(in_the_window=is_open, the_browser_lets_it=works):
                    got = play(COPY.replace("OPEN", json.dumps(is_open)).replace("WORKS", json.dumps(works)))
                    self.assertEqual(got, {"clipboard": "http://10.0.0.2:8080/v1" if works else "before", "said": "succes" if works else "erreur",
                                           "focus": True, "broken": []})

    def test_they_stay_from_one_reading_to_the_next(self):
        """Drawn again every second: a click begun on one ended on another and went nowhere, a selected address was let go."""
        self.assertEqual(play(READ), {"addresses": 3, "the_same_elements": True, "broken": []})


if __name__ == "__main__":
    unittest.main()
