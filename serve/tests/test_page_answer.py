"""(Lapilli, v0.18) What a model has written stays the same elements in the page while the rest of it comes."""
from __future__ import annotations

import json
import unittest

from serve.tests.page_in_node import NODE, play

BLOCKS = r"""
  class Part {                                                              // what is written, as a browser would hold it: an element (its tag), or words
    constructor(tag, data) { Object.assign(this, {tag, data, childNodes: [], className: "", dataset: {}, scrollHeight: 0, scrollTop: 0, clientHeight: 0}); }
    get name() { return this.tag ? this.tag.match(/\w+/)[0] : ""; }
    get closed() { return /^(br|hr|wbr|img)$/.test(this.name) || this.tag.endsWith("/>"); }
    get inside() { return this.childNodes.map((x) => x.html).join(""); }
    get html() { return this.data ?? (this.className && "|") + this.tag + this.inside + (this.closed ? "" : `</${this.name}>`); }
    get textContent() { return this.html.replace(/<[^>]*>/g, ""); }
    get classList() { return {add: (x) => { this.className = x; }, remove: () => { this.className = ""; }}; }
    set innerHTML(html) {
      let at = this; this.childNodes = [];
      for (const x of html.match(/<[^>]*>|[^<]+/g) || []) {
        if (x.startsWith("</")) { at = at.box; continue; }
        const part = x[0] === "<" ? new Part(x) : new Part(null, x);
        at.append(part); if (part.tag && !part.closed) at = part;
      }
    }
    append(x) { x.remove(); x.box = this; this.childNodes = [...this.childNodes, x]; }
    remove() { if (this.box) this.box.childNodes = this.box.childNodes.filter((x) => x !== this); }
    replaceWith(x) { x.box = this.box; this.box.childNodes = this.box.childNodes.map((y) => (y === this ? x : y)); }
    removeAttribute() {}
    replaceData(at, count, words) { this.data = this.data.slice(0, at) + words + this.data.slice(at + count); }
    getAnimations() { return this.querySelectorAll(".").map(() => ({set currentTime(t) { lit.push(t); }})); }   // the cursor's blink
    cloneNode() { return new Part(this.tag, this.data); }
    isEqualNode(other) { return !!other && other.html === this.html; }
    get children() { return this.childNodes.filter((x) => x.tag); }
    all() { return this.childNodes.flatMap((x) => [x, ...x.all()]); }
    querySelectorAll(what) { return this.all().filter((x) => (what[0] === "." ? x.className : what.split(", ").includes(x.name))); }
  }
  const box = new Part("<div>"), seen = [], cursors = [], lit = [], first = () => box.all().find((x) => (x.data || "").includes("first")),
    fold = {dataset: {}, open: true, querySelector: (what) => (what === ".outil__corps" ? box : new Part("<div>"))},
    parts = {".reponse": new Part("<div>"), "details.reflexion": fold, ".outils": {children: [], appendChild() { this.children.push(fold); }}, [WHERE]: box};
  ctx.elementMessage = () => ({dataset: {}, classList: {toggle() {}}, querySelectorAll: () => [],
    querySelector: (what) => (parts[what] ??= ctx.document.createElement("p"))});
  run("sante = {model: 'm', max_context: 8192}; santeLue = true;");
  const piece = (delta, finish_reason = null) => new TextEncoder().encode(`data: ${JSON.stringify({choices: [{delta, finish_reason}]})}\n\n`);
  const pieces = PIECES.map((x) => piece(x)).concat(piece({}, "stop"));
  await send("Write it");
  chats()[0].ok({ok: true, status: 200, body: {getReader: () => ({read: async () => {
    await wait(100); if (first()) seen.push(first()); cursors.push(box.querySelectorAll(".").length);
    return pieces.length ? {value: pieces.shift(), done: false} : {done: true};
  }})}});
  await wait(1200);
  const m = run("convs[0].messages[1]");
  return {found: seen.length > 2, the_same_since_it_came: seen.every((x) => x === first()), one_cursor: Math.max(...cursors) <= 1, whole: WHOLE, LIT};
"""
STAYS = {"found": True, "the_same_since_it_came": True, "one_cursor": True, "whole": True, "broken": []}


def written(where: str, pieces: str, whole: str, lit: str = "") -> dict:
    """A model writes `pieces`: is what holds the word "first" the same in the page until the end, and is all of it there?"""
    script = BLOCKS.replace("WHERE", f'"{where}"').replace("PIECES", pieces).replace("WHOLE", whole).replace("LIT", lit)
    return play(script, scripts=("marked.umd.js", "highlight.min.js"))


@unittest.skipUnless(NODE, "node runs the page")
class WhatIsWritten(unittest.TestCase):
    """All of it was drawn again with every few words: its copy buttons and links heard no click, and a selection was lost at once."""

    def test_a_block_of_the_answer_stays(self):
        pieces = r'["Here:\n\n```js\nlet first = 1;\n```\n\n", "One", " more.\n\n", "The", " end."].map((content) => ({content}))'
        self.assertEqual(written(".reponse", pieces, 'box.inside === run("enHtml")(m.texte)'), STAYS)

    def test_what_is_finished_stays_in_the_block_being_written(self):
        """A list, a table, a code or a paragraph is one block: with it, all that was finished in it was drawn again."""
        for name, text in {"an item of a list": ["- the first, `with code`\n- One", " more\n", "- The", " end"],
                           "a line of a table": ["| A | B |\n|---|---|\n| first | 1 |\n| One", " more | 2 |\n", "| The", " end | 3 |"],
                           "the words before a code": ["The first words.\n\n```js\nlet a = 1;\n", "let b", " = 2;\n", "```"],
                           "the start of a paragraph": ["The first words,", " one", " more,", " and the end."],
                           "the words before a bold one": ["The first words. One **mo", "re** and", " the end."]}.items():
            with self.subTest(name):
                self.assertEqual(written(".reponse", json.dumps(text) + ".map((content) => ({content}))", 'box.inside === run("enHtml")(m.texte)'), STAYS)

    def test_the_cursor_stays_lit_while_the_words_come(self):
        """The words come many times a second, behind the same element: its blink starts again with each drawing."""
        pieces = '["The first words,", " one", " more,", " and the end."].map((content) => ({content}))'
        self.assertEqual(written(".reponse", pieces, "true", "lit: lit.length >= 4 && lit.every((t) => t === 0)"), {**STAYS, "lit": True})

    def test_a_block_in_arabic_goes_the_way_of_its_words(self):
        """Nothing said so: it stood on the left, the full stop on the wrong side, and a Latin word turned the sentence round."""
        pieces = json.dumps(["The first.\n\n- \u0646\u0642\u0637\u0629, with `code`\n\n  \u0627\u062b\u0646\u0627\u0646\n\n", "One more.\n\n",
                             "> \u05de\u05e9\u05e4\u05d8", " Lapilli.\n"]) + ".map((content) => ({content}))"
        self.assertEqual(written(".reponse", pieces, "true", "sides: box.all().filter((x) => x.dir).map((x) => [x.name, x.dir])"),
                         {**STAYS, "sides": [["ul", "auto"], ["blockquote", "auto"]]})

    def test_a_line_of_the_thinking_stays(self):
        pieces = r'["The first line.\n", "One", " more.\n", "The", " end."].map((reasoning_content) => ({reasoning_content}))'
        self.assertEqual(written(".reflexion__corps", pieces, "box.textContent === m.reflexion"), STAYS)

    def test_an_argument_of_a_tool_call_stays(self):
        pieces = r"""['{"note": "the first\\nof two", "text": "One', ' more,\\n', 'and', ' the end\\n."}'].map((x, i) => (
          {tool_calls: [{index: 0, function: {...(i ? {} : {name: "write"}), arguments: x}}]}))"""
        self.assertEqual(written("", pieces, 'box.inside === run("corpsOutil")(m.outils[0], false)'), STAYS)


if __name__ == "__main__":
    unittest.main()
