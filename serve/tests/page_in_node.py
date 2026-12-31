"""(Lapilli) The page's own scripts in node over a stub DOM: a test plays a person's gestures and answers the page's requests."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "web"
NODE = shutil.which("node")
HARNESS = r"""
const fs = require("fs"), path = require("path"), vm = require("vm");
const [web, kept, more] = process.argv.slice(-3), stock = JSON.parse(kept);
function stub() {
  return new Proxy(function () { return stub(); }, {
    get(t, k) {
      if (k === Symbol.toPrimitive) return () => "";
      if (k === "then") return undefined;
      if (k === Symbol.iterator) return function* () {};
      if (k === "length") return 0;
      if (!(k in t)) t[k] = stub();
      return t[k];
    },
    set(t, k, v) { t[k] = v; return true; },
  });
}
const elements = {}, listeners = {}, document = stub(), asked = [], broken = [], observer = function () { return {observe() {}, disconnect() {}}; };
document.getElementById = (id) => elements[id] || (elements[id] = stub());
document.documentElement = {lang: "en", dataset: {}, classList: {toggle() {}}};
let live = null;                                                            // the page that runs; a first try left behind asks nothing more
const base = (me) => ({document, console, navigator: {language: "en-US"}, location: {search: "", hash: "", pathname: "/", origin: "http://x"},
  localStorage: {getItem: (k) => stock[k] ?? null, setItem(k, v) { if (me === live) stock[k] = v; }},
  matchMedia: () => ({matches: false, addEventListener() {}}),
  fetch: (url, o = {}) => new Promise((ok) => { if (me === live) asked.push({url, body: o.body ? JSON.parse(o.body) : null, ok}); }),   // the test answers
  setTimeout: (f, ms) => (ms > 1000 ? 0 : setTimeout(f, ms)), clearTimeout, setInterval: () => 0, clearInterval() {},
  requestAnimationFrame: (f) => setTimeout(f, 0), cancelAnimationFrame: clearTimeout, ResizeObserver: observer, MutationObserver: observer,
  addEventListener(k, f) { if (me === live) (listeners[k] ??= []).push(f); },
  getComputedStyle: () => stub(), performance, HTMLElement: function () {}, AbortController, TextDecoder, history: {replaceState() {}},
  innerHeight: 800, innerWidth: 1280, URL, Blob, Response, AbortSignal, atob,
  XMLHttpRequest: function () {
    if (me === live) asked.push(Object.assign(this, {open(how, url) { this.url = url; }, setRequestHeader() {}, send() {}, abort() {}}));
  }});
const src = ["lapilli-langue.js", "lapilli-memoire.js", "lapilli-refus.js", ...JSON.parse(more), "lapilli.js"].map((f) => fs.readFileSync(path.join(web, f), "utf8")).join("\n;\n");
let ctx = null;
for (const others = []; !ctx && others.length < 40;) {                      // the page's other scripts' globals, as stubs
  const c = vm.createContext({...base(live = {}), ...Object.fromEntries(others.map((m) => [m, stub()]))});
  c.window = c;
/*BEFORE*/
  try { vm.runInContext(src, c); ctx = c; }
  catch (e) { const m = /^(\w+) is not defined/.exec(e.message); if (!m) throw e; others.push(m[1]); }
}
process.on("unhandledRejection", (e) => broken.push(String(e)));
const run = (s) => vm.runInContext(s, ctx);
// in short turns: on a busy machine one long timer comes due before the page has had the turns it needs, one after the other
const wait = async (ms = 40) => { for (; ms > 0; ms -= 4) await new Promise((r) => setTimeout(r, 4)); };
const requests = (what) => asked.filter((d) => what.test(d.url)), chats = () => requests(/chat\/completions/);
const send = (text) => { elements.saisie.value = text; run("envoyer()"); return wait(); };
const cut = "";                                                             // a stream's last event: the server is gone, without its "[DONE]"
const stream = (...events) => {
  const parts = [...events, "[DONE]"].slice(0, events.at(-1) === cut ? -2 : undefined)
    .map((e) => ({value: new TextEncoder().encode(`data: ${typeof e === "string" ? e : JSON.stringify(e)}\n\n`), done: false}));
  return {ok: true, status: 200, body: {getReader: () => ({read: async () => parts.shift() || {done: true}})}};
};
const answer = (text) => stream({choices: [{delta: {content: text}}]},
  {choices: [{delta: {}, finish_reason: "stop"}], usage: {completion_tokens: 3, prompt_tokens: 9}});
const json = (o) => ({ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(o))});
(async () => {
  await wait();                                                             // the page has asked for what it reads as it opens
  const out = await (async () => {
/*GESTURES*/
  })();
  process.stdout.write(`${JSON.stringify({...out, broken})}\n`, () => process.exit(0));      // all of it, however long
})().catch((e) => { console.error(e, broken); process.exit(1); });
"""

# for `gestures`: what a test looks into, a tree where the harness has a stub
PART = r"""
  class Part {                                                              // what is written, as a browser would hold it: an element (its tag), or words
    constructor(tag, data) { Object.assign(this, {tag, data, childNodes: [], className: "", dataset: {}, scrollHeight: 0, scrollTop: 0, clientHeight: 0}); }
    get name() { return this.tag ? this.tag.match(/\w+/)[0] : ""; }
    get closed() { return /^(br|hr|wbr|img)$/.test(this.name) || this.tag.endsWith("/>"); }
    get inside() { return this.childNodes.map((x) => x.html).join(""); }
    get html() { return this.data ?? (this.className && "|") + this.tag + this.inside + (this.closed ? "" : `</${this.name}>`); }
    get textContent() { return this.html.replace(/<[^>]*>/g, ""); }
    set textContent(words) { this.childNodes = []; if (words) this.append(new Part(null, words)); }
    get firstChild() { return this.childNodes[0] ?? null; }
    get lastChild() { return this.childNodes.at(-1) ?? null; }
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
    prepend(...all) { const were = this.childNodes; for (const x of all) this.append(x); this.childNodes = [...all, ...were]; }
    remove() { if (this.box) this.box.childNodes = this.box.childNodes.filter((x) => x !== this); }
    replaceWith(x) { x.box = this.box; this.box.childNodes = this.box.childNodes.map((y) => (y === this ? x : y)); }
    removeAttribute() {}
    replaceData(at, count, words) { this.data = this.data.slice(0, at) + words + this.data.slice(at + count); }
    getAnimations() { return this.querySelectorAll(".").map(() => ({set currentTime(t) { lit.push(t); }})); }   // the cursor's blink
    cloneNode(deep) { const x = new Part(this.tag, this.data); if (deep) x.innerHTML = this.inside; return x; }
    isEqualNode(other) { return !!other && other.html === this.html; }
    get children() { return this.childNodes.filter((x) => x.tag); }
    get firstElementChild() { return this.children[0]; }
    all() { return this.childNodes.flatMap((x) => [x, ...x.all()]); }
    querySelectorAll(what) { return this.all().filter((x) => (what[0] === "." ? x.className : what.split(", ").includes(x.name))); }
  }
"""


def play(gestures: str, stock: dict | None = None, scripts: tuple = (), before: str = "") -> dict:
    """What `gestures` returns, the body of an async function, with `broken`: the errors nobody caught. It has run(js) in the page,
    elements[id], send(text), asked (each request: url, body, ok(answer)), requests(/url/), chats(), answer(text), json(o), wait(ms),
    listeners[event] (the window's), ctx (its globals).
    `stock`: what this browser keeps, by the page's own keys. `scripts`: the page's other scripts the test needs, the rest are stubs.
    `before`: what the browser has that the harness has not, put in `c`, the page's globals, before its scripts run."""
    kept = {f"lapilli.{k}": json.dumps(v) for k, v in (stock or {}).items()}
    r = subprocess.run([NODE, "-e", HARNESS.replace("/*BEFORE*/", before).replace("/*GESTURES*/", gestures), "--", str(WEB), json.dumps(kept), json.dumps(scripts)],
                       capture_output=True, text=True, timeout=60)
    if r.returncode:
        raise AssertionError(r.stderr[-3000:])
    return json.loads(r.stdout.strip().splitlines()[-1])
