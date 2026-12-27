"""(Lapilli, v0.18) What one browser does and the others do not, where the page has to know it."""
from __future__ import annotations

import re
import unittest

from serve.tests.page_in_node import NODE, WEB, play

LONG_WORDS = r"""
  const texts = ["https://a.example/one?two=3&four=five;six", "::::::::::::::::::::::::://x", "a".repeat(30) + "/", "short/one two.three"];
  return {cut: texts.map((t) => run(`coupable(${JSON.stringify(t)})`).replace(/<\/?span>/g, ""))};
"""
# Enter in the message box: what the page's own listener does of it
KEYS = r"""
  const typed = async (e) => {
    const n = chats().length;
    let mine = true;
    elements.saisie.value = "ohayou";
    heard.keydown({key: "Enter", shiftKey: false, isComposing: false, keyCode: 13, preventDefault() { mine = false; }, ...e});
    await wait();
    if (chats().length > n) chats().at(-1).ok(answer("Yes."));
    await wait();
    return chats().length > n ? "sent" : mine ? "left to the browser" : "lost";
  };
  run("sante = {model: 'm', max_context: 8192}; santeLue = true;");
  return {enter: await typed({}), new_line: await typed({shiftKey: true}), word: await typed({isComposing: true, keyCode: 229}),
    word_in_safari: await typed({keyCode: 229})};
"""


@unittest.skipUnless(NODE, "node runs the page")
class AWordBeingComposed(unittest.TestCase):
    def test_the_enter_that_ends_it_sends_nothing(self):
        """Japanese, Chinese or Korean typed through an input method: in Safari the word is over, for the page, before that key comes."""
        got = play("const heard = ctx.heard;" + KEYS,
                   before="c.heard = {}; document.getElementById('saisie').addEventListener = (k, f) => { c.heard[k] = f; };")
        left = "left to the browser"
        self.assertEqual(got, {"enter": "sent", "new_line": left, "word": left, "word_in_safari": left, "broken": []})


class Safari(unittest.TestCase):
    def test_a_click_on_a_fold_selects_none_of_its_words(self):
        """Safari knows "user-select" by its first name only: a double click on "Thought for 3 s" selected the words."""
        for sheet in sorted(WEB.glob("lapilli*.css")):
            for rule in re.findall(r"\{[^{}]*\}", sheet.read_text(encoding="utf-8")):
                self.assertEqual("user-select" in rule, "-webkit-user-select" in rule, f"{sheet.name}: {rule[:80]}")


class AnOlderSafari(unittest.TestCase):
    def test_it_can_read_the_scripts(self):
        """Before 16.4 a lookbehind is a syntax error there: the whole file that holds one does not load. marked looks before it uses one."""
        for script in sorted(WEB.glob("lapilli*.js")):
            self.assertNotRegex(script.read_text(encoding="utf-8"), r"/[^/\n]*\(\?<[=!]", script.name)

    @unittest.skipUnless(NODE, "node runs the page")
    def test_an_address_still_wraps_after_its_signs(self):
        self.assertEqual(play(LONG_WORDS), {"broken": [], "cut": [
            "https:<wbr>/<wbr>/<wbr>a.<wbr>example/<wbr>one?<wbr>two=<wbr>3&amp;<wbr>four=<wbr>five;<wbr>six",
            ":<wbr>" * 25 + "/<wbr>/<wbr>x", "a" * 30 + "/", "short/one two.three"]})


class APhoneHeldSideways(unittest.TestCase):
    def test_nothing_is_drawn_under_its_notch(self):
        """"cover" asks for the whole screen, notch and round corners included: only for a page that keeps clear of them itself."""
        styles = "".join(sheet.read_text(encoding="utf-8") for sheet in WEB.glob("lapilli*.css"))
        cover = "viewport-fit=cover" in (WEB / "lapilli.html").read_text(encoding="utf-8")
        self.assertFalse(cover and "safe-area-inset-left" not in styles)


class ASentenceInItsField(unittest.TestCase):
    def test_it_has_its_room_in_every_browser(self):
        """"What the model is told" shows its original sentence while it is empty. Chromium alone counts it in the field's size: in Safari its last
        line was cut at 800 px; in Firefox at 390 px, where the room of a narrow section, 172 px, replaced the phone's own 228."""
        styles, window = ((WEB / name).read_text(encoding="utf-8") for name in ("lapilli.css", "lapilli-apropos.css"))
        self.assertRegex(styles, r"(?s)@media \(max-width: 560px\) \{[^@]*\n  \.vx-style \{ min-height: 228px; \}")
        self.assertRegex(window, r"\n@media \(min-width: 561px\) \{ @container \(max-width: 510px\) \{ \.reglages \.vx-style \{ min-height: 184px; \}")
        self.assertNotIn("not (field-sizing", window)                      # Safari has it, and does not count the greyed sentence


class ALineOfFacts(unittest.TestCase):
    def test_a_piece_wider_than_its_line_is_read_whole(self):
        """The line masks 14 px on its left, where the dots go, and all that passes its right edge: on a phone, a piece held on one line lost its
        end there ("Checking what an earlier install left"), and one that goes on lost the first letters of its second line."""
        styles = (WEB / "lapilli.css").read_text(encoding="utf-8")
        line, piece, dot = (re.search(rf"\n\.morceaux--propres{part} \{{([^}}]*)\}}", styles) for part in ("", r" > \.morceau", r" > \.morceau::before"))
        self.assertRegex(line[1], r"margin-left: -14px; clip-path: inset\(")
        # relative: a dot hung on the page's own frame stays where it was while the conversation scrolls under it
        for words in ("position: relative", "padding-left: 14px", "white-space: normal", "overflow-wrap: anywhere", "min-width: 0"):
            self.assertIn(words, piece[1] if piece else "")
        self.assertRegex(dot[1] if dot else "", r"position: absolute; width: 14px; margin: 0 0 0 -14px")     # out of the line: no break after it

    def test_the_ring_of_a_link_in_it_is_whole(self):
        """The licenses of an image model are links in such a line: reached with the keyboard, their ring kept only its right side. The mask lets
        it through on every side, and still hides the dot, drawn in the middle of the 14 px."""
        styles = (WEB / "lapilli.css").read_text(encoding="utf-8")
        width, offset = map(int, re.search(r"\n:focus-visible \{ outline: (\d+)px solid [^;]*; outline-offset: (\d+)px;", styles).groups())
        mask = re.search(r"\n\.morceaux--propres \{[^}]*clip-path: inset\(([^)]*)\)", styles)[1]
        top, right, bottom, left = (int(x.removesuffix("px")) for x in mask.split())
        self.assertLessEqual(max(top, right, bottom), -(width + offset))
        self.assertLessEqual(left, 14 - (width + offset))
        self.assertGreater(left, 9)


class ASheetOfPaper(unittest.TestCase):
    def test_what_scrolls_on_the_screen_is_printed_whole(self):
        """Ctrl+P gave one sheet with what the screen showed: the page is as high as the window, and each view scrolls inside it."""
        page, paper, *styles = ((WEB / name).read_text(encoding="utf-8")
                                for name in ("lapilli.html", "lapilli-impression.css", "lapilli.css", "lapilli-apropos.css"))
        self.assertIn('href="web/lapilli-impression.css" media="print"', page)
        rules = re.findall(r"([^{}]+)\{([^{}]*)\}", re.sub(r"(?s)/\*.*?\*/", "", paper))
        whole, away = ({name.strip() for names, rule in rules if word in rule for name in names.split(",")} for word in ("overflow: visible", "display: none"))
        views = {".vue--defile", ".fil-defile", ".reflexion__corps", ".outil__corps", ".compaction__corps > .reponse", ".code-bloc pre", ".reglages__defile"}
        for name in views:                                                 # still what scrolls, and undone on paper
            with self.subTest(name):
                self.assertRegex("".join(styles), r"(?m)^" + re.escape(name) + r" \{[^}]*overflow(-[xy])?: auto")
                self.assertIn(name, whole)
        self.assertLessEqual({".entete", ".convs", ".saisie-zone"}, away)


class AnIPhone(unittest.TestCase):
    def test_a_field_does_not_enlarge_the_page(self):
        """Touched, a field whose text is under 16 px makes Safari zoom in on it, and the page stays enlarged. "touch-callout" is its own:
        no other browser changes."""
        styles, window = ((WEB / name).read_text(encoding="utf-8") for name in ("lapilli.css", "lapilli-apropos.css"))
        self.assertRegex(styles, r"@supports \(-webkit-touch-callout: none\) \{ :root :is\(input, textarea, select\) \{ font-size: 16px; \}")
        self.assertRegex(window, r"@supports \(-webkit-touch-callout: none\) \{[^\n]*\n  \.reglages \.vx-style \{ min-height: 208px; \}")


@unittest.skipUnless(NODE, "node runs the page")
class AMicrophoneThatDoesNotStart(unittest.TestCase):
    def test_what_each_browser_says_of_it_has_its_sentence(self):
        """Firefox says AbortError, "Starting audioinput failed", where the others say NotReadableError: the page showed those words."""
        got = play("""
          const says = (name) => run(`Voix.refusMicro({name: "${name}", message: "the browser's own words"})`);
          return {firefox: says("AbortError"), others: says("NotReadableError"), refused: says("NotAllowedError"), none: says("NotFoundError")};
        """, scripts=("lapilli-voix.js",))
        self.assertEqual(got, {"firefox": "The microphone did not start: another program may be using it.",
                               "others": "Another program is using the microphone.",
                               "refused": "The browser refused the microphone: allow it for this page, beside its address.",
                               "none": "No microphone was found on this device.", "broken": []})


if __name__ == "__main__":
    unittest.main()
