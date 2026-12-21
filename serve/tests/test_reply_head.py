"""The reply's first tokens (serve.prompt.reply_head): a template that writes the start of a reply that is over another way,
and where the engine's turn checkpoint then goes. No GPU, no model: the models' own templates and a byte tokenizer."""
from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.models import dialect_for  # noqa: E402
from serve.prompt import HEAD_MOST, PromptIds, PromptText, head_key, reply_head  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIX = Path(__file__).resolve().parent / "fixtures"
QWEN36 = (FIX / "qwen36_chat_template.jinja").read_text(encoding="utf-8")
QWEN38 = (ROOT / "serve/chat_template.jinja").read_text(encoding="utf-8")


class Tok(ByteTokenizer):
    """The byte tokenizer with the tags of the models under test as single tokens, as their own tokenizers have them."""
    SPECIALS = [*ByteTokenizer.SPECIALS, "<think>", "</think>", "<|turn>", "<turn|>", "<|channel>", "<channel|>", "<bos>"]


def head_of(source, arch, **kwargs):
    template, tok = dialect_for(arch).template(source), Tok()
    return reply_head(lambda messages: template.render(messages, **kwargs), lambda text: tok.encode(text, parse_special=True),
                      kwargs.get("enable_thinking", True) is not False)


class TheTemplates(unittest.TestCase):
    """Which models' templates write the start of an earlier reply another way."""

    def test_qwen36_drops_the_thinking_block(self):
        count, ids, text = head_of(QWEN36, "qwen35moe")
        self.assertEqual((count, text), (2, "<think>\n"))
        self.assertEqual(Tok().decode(ids), "<think>\n")
        count, ids, text = head_of(QWEN36, "qwen35moe", enable_thinking=False)
        self.assertEqual(text, "<think>\n\n</think>\n\n")
        self.assertEqual((count, Tok().decode(ids)), (6, text))        # the byte tokenizer's: one token a tag, one a newline

    def test_qwen36_keeps_it_when_asked(self):
        for kw in ({}, {"enable_thinking": False}):
            self.assertEqual(head_of(QWEN36, "qwen35moe", preserve_thinking=True, **kw)[0], 0)

    def test_qwen38_keeps_the_thinking_block(self):
        for kw in ({}, {"enable_thinking": False}, {"reasoning_effort": "low"}):
            self.assertEqual(head_of(QWEN38, "qwen35", **kw), (0, [], ""))

    def test_gemma4_drops_the_empty_channel(self):
        source = (FIX / "gemma4_chat_template.jinja").read_text(encoding="utf-8")
        count, ids, text = head_of(source, "gemma4", enable_thinking=False)
        self.assertEqual(text, "<|channel>thought\n<channel|>")
        self.assertEqual((count, Tok().decode(ids)), (10, text))
        self.assertEqual(head_of(source, "gemma4", enable_thinking=True), (0, [], ""))

    def test_inkling2_and_hy4_keep_the_whole_prompt(self):
        for name, arch in (("inkling2", "inkling2"), ("hy4_flash", "hy4flash")):
            source = (FIX / f"{name}_chat_template.jinja").read_text(encoding="utf-8")
            for kw in ({}, {"enable_thinking": False}):
                self.assertEqual(head_of(source, arch, **kw), (0, [], ""), (name, kw))

    def test_deepseek_differs_in_its_last_token_only(self):
        template = dialect_for("deepseek41").template("")

        class DeepSeek(Tok):
            SPECIALS = [*Tok.SPECIALS, "<｜User｜>", "<｜Assistant｜>"]
        tok = DeepSeek()
        now = template.render([{"role": "user", "content": "2"}])
        self.assertTrue(now.endswith("<think>"))                       # one token: the checkpoint sits before it anyway
        self.assertEqual(reply_head(lambda m: template.render(m), lambda t: tok.encode(t, parse_special=True), True), (0, [], ""))


class AChat(unittest.TestCase):
    def test_a_chat_that_changes_from_the_start_has_no_reply_head(self):
        render = lambda messages: f"{len(messages)} messages:" + "x" * 2 * HEAD_MOST  # noqa: E731
        self.assertEqual(reply_head(render, Tok().encode, True), (0, [], ""))

    def test_a_token_that_spans_the_boundary_counts_whole(self):
        def render(messages):
            return "user 2 " + ("<think>\n" if len(messages) == 1 else "<tail>" + messages[1]["content"])
        count, ids, text = reply_head(render, lambda t: Tok().encode(t, parse_special=True), True)
        self.assertEqual((count, text), (2, "hink>\n"))                # the texts part inside the tag, the tokens before it
        self.assertEqual(Tok().decode(ids), "<think>\n")

    def test_the_key(self):
        p = PromptText(Tok(), "abc")
        self.assertEqual(head_key(p), "")
        p.head = 4
        self.assertEqual(head_key(p), " head=4")
        ids = PromptIds([1, 2, 3])
        self.assertEqual(head_key(ids), "")
        ids.head = 2
        self.assertEqual(head_key(ids), " head=2")
        self.assertEqual(head_key(ids + [4]), "")                      # a continued prompt: a plain list, the reply is under way
        self.assertEqual(head_key([1, 2]), "")


class TextEngine(MockEngine):
    takes_text = True


class TheService(unittest.TestCase):
    CHAT = [{"role": "user", "content": "Explain the conversation cache."}]

    def svc(self, source, arch, engine=MockEngine):
        tok = Tok()
        dialect = dialect_for(arch)
        return Service(engine(tok, "ok", max_context=4096), tok, dialect.template(source), dialect=dialect)

    def test_a_text_prompt_carries_it(self):
        s = self.svc(QWEN36, "qwen35moe", TextEngine)
        prompt, _, _ = s.prepare(self.CHAT, None, {}, 16)
        self.assertIsInstance(prompt, PromptText)
        self.assertEqual(prompt.head, 2)
        prompt, _, _ = s.prepare(self.CHAT, None, {"enable_thinking": False}, 16)
        self.assertEqual(prompt.head, 6)
        s = self.svc(QWEN38, "qwen35", TextEngine)
        self.assertEqual(s.prepare(self.CHAT, None, {}, 16)[0].head, 0)

    def test_the_forced_opening_of_a_call_is_part_of_the_reply(self):
        s = self.svc(QWEN36, "qwen35moe", TextEngine)
        force = s.dialect.forced_opening("now")
        prompt, _, _ = s.prepare(self.CHAT, None, {"enable_thinking": False}, 16, force)
        self.assertEqual(prompt.head, 6 + len(s.tok.encode(s.dialect.nothink_lead + force, parse_special=True)))

    def test_a_prompt_as_tokens_carries_it(self):
        s = self.svc(QWEN36, "qwen35moe")
        ids, _, _ = s.prepare(self.CHAT, None, {"enable_thinking": False}, 16)
        self.assertEqual(getattr(ids, "head", 0), 6)
        self.assertEqual(s.tok.decode(list(ids))[-19:], "<think>\n\n</think>\n\n")
        self.assertEqual(type(self.svc(QWEN38, "qwen35").prepare(self.CHAT, None, {}, 16)[0]), list)   # nothing to say: as before

    def test_a_continued_reply_has_none(self):
        s = self.svc(QWEN36, "qwen35moe", TextEngine)
        prompt, _, _ = s.prepare([*self.CHAT, {"role": "assistant", "content": "It keeps"}], None, {"enable_thinking": False}, 16)
        self.assertEqual(prompt.head, 0)

    def test_measured_once_per_setting(self):
        s = self.svc(QWEN36, "qwen35moe", TextEngine)
        with mock.patch("serve.service_prompt.reply_head", wraps=reply_head) as measured:
            for _ in range(3):
                s.prepare(self.CHAT, None, {}, 16)
                s.prepare(self.CHAT, None, {"enable_thinking": False}, 16)
        self.assertEqual(measured.call_count, 2)

    def test_a_template_that_refuses_the_short_chat_has_none(self):
        s = self.svc(QWEN38, "qwen35", TextEngine)
        with mock.patch("serve.service_prompt.reply_head", side_effect=ValueError("no")):
            self.assertEqual(s.prepare(self.CHAT, None, {}, 16)[0].head, 0)

    def test_the_next_turn_starts_with_all_but_those_tokens(self):
        """The engine's rule (prompt_parts.hpp reply_head_at): the checkpoint before them is a start of the next turn's prompt."""
        for kw, reply in (({}, {"reasoning_content": "Let me think."}), ({"enable_thinking": False}, {})):
            s = self.svc(QWEN36, "qwen35moe", TextEngine)
            turn1, _, _ = s.prepare(self.CHAT, None, kw, 16)
            turn2, _, _ = s.prepare([*self.CHAT, {"role": "assistant", "content": "It keeps the prompt's state.", **reply},
                                     {"role": "user", "content": "And then?"}], None, kw, 16)
            a, b = turn1.ids(), turn2.ids()
            kept = a[:len(a) - turn1.head]
            self.assertEqual(b[:len(kept)], kept)
            self.assertNotEqual(b[:len(a) - 1], a[:-1])                # the prompt's last token: too late


class TheRequestLine(unittest.TestCase):
    def line(self, prompt):
        """What the engine is sent for `prompt`, up to its tokens or its text."""
        sent = []
        eng = ProcessEngine.__new__(ProcessEngine)
        eng.proc = SimpleNamespace(stdin=SimpleNamespace(write=sent.append, flush=lambda: None), poll=lambda: None)
        eng.info, eng.batch, eng.max_context, eng.silence_s = {"text_prompt": 1}, 0, 4096, 0
        eng.lines, eng.can_stop = SimpleNamespace(get=lambda timeout=None: None), False
        eng.alive = lambda: True
        eng._reset_read = lambda: None
        eng._died = lambda: RuntimeError("over")
        with self.assertRaises(RuntimeError):
            list(eng.generate(prompt, 16, {}, threading.Event()))
        return sent[0]

    def test_the_key_goes_with_the_prompt(self):
        p = PromptText(Tok(), "Hello")
        self.assertNotIn("head=", self.line(p))
        p.head = 4
        self.assertIn(" head=4 ", self.line(p))
        self.assertTrue(self.line(p).startswith("GENT 16 "))
        ids = PromptIds([1, 2, 3])
        ids.head = 2
        self.assertIn(" head=2 1,2,3", self.line(ids))
        self.assertNotIn("head=", self.line([1, 2, 3]))


if __name__ == "__main__":
    unittest.main()
