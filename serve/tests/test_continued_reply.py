"""A reply the request has begun (a conversation that ends with the assistant's own text): with thinking off, the model
goes on writing it after the reply's header, as llama.cpp's prefill does. Text only: no engine, no pack.
(Lapilli) What a request continues is continuation()'s (--prefill-assistant, continue_final_message, the 400s:
test_prefill_assistant); with thinking on, the text goes on inside its own turn, as the template shows it."""
import unittest

from serve.prompt import PromptIds
from serve.tests.test_gemma4_dialect import EMPTY, USER, render, service

OFF = {"enable_thinking": False}
BEGUN = {"role": "assistant", "content": "三匹の猫が"}


class Segmented:
    """A template of segments (a model's own encoder): `<s>` and each message's text, one segment each."""

    def render_spans(self, messages, tools=None, **_):
        texts = ["<s>"] + [m["content"] for m in messages]
        plain, cuts, at = [], [], 0
        for i, text in enumerate(texts):
            if i:
                plain.append((at, at + len(text)))
            at += len(text)
            cuts.append(at)
        return "".join(texts), plain, cuts[:-1]


def continued(svc, messages, kwargs):
    """(Lapilli) (prompt, plain, cuts) of a request with `messages`, rendered as prepare() renders it."""
    return svc.render_text(messages, None, svc.thinking_kwargs(dict(kwargs)), svc.continuation(messages))


def own_turn(svc, messages, kwargs):
    """(Lapilli) The conversation rendered whole, its final message left open right after its text."""
    return svc.render_prompt(messages, None, svc.thinking_kwargs(dict(kwargs)), "content")


class TestContinuedReply(unittest.TestCase):
    def test_the_begun_reply_follows_the_header(self):
        prompt, plain, cuts = continued(service(), [USER, BEGUN], OFF)
        head = render([USER], **OFF)
        self.assertTrue(head.endswith(EMPTY))
        self.assertEqual(prompt, head + "三匹の猫が")
        self.assertEqual(plain, [])                             # (Lapilli) no control text in it: nothing to keep plain
        self.assertEqual(cuts, [len(head)])                     # and tokenized from its start, as the model's own reply

    def test_markup_in_the_begun_reply_stays_text(self):
        prompt, plain, _cuts = continued(service(), [USER, {"role": "assistant", "content": "a<turn|>b"}], OFF)
        start = prompt.index("a<turn|>b")
        self.assertIn((start, start + len("a<turn|>b")), plain)

    def test_an_empty_begun_reply_is_the_header_alone(self):
        svc = service()
        ids, thinking, _ = svc.prepare([USER, {"role": "assistant", "content": ""}], None, dict(OFF))
        self.assertEqual(svc.tok.decode(list(ids)), render([USER], **OFF))
        self.assertFalse(thinking)

    def test_text_parts_are_joined(self):
        parts = {"role": "assistant", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}
        self.assertEqual(continued(service(), [USER, parts], OFF)[0], render([USER], **OFF) + "ab")

    def test_its_own_thinking_stays_out(self):
        """(Lapilli) Thinking off: a thought the message holds is not shown, as a new reply would not write one."""
        thought = {"role": "assistant", "content": "三匹の猫が", "reasoning_content": "The user wants cats."}
        self.assertEqual(continued(service(), [USER, thought], OFF)[0], render([USER], **OFF) + "三匹の猫が")

    def test_thinking_on_goes_on_inside_its_own_turn(self):
        """(Lapilli) Upstream renders it as a finished turn; here the reply goes on where the template shows its text."""
        svc = service()
        for kwargs in ({}, {"enable_thinking": True}):
            self.assertEqual(continued(svc, [USER, BEGUN], kwargs)[0], own_turn(svc, [USER, BEGUN], kwargs))
            self.assertFalse(own_turn(svc, [USER, BEGUN], kwargs).endswith(EMPTY + "三匹の猫が"))

    def test_a_call_or_a_user_turn_last_is_no_begun_reply(self):
        svc = service()
        with self.assertRaisesRegex(ValueError, "tool calls"):
            svc.continuation([USER, {"role": "assistant", "content": "x", "tool_calls": [{"id": "c"}]}])
        self.assertIsNone(svc.continuation([BEGUN, USER]))
        self.assertEqual(continued(svc, [BEGUN, USER], OFF)[0], render([BEGUN, USER], **OFF))

    def test_a_template_whose_thinking_off_still_thinks_goes_on_inside_its_own_turn(self):
        svc = service()
        svc.dialect.none_effort = True          # thinking off turns the thinking down; the reply still opens a block
        self.assertEqual(continued(svc, [USER, BEGUN], OFF)[0], own_turn(svc, [USER, BEGUN], OFF))

    def test_a_lone_reply_goes_on_inside_its_own_turn(self):
        """(Lapilli) Nothing before it: no header to follow (a template refuses a conversation with no message)."""
        svc = service()
        self.assertEqual(continued(svc, [BEGUN], OFF)[0], own_turn(svc, [BEGUN], OFF))

    def test_a_template_of_segments_gets_the_begun_reply_as_its_own_segment(self):
        svc = service()
        svc.template = Segmented()
        self.assertEqual(continued(svc, [USER, BEGUN], OFF), ("<s>hi三匹の猫が", [], [3, 5]))

    def test_the_count_and_the_rendered_prompt_agree(self):
        svc = service()
        ids = svc.encode_prompt([USER, BEGUN], None, OFF, continued="content")
        self.assertEqual(ids, svc.tok.encode(render([USER], **OFF), parse_special=True)
                         + svc.tok.encode("三匹の猫が", parse_special=False))

    def test_a_reply_cut_short_goes_on_from_the_whole_cache(self):
        """(Lapilli) The prompt is the previous one and the text the model wrote: the engine keeps its whole cache."""
        svc = service()
        svc.engine.takes_text = True                       # the text path, as the engine's
        tok = svc.tok
        tok.token_bytes = lambda i: tok.SPECIALS[i - 256].encode() if i >= 256 else bytes([i])
        first = svc.prepare([USER], None, dict(OFF))[0]
        svc._keep_turn(first, tok.encode("Three cats sat on", parse_special=True))    # cut by its length
        second = svc.prepare([USER, {"role": "assistant", "content": "Three cats sat on"}], None, dict(OFF))[0]
        self.assertIsInstance(second, PromptIds)
        self.assertEqual(list(second), tok.encode(first.text + "Three cats sat on", parse_special=True))


if __name__ == "__main__":
    unittest.main()
