"""(Lapilli) The two kinds of adapters side by side: Basalt's, fixed at the start (a config entry with a `base`, --adapter), and
Lapilli's (--lora, the `lora` field, POST /v1/load_lora_adapter). A request runs with one kind, never both."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve import adapters  # noqa: E402
from serve.adapted import AdaptedService  # noqa: E402
from serve.api.lora import ALWAYS_ADAPTED, LOCKED_ADAPTED, REQUEST_KEY, LoraError, always_adapted  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.prompt import ADAPTER_KEY  # noqa: E402
from serve.router import Router  # noqa: E402
from serve.tests import test_lora  # noqa: E402

ROUTES = ("/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages")


class Beside(test_lora.Http):
    """test_lora's server and its two --lora adapters, with a config entry "m pi" that has an adapter of its own."""

    def setUp(self):
        super().setUp()
        self.httpd.shutdown()
        self.httpd.server_close()
        view = AdaptedService(self.svc, "m pi", adapters.engine_name("m pi"), {"sampling_defaults": {}})
        router = Router([self.svc])
        router.adapted.append(view)
        self.httpd = serve(router, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def both(self):
        sampling = self.engine.requests[-1][1]
        return sampling.get(ADAPTER_KEY), sampling.get(REQUEST_KEY)

    def test_each_name_answers_with_its_own_kind(self):
        self.assertEqual(self.call("/lora-adapters", [{"id": 0, "scale": 0.5}])[0], 200)          # the scales for everyone
        for path in ROUTES:
            for model, extra, sent in (("m", {}, (None, [(0, 0.5)])), ("m-lora", {}, (None, [(0, 1.0)])), ("m pi", {}, ("m%20pi", [])),
                                       ("m", {"lora": [{"id": 1, "scale": 2}]}, (None, [(1, 2.0)]))):
                with self.subTest(path=path, model=model, extra=extra):
                    code, body = self.chat(model, path, **extra)
                    self.assertEqual((code, body.get("model")), (200, model), body)
                    self.assertEqual(self.both(), sent)

    def test_a_lora_field_beside_an_entrys_name_is_a_400(self):
        for path in ROUTES:
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    n = len(self.engine.requests)
                    code, body = self.chat("m pi", path, lora=[{"id": 0, "scale": 1}], stream=stream)
                    self.assertEqual(code, 400, body)
                    self.assertIn("m pi answers with an adapter of its own", body["error"]["message"])
                    self.assertIn("(with the name m), not both", body["error"]["message"])
                    self.assertEqual(len(self.engine.requests), n)

    def test_every_name_is_listed_once(self):
        rows = self.call("/v1/models")[1]["data"]
        self.assertEqual([r["id"] for r in rows], ["m", "m-lora", "m-style", "m pi"])

    def test_an_entrys_name_is_taken_for_a_loaded_adapter(self):
        code, body = self.call("/v1/load_lora_adapter", {"lora_name": "m pi", "lora_path": "new.gguf"})
        self.assertEqual((code, body["error"]["message"]), (409, "lora: the name m pi is taken"))


class AlwaysAdapted(test_lora.Http):
    """--adapter FILE without a name: every request of the model runs with it, so the model takes no mix."""

    def setUp(self):
        super().setUp()
        self.engine.spawn = ("basalt", ["m.basalt", "--serve", "--adapter", "pi.gguf,scale=0.5"])

    def test_the_words(self):
        for words, said in ((["--adapter", "pi.gguf"], True), (["--adapter=pi.gguf,scale=2"], True), (["--adapter", "pi.gguf,name=pi"], False),
                            (["--adapter=pi.gguf,name=pi,scale=2"], False), (["--adapter", "a.gguf,name=a", "--adapter", "b.gguf"], True),
                            (["--adapter"], False), (["--spec", "4"], False), (None, False)):
            with self.subTest(words=words):
                self.assertEqual(always_adapted(words), said)

    def test_a_mix_is_refused_and_a_plain_request_runs(self):
        for path in ROUTES:
            for model, extra in (("m-lora", {}), ("m", {"lora": [{"id": 0, "scale": 1}]})):
                with self.subTest(path=path, model=model):
                    code, body = self.chat(model, path, **extra)
                    self.assertEqual((code, body["error"]["message"]), (400, ALWAYS_ADAPTED))
        self.assertEqual(self.chat("m")[0], 200)
        self.assertEqual(self.sent(), [])

    def test_no_adapter_is_loaded_while_it_runs(self):
        code, body = self.call("/v1/load_lora_adapter", {"lora_name": "new", "lora_path": "new.gguf"})
        self.assertEqual((code, body["error"]["message"]), (400, ALWAYS_ADAPTED))
        self.assertEqual(self.engine.commands, [])

    def test_the_page_says_so(self):
        self.svc.page_settings = {"arch": "gemma4", "lora": {"source": "none", "folder": None, "kept": None, "adapted": True}}
        self.assertEqual(self.svc.page_lora_view()["locked"], LOCKED_ADAPTED)
        with self.assertRaisesRegex(LoraError, "every request of this model runs with the adapter of its --adapter"):
            self.svc.check_page_lora({"adapters": []})


def load_tests(loader, tests, pattern):
    """Without test_lora's own tests, inherited with its server."""
    own = unittest.TestSuite()
    for case in (Beside, AlwaysAdapted):
        own.addTests(case(name) for name in loader.getTestCaseNames(case) if name in vars(case))
    return own


if __name__ == "__main__":
    unittest.main()
