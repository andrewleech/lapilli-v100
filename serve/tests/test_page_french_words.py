"""(Lapilli, v0.17) The French page says in French the server's sentences that v0.17 adds and a gesture of the page can bring up
(serve/web/lapilli-langue.js, SERVEUR_FR; trServeur takes the first form that matches): a server paused by another tool, the
queue limits, and the solo session's engine restarted under a request. The engine's own lines stay as the engine writes them,
inside the French sentence (v0.16's rule): its refusals that a V100 build adds are read here to stay so. Each sentence is made by
its producer (the router's own methods, process_solo's error, the handler's restart hint) or read on the engine's source lines,
never copied here, so that a change of their words shows here first."""
from __future__ import annotations

import ast
import itertools
import re
import socket
import threading
import time
import types
import unittest
from html.parser import HTMLParser
from pathlib import Path

from serve import router as R
from serve.images import Images, ImagesConfig, Lane

ROOT = Path(__file__).resolve().parents[2]


def page_forms() -> list[re.Pattern]:
    """SERVEUR_FR's patterns in the page's order, as Python reads them (the same syntax for these)."""
    js = (ROOT / "serve" / "web" / "lapilli-langue.js").read_text(encoding="utf-8")
    start = js.index("const SERVEUR_FR = [")
    body = js[start:js.index("\n];", start)]
    return [re.compile(m[1], re.S if "s" in m[2] else 0) for m in re.finditer(r"^  \[/(.+?)/([a-z]*),", body, flags=re.M)]


def first_form(sentence: str) -> re.Pattern | None:
    return next((f for f in page_forms() if f.search(sentence)), None)


def literals(path: str, marker: str, lines: int = 1) -> list[str]:
    """The string literals of the source line that holds `marker` (and the next lines), in order."""
    text = (ROOT / path).read_text(encoding="utf-8").split("\n")
    at = [i for i, line in enumerate(text) if marker in line]
    assert at, f"{path} no longer says {marker!r}"
    return [bytes(s, "utf-8").decode("unicode_escape") for s in re.findall(r'"((?:[^"\\]|\\.)*)"', " ".join(text[at[0]:at[0] + lines]))]


def engine_line(path: str, marker: str, *values: str, lines: int = 1) -> str:
    """The sentence a source line builds, from its string that holds `marker` on: a value before each of its strings, one after."""
    parts = [s for s in literals(path, marker, lines) if s]
    first = next(i for i, s in enumerate(parts) if marker.strip('"') in s)
    return "".join(v + s for v, s in itertools.zip_longest(values, parts[first:], fillvalue=""))


def restart_hint(reason: str) -> str:
    """The handler's own words around an engine that died or did not start (handler._died, run from its source)."""
    tree = ast.parse((ROOT / "serve" / "handler.py").read_text(encoding="utf-8"))
    died = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_died")
    scope = {"router": types.SimpleNamespace(stopping=False)}
    exec(compile(ast.Module(body=[died], type_ignores=[]), "handler._died", "exec"), scope)
    return scope["_died"](None, Exception(reason))


class FrenchPageWords(unittest.TestCase):
    def assertSaidByOneForm(self, sentence: str, says: str):
        """The page's first form that matches `sentence` is the one written for it (its pattern holds `says`)."""
        first = first_form(sentence)
        self.assertIsNotNone(first, f"the French page says in English: {sentence}")
        self.assertIn(says, first.pattern, f"another form of the page takes: {sentence}")

    def test_a_paused_server_and_the_queue_limits(self):
        svc = types.SimpleNamespace(model="qwen4-35b-a3b")
        paused = types.SimpleNamespace(cv=threading.Condition(), paused=True, stopping=False, pools={}, slept=False,
                                       _sleep_control=False, clock=R.Router.clock)   # (Lapilli) join stamps the arrival
        with self.assertRaises(R.ServerPaused) as e:
            R.Router.preload(paused, svc)
        self.assertSaidByOneForm(str(e.exception), "the server is paused")
        turn = R.Router.join(paused, svc)                         # the page's Load and a message
        self.assertSaidByOneForm(str(turn.error), "the server is paused")
        for limit in (1, 4):
            full = types.SimpleNamespace(cv=threading.Condition(), paused=False, stopping=False, pools={}, slept=False,
                                         _sleep_control=False, max_queue=limit, refused={"full": 0}, _held_back=lambda s: True,
                                         clock=R.Router.clock,
                                         queue=[types.SimpleNamespace(svc=svc, holds=True)] * limit)
            turn = R.Router.join(full, svc)
            self.assertIsInstance(turn.error, R.QueueFull)
            self.assertSaidByOneForm(str(turn.error), "max-queue")
        for wait in (30.0, 0.4):
            turn = R.Turn(svc)
            turn.at = time.time() - wait - 1
            waited = types.SimpleNamespace(queue_timeout=wait, cv=threading.Condition(), queue=[turn], refused={"timeout": 0},
                                           clock=R.Router.clock)   # (Lapilli) the wait is read on Router's clock
            with self.assertRaises(R.QueueTimeout) as e:
                R.Router.check_timeout(waited, turn)
            self.assertSaidByOneForm(str(e.exception), "queue-timeout")

    def test_the_solo_sessions_engine_restarted_under_a_request(self):
        tree = ast.parse((ROOT / "serve" / "engine" / "process_solo.py").read_text(encoding="utf-8"))
        said = [n.exc.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Raise) and isinstance(n.exc, ast.Call)
                and getattr(n.exc.func, "id", "") == "EngineDied" and n.exc.args and isinstance(n.exc.args[0], ast.Constant)]
        self.assertIn("the engine restarted during the request", said)
        self.assertSaidByOneForm("the engine restarted during the request", "the engine restarted during the request")
        self.assertSaidByOneForm(restart_hint("the engine restarted during the request"), "the next request restarts it")

    def test_a_load_on_the_card_of_the_image_being_made(self):
        # (v0.18) an engine started without a turn of the router (its settings applied, an adapter placed): give_cards refuses it
        from serve.images_cards import give_cards
        svc = types.SimpleNamespace(gpu_indices=[1], booting=False)
        images = types.SimpleNamespace(cfg=types.SimpleNamespace(card=1))
        give_cards(types.SimpleNamespace(images=images, voice=None, lent=lambda s: s is svc), svc)
        with self.assertRaises(R.GpuBusy) as e:
            svc.release_gpu()
        self.assertSaidByOneForm(str(e.exception), "working for the Images tab")

    def test_an_image_asked_for_while_the_server_starts(self):
        # (v0.18) the Images tab is there before the models are checked: a job asks the router for the one shown (on_lent_cards)
        registry = types.SimpleNamespace(done=False, status=lambda: {"checked": 0, "total": 1})
        router = R.Router([], shared=types.SimpleNamespace(), registry=registry)
        with self.assertRaises(R.ServerStarting) as e:
            router.shown()
        self.assertSaidByOneForm(str(e.exception), "the server is starting")

    def test_a_job_the_image_server_refuses_and_a_video_without_its_mp4(self):
        # (v0.18) as serve/images.py writes them, a number in each place it fills
        for marker in ("the image server refused the job", "the video could not be made MP4", "ffmpeg ended with"):
            with self.subTest(marker=marker):
                said = next(s for s in literals("serve/images.py", marker) if marker in s)
                self.assertSaidByOneForm(re.sub(r"\{[^}]+\}", "1", said), marker)

    def test_an_adapter_the_engine_refuses(self):
        """(v0.18) "Not applied: lora: ...": what the engine says of an adapter chosen in the page. The file is the reader's to change, so
        these are said in French: an adapter's matrices, its kind, its size."""
        fit, peft, gguf, site = "src/lora/fit.cpp", "src/lora/peft.cpp", "src/lora/gguf.cpp", "blk.0.attn_q.weight"
        experts = literals(fit, "this adapter changes the routed experts", 2)
        for says, line in (
                ("that an adapter can change", engine_line(fit, "is not a matrix of this model that", site)),
                ("that an adapter can change", engine_line(fit, "is not a matrix of this model that", site, "", "output.weight", lines=2)),
                ("routed experts", f"{experts[0]}ffn_down_exps{experts[1]}1{experts[2]}{experts[4]}"),
                ("routed experts", f"{experts[0]}ffn_down_exps, ffn_up_exps{experts[1]}30{experts[3]}{experts[4]}"),
                ("vision tower", engine_line(fit, "also changes the vision tower", "", "vision_tower.encoder", lines=2)),
                ("is not in this model", engine_line(fit, '" is not in this model ("', site, "48")),
                ("reads|writes", engine_line(fit, '" reads "', site, "96", "128")),
                ("reads|writes", engine_line(fit, '" writes "', "blk.0.attn_qkv_gate.weight", "60", "blk.0.attn_qkv.weight", "96")),
                ("changes no matrix", engine_line(fit, "changes no matrix of this model", "a.gguf")),
                ("the most is", engine_line(gguf, '"rank "', "", "1024", site, "512")),
                ("is cut short", engine_line(gguf, " is cut short: ", "a.gguf", site)),
                ("is cut short", engine_line("src/lora/common.cpp", " is cut short", "a.gguf")),
                ("it has no peft_type", engine_line(peft, "it has no peft_type", "adapter_config.json")),
                ("not LoRA", engine_line(peft, '"this adapter is "', "", "LOHA")),
                ("this adapter uses", engine_line(peft, '"this adapter uses "', "", "DoRA")),
                ("this adapter uses", engine_line(gguf, "this adapter uses aLoRA")),
                ("changes token embeddings", engine_line(gguf, "this adapter changes token embeddings")),
                ("changes token embeddings", engine_line(peft, "this adapter changes token embeddings")),
                ("replaces whole matrices", engine_line(peft, "replaces whole matrices", "", "lm_head")),
                ("init_lora_weights", engine_line(peft, "its initialization changed", "", "pissa", lines=2)),
                ("layer_replication", engine_line(peft, "repeats layers of the model")),
                ("biases", engine_line(peft, "trains the model's biases", "", "all")),
                ("biases", engine_line(peft, "a bias in its lora_B matrices")),
                ("does not know the matrix", engine_line(peft, "does not know the matrix", "", "self_attn.foo", "layers.0.self_attn.foo")),
                ("MiB on the card", engine_line("src/models/qwen4exp/serve/lora.cpp", "the adapter needs", "", "12", "7", lines=2)),
                ("MiB on the card", engine_line("src/models/gemma4/lora.cpp", "the adapter needs", "", "12", "7", lines=2))):
            with self.subTest(line=line):
                self.assertSaidByOneForm(line if line.startswith("lora: ") else f"lora: {line}", says)

    def test_an_images_port_that_another_server_has(self):
        with socket.create_server(("127.0.0.1", 0)) as other:
            images = types.SimpleNamespace(lanes=[Lane(ImagesConfig(server="sd-server", models="models/images", port=other.getsockname()[1]), 0, 0)])
            with self.assertRaises(RuntimeError) as e:
                Images.check_port(images)
        self.assertSaidByOneForm(str(e.exception), "is already taken")

    def test_each_tooltip_placeholder_and_label_of_the_html_has_its_french(self):
        """(v0.18) As traduirePage puts them in place (data-fr-title...): the seed's "Random" and a few "Close" had none."""
        alone = []

        class Page(HTMLParser):
            def handle_starttag(self, tag, attrs):
                a = dict(attrs)
                alone.extend(f"{a.get('id')}: {n}={a[n]!r}" for n in ("title", "placeholder", "aria-label", "alt")
                             if a.get(n) and f"data-fr-{n}" not in a and a[n] not in ("Images", "Experts", "Conversations"))
        Page().feed((ROOT / "serve" / "web" / "lapilli.html").read_text(encoding="utf-8"))
        self.assertEqual(alone, [])

    def test_the_engines_refusals_stay_as_the_engine_writes_them(self):
        """v0.16's rule: no form of the page takes an engine line; with the handler's hint around it, only the hint is said in
        French and the engine's words stay inside, as they are."""
        mx = literals("src/models/deepseek41/pack.cpp", '" is MXFP8, which a V100')
        g = literals("src/program/gpu_select.cpp", "Lapilli runs on V100 cards only")
        refusals = [mx[0].join(("deepseek41: D:\\models\\ds.basalt", "tensor blk.0.attn_output.weight" + mx[1])),
                    "".join(literals("src/models/qwen4exp/decode/native_head.cpp", 'err = "native head: this pack keeps', 2)),
                    literals("src/models/qwen4exp/flags.cpp", "is not ported to the V100")[1] % "nvfp4",
                    literals("src/models/qwen35/adapter.cpp", "is not ported to the V100")[1],
                    literals("src/models/qwen4exp/serve/verify.cpp", "does not run across a layer split")[1],
                    g[0] + "peer" + g[1] + "GPU 1 (NVIDIA GeForce RTX 4090)" + g[2] + "sm_89" + g[3]]
        for line in refusals:
            with self.subTest(line=line):
                self.assertIsNone(first_form(line), f"a form of the French page takes the engine's line: {line}")
                hinted = restart_hint(line)
                hint = first_form(hinted)
                self.assertIsNotNone(hint, hinted)
                self.assertIn("the next request restarts it", hint.pattern)
                self.assertEqual(hint.search(hinted).group(1), line)


if __name__ == "__main__":
    unittest.main()
