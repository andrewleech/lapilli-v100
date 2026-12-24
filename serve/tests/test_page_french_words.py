"""(Lapilli, v0.17) The French page says in French the server's sentences that v0.17 adds and a gesture of the page can bring up
(serve/web/lapilli-langue.js, SERVEUR_FR; trServeur takes the first form that matches): a server paused by another tool, the
queue limits, and the solo session's engine restarted under a request. The engine's own lines stay as the engine writes them,
inside the French sentence (v0.16's rule): its refusals that a V100 build adds are read here to stay so. Each sentence is made by
its producer (the router's own methods, process_solo's error, the handler's restart hint) or read on the engine's source lines,
never copied here, so that a change of their words shows here first."""
from __future__ import annotations

import ast
import re
import threading
import time
import types
import unittest
from pathlib import Path

from serve import router as R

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
                                       _sleep_control=False)
        with self.assertRaises(R.ServerPaused) as e:
            R.Router.preload(paused, svc)
        self.assertSaidByOneForm(str(e.exception), "the server is paused")
        turn = R.Router.join(paused, svc)                         # the page's Load and a message
        self.assertSaidByOneForm(str(turn.error), "the server is paused")
        for limit in (1, 4):
            full = types.SimpleNamespace(cv=threading.Condition(), paused=False, stopping=False, pools={}, slept=False,
                                         _sleep_control=False, max_queue=limit, refused={"full": 0}, _held_back=lambda s: True,
                                         queue=[types.SimpleNamespace(svc=svc, holds=True)] * limit)
            turn = R.Router.join(full, svc)
            self.assertIsInstance(turn.error, R.QueueFull)
            self.assertSaidByOneForm(str(turn.error), "max-queue")
        for wait in (30.0, 0.4):
            turn = R.Turn(svc)
            turn.at = time.time() - wait - 1
            waited = types.SimpleNamespace(queue_timeout=wait, cv=threading.Condition(), queue=[turn], refused={"timeout": 0})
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

    def test_an_image_job_with_several_models_loaded_at_once(self):
        # (v0.17) the Images tab refuses a job when --max-loaded-models is above 1: the sentence its own _run gives the job
        from serve import images as I
        for keep in (2, 4):
            im = I.Images.__new__(I.Images)
            im.router = types.SimpleNamespace(max_loaded=keep, multi=True)
            job = I.Job(id="1", params={})
            im._run(job)
            self.assertEqual(job.state, "failed")
            self.assertSaidByOneForm(job.error, "one model loaded at a time")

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
