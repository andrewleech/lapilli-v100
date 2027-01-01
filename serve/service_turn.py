"""A request's wait for its turn: the VRAM resize queue and the single-stream FIFO, with keep-alives."""
from __future__ import annotations

import contextlib
import threading
import time

from serve.api.lora import LoraError
from serve.engine.errors import EngineStuck
from serve.engine.settings import CHOICES
from serve.service_core import QUEUE_BEAT_S, TABLE_ROOM_GIB, _ram_free_gib


class ServiceTurn:
    """Service's queue: where a request waits until the engine is its own."""

    def _vram_gate(self, cancel):
        """A request waits here while a resize is queued, with keep-alives; False when it was cancelled."""
        while True:
            with self.vram_cv:
                if self.vram_queued is None and self.settings_queued is None and self.lora_queued is None:
                    return True
                self.vram_cv.wait(timeout=QUEUE_BEAT_S)
                if self.vram_queued is None and self.settings_queued is None and self.lora_queued is None:
                    return True
            if cancel.is_set():
                return False
            yield "ping", None

    # ---- (Lapilli, v0.13) the answers' defaults the page sets (the model configurator) ----
    def apply_answer_defaults(self) -> None:
        """The defaults a request that leaves them out takes: the command line and --config first, then the page's, then
        the model file's (sampling) or none (reasoning). New whole values: a request in flight keeps what it read."""
        from serve.engine import settings as page
        pd = dict(self.page_defaults or {})
        self.sampling_defaults = {**self.sampling_file, **{k: v for k, v in pd.items() if k in page.SAMPLING_DEFAULT_KEYS},
                                  **self.sampling_launch}
        rl = self.reasoning_launch or {}
        effort = rl.get("reasoning_effort")
        self.reasoning_effort = effort if effort is not None else pd.get("reasoning_effort")
        budget = rl.get("reasoning_budget_tokens")
        self.reasoning_budget_tokens = budget if budget is not None else (pd.get("reasoning_budget_tokens") or 0)

    def answer_defaults(self) -> list:
        """GET /api/engine-settings "defaults": each key the page may set, its value now, where it comes from ("launch": the
        command line or --config, which the page cannot change; "page"; "model file"; "none"), and the model file's own
        value (what "↺" gives back)."""
        from serve.engine import settings as page
        pd, rl = self.page_defaults or {}, self.reasoning_launch or {}
        out = []
        for k in page.DEFAULT_KEYS:
            sampling = k in page.SAMPLING_DEFAULT_KEYS
            launch = self.sampling_launch.get(k) if sampling else rl.get(k)
            file_value = self.sampling_file.get(k) if sampling else None
            if launch is not None:
                value, source = launch, "launch"
            elif k in pd:
                value, source = pd[k], "page"
            elif file_value is not None:
                value, source = file_value, "model file"
            else:
                value, source = None, "none"
            out.append({"key": k, "value": value, "source": source, "model_file": file_value})
        return out

    def set_answer_defaults(self, changes) -> dict:
        """POST /api/engine-settings {"defaults": {key: value or null}}: the page's defaults (null takes the page's own back:
        the model file's, or none, returns), kept for the next start and applied to the next request, no restart.
        ValueError: refused, nothing changed."""
        from serve.engine import settings as page
        ps = self.page_settings
        if not ps or not ps.get("path"):
            raise ValueError("this server cannot keep answer defaults for this model")
        if not isinstance(changes, dict) or not changes:
            raise ValueError("defaults: an object of the settings to change")
        rl = self.reasoning_launch or {}
        new = dict(self.page_defaults or {})
        for k, v in changes.items():
            if k not in page.DEFAULT_KEYS:
                raise ValueError(f"{k}: not a setting the page can change")
            launched = self.sampling_launch.get(k) if k in page.SAMPLING_DEFAULT_KEYS else rl.get(k)
            if launched is not None:
                raise ValueError(f"{k} is set on the server's command line or in its config file: change it there")
            if v is None:
                new.pop(k, None)
            else:
                new[k] = page.check_default(k, v)
        with page.LOCK:                                  # (v0.16) another writer's change is never undone
            kept = page.load(ps["path"])
            kept["defaults"] = new
            page.save(ps["path"], kept)
        for s in self._settings_engines():               # (v0.18) --gpu-mode pool: a request reads those of the engine it is given
            s.page_defaults = new
            s.apply_answer_defaults()
        print(f"[server] answer defaults: {', '.join(f'{k}={v}' for k, v in new.items()) or 'none from the page'}", flush=True)
        return {"status": "ok", "defaults": self.answer_defaults()}

    def engine_running(self) -> list | None:
        """(v0.13, the configurator's "What the engine runs with") each flag the engine was started with, its value and where it
        comes from: the config file, the command line, this page (the context and the image input), the default the server
        picked for them, the engine's own choice of cards, or the server itself (the model file's path, its own switches)."""
        from serve.config import engine_groups
        spawn = getattr(self.engine, "spawn", None)
        if not spawn:
            return None
        ps, given = self.page_settings or {}, self.engine_from or {}
        page_sources = {"--max-context": ps.get("context_source"), "--vision": ps.get("vision_source"),
                        "--spec": ps.get("drafts_source"),
                        **{CHOICES[k].flag: v.get("source") for k, v in (ps.get("choices") or {}).items()}}
        out = []
        for g in engine_groups(list(spawn[1])):
            flag = g[0].split("=", 1)[0]
            if not flag.startswith("--"):
                continue
            value = " ".join(g[1:]) if len(g) > 1 else (g[0].split("=", 1)[1] if "=" in g[0] else "")
            src = page_sources.get(flag)
            if src in ("page", "default"):
                source = src
            elif src in ("command line", "slots"):
                source = "command line"
            elif flag in given.get("command line", ()):
                source = "command line"
            elif flag in given.get("config", ()):
                source = "config"
            elif flag in ("--gpu", "--gpu-mode", "--gpu-share"):
                source = "engine"
            else:
                source = "server"
            out.append({"flag": flag, "value": value, "source": source})
        return out

    # ---- (Lapilli) the Engine settings of the server's own page ----
    def engine_settings(self) -> dict:
        """GET /api/engine-settings: the context and image input this model runs with, what the page may offer, where
        each comes from (the command line wins and cannot be changed here), and the last change's state."""
        from serve.engine import settings as page
        ps = self.page_settings or {}
        spawn = getattr(self.engine, "spawn", None)
        native = ps.get("native_context")
        ctx = page.context_of(list(spawn[1])) if spawn else None
        with self.vram_cv:
            queued = dict(self.settings_queued) if self.settings_queued is not None else None
            state = dict(self.settings_state)
        if state.get("status") == "pending":
            state.update(self._settings_waiting())
        return {"supported": bool(ps) and spawn is not None,
                "context": {"value": ctx, "serving": getattr(self.engine, "max_context", None) if self.loaded() else None,
                            "model_max": native, "default": page.default_context(native),
                            "choices": page.context_choices(native), "source": ps.get("context_source")},
                "vision": {"value": "on" if self.vision is not None else "off", "available": bool(ps.get("vision_available")),
                           "source": ps.get("vision_source")},
                # (v0.13) the drafts: on, or off (--spec 0); the window the engine runs (its INFO spec=, else its plan's)
                "drafts": {"value": "off" if page.spec_of(list(spawn[1]) if spawn else []) == 0 else "on",
                           "window": self._draft_window(), "available": self._drafts_available(),
                           "source": ps.get("drafts_source")},
                # (v0.14) what only some models take: the cache's format, the same text run after run, the table in RAM
                **{k: {"value": page.choice_of(list(spawn[1]) if spawn else [], page.CHOICES[k], ps.get("arch")),
                       "choices": list(page.CHOICES[k].values[ps.get("arch")]), **v} for k, v in (ps.get("choices") or {}).items()},
                "loaded": self.loaded(), "queued": queued, "state": state,
                # (v0.13) the answers' defaults, changed without a restart (set_answer_defaults); what the engine runs with
                "defaults": self.answer_defaults() if ps.get("path") else None, "running": self.engine_running(),
                "lora": self.page_lora_view()}                  # (v0.16) the LoRA adapters

    def page_lora_view(self) -> dict | None:
        """(Lapilli, v0.16) GET /api/engine-settings "lora": whether this model takes adapters (its engine's word: INFO lora=,
        kept from its last start while it does not run; None before its first), why not, whether the page may change them
        (`locked`: the command line's, a pool's, or --adapter's), the adapters folder and its files, each judged once here
        (serve/api/lora.py folder_entries), the page's kept adapters, and what serves now: each adapter placed (rank and
        VRAM as the engine said), the names they give the model, the VRAM the engine sets aside for them, and what the last
        start left out. None for a model whose page has no such settings."""
        from serve.api.lora import (LOCKED_ADAPTED, LOCKED_COMMAND_LINE, LOCKED_POOL, cannot_apply, folder_entries, kept_mib,
                                    places_of)
        ps = self.page_settings or {}
        lp = ps.get("lora")
        if lp is None:
            return None
        info = getattr(self.engine, "info", None) if self.loaded() else None
        if isinstance(info, dict) and info:
            places = places_of(info)
            places = -1 if places is None else places
        else:
            places = lp.get("places")
        available = None if places is None else places > 0
        why_not = None if available is not False else cannot_apply({} if places == -1 else {"lora": places})
        locked = LOCKED_COMMAND_LINE if lp.get("source") == "command line" else LOCKED_POOL if lp.get("pool") else \
            LOCKED_ADAPTED if lp.get("adapted") else None
        lora = self.lora
        return {"available": available, "why_not": why_not, "source": lp.get("source"), "locked": locked,
                "folder": lp.get("folder"),
                "files": folder_entries(lp["folder"], ps.get("arch")) if available and lp.get("folder") and not locked else [],
                "kept": lp.get("kept"),
                "serving": {"adapters": lora.page_view() if lora is not None else [],
                            "names": [{"name": n, "adapters": ads} for n, ads in lora.alias_rows()] if lora is not None else [],
                            "set_aside_mib": kept_mib(self.engine) if self.loaded() else None,
                            "left_out": list(lp.get("left_out") or [])}}

    def check_page_lora(self, value, taken=()) -> dict:
        """(Lapilli, v0.16) The page's adapters as POST /api/engine-settings sends them, checked before the restart: the shape
        and the options' rules (check_page), each file inside the adapters folder (api_path, the API's own rule and
        sentences) and not one the engine refuses for certain (refused_file), the names free (`taken`: the other models'
        names; this model's own, its file's and those POST /v1/load_lora_adapter gave), 8 adapters at most with the API's,
        and the room the command line keeps (--lora-vram-mib). The kept form; LoraError (400, 404, 409) says why not."""
        from pathlib import Path as P
        from serve.api.lora import (LOCKED_ADAPTED, LOCKED_COMMAND_LINE, LOCKED_POOL, MOST_LOADED, Adapters, check_page, mib,
                                    need_bytes, refused_file, size_of)
        ps = self.page_settings or {}
        lp = ps.get("lora")
        if lp is None or getattr(self.engine, "spawn", None) is None:
            raise LoraError("lora: this server cannot change its adapters from the page")
        if lp.get("source") == "command line":
            raise LoraError(f"lora: {LOCKED_COMMAND_LINE}")
        if lp.get("pool"):
            raise LoraError(f"lora: {LOCKED_POOL}")
        if lp.get("adapted"):
            raise LoraError(f"lora: {LOCKED_ADAPTED}")
        view = self.page_lora_view()
        if view["available"] is None:
            raise LoraError("lora: what this model takes is known once it has loaded: load it first")
        if view["available"] is False:
            raise LoraError(view["why_not"])
        block = check_page(value)
        probe = Adapters([], folder=P(lp["folder"]))
        api = [a for a in (self.lora.adapters() if self.lora is not None else []) if a.from_api]
        reals = []
        for item in block["adapters"]:
            real = probe.api_path(item["file"])          # 404 for a file that is not there, 400 for one outside the folder
            why = refused_file(real, ps.get("arch"))
            if why is not None:
                raise LoraError(why)
            if any(x.name == item["name"] for x in api):
                raise LoraError(f"lora: the name {item['name']} is taken", 409)
            reals.append(real)
        if len(reals) + len(api) > MOST_LOADED:
            raise LoraError(f"lora: {len(reals) + len(api)} adapters with those the API loaded, the most is {MOST_LOADED}")
        own = {n for n in self.served_names() if n not in (self.lora.alias_names() if self.lora is not None else [])}
        api_names = {x.name for x in api}
        for alias in block["names"]:
            if alias in taken or alias in own or alias in api_names:
                raise LoraError(f"lora: the name {alias} is taken", 409)
        given = lp.get("room_given")
        if given is not None and reals:
            need = mib(need_bytes([size_of(r) for r in reals] + [Adapters.size(x) for x in api]))
            try:
                have = int(given)
            except ValueError:
                have = 0
            if have < need:
                raise LoraError(f"lora: these adapters need {need} MiB of VRAM, --lora-vram-mib {given} keeps less: give "
                                f"--lora-vram-mib {need} or more on the command line")
        return block

    def _draft_window(self) -> int | None:
        """The draft window the engine runs: its own INFO spec= once loaded, else the plan's at start."""
        try:
            n = int((getattr(self.engine, "info", None) or {}).get("spec")) if self.loaded() else None
        except (TypeError, ValueError):
            n = None
        return n if n is not None else (self.page_settings or {}).get("drafts_window")

    def _drafts_available(self) -> bool:
        """Whether this model has a drafter: the engine planned a window, or the page turned the drafts off (it offered that
        only for a model that had one; the setting lives next to this very model file)."""
        ps = self.page_settings or {}
        w = ps.get("drafts_window")
        return (isinstance(w, int) and w > 0) or ps.get("drafts_kept") == "off" or (self._draft_window() or 0) > 0

    def request_engine_settings(self, context=None, vision=None, drafts=None, lora=None, taken=(), **choices) -> dict:
        """POST /api/engine-settings: queue a new context and/or image input. Applied by restarting the engine once
        the running requests have finished (new ones wait meanwhile, as for a resize), kept for the next start; a
        context the cards cannot hold goes back to the previous settings and says why. ValueError: refused."""
        from serve.engine import settings as page
        ps = self.page_settings
        if not ps or getattr(self.engine, "spawn", None) is None:
            raise ValueError("this server cannot change its engine settings")
        job = {}
        if context is not None:
            if ps.get("context_source") == "command line":
                raise ValueError("the context is set on the server's command line (--max-context): change it there")
            job["context"] = page.check_context(context, ps.get("native_context"))
        if vision is not None:
            if vision not in ("on", "off"):
                raise ValueError("vision: on or off")
            if ps.get("vision_source") == "command line":
                raise ValueError("image input is set on the server's command line (--vision): change it there")
            if vision == "on" and not ps.get("vision_available"):
                raise ValueError("this model file carries no image projector")
            job["vision"] = vision
        if drafts is not None:
            if drafts not in ("on", "off"):
                raise ValueError("drafts: on or off")
            if ps.get("drafts_source") == "command line":
                raise ValueError("the drafts are set on the server's command line or in its config file (--spec): change it there")
            if not self._drafts_available():
                raise ValueError("this model has no drafter")
            job["drafts"] = drafts
        for k, value in choices.items():                 # (v0.14) the cache's format, the same text run after run, the table in RAM
            if value is None:
                continue
            c, known = page.CHOICES[k], (ps.get("choices") or {}).get(k)
            if known is None:
                raise ValueError(f"{k}: this model has no such setting")
            if known["source"] == "command line":
                raise ValueError(f"{k}: set on the server's command line or in its config file ({c.flag}): change it there")
            values = c.values[ps["arch"]]
            if value not in values:
                raise ValueError(f"{k}: {' or '.join(values)}")
            free = _ram_free_gib() if value == "ram" else None
            if free is not None and free < known["gib"] + TABLE_ROOM_GIB:
                raise ValueError(f"the table takes up to {known['gib']:.0f} GB of RAM, and {free:.0f} GB are free")
            job[k] = value
        if lora is not None:                             # (v0.16) the LoRA adapters: their own checks (check_page_lora)
            job["lora"] = self.check_page_lora(lora, taken)
        if not job:
            raise ValueError("nothing to change: give context, vision and/or drafts")
        with self.vram_cv:
            if self.settings_queued is not None and self.settings_queued is not self.settings_taken:
                job = {**self.settings_queued, **job}    # (v0.18) the one that waits already was accepted too: both are applied
            for s in self.pool_others:                   # (v0.18) --gpu-mode pool: new requests wait at each engine of the model
                with s.vram_cv:
                    s.settings_queued = job
            self.settings_queued = job
            self.settings_state = {"status": "pending", "at": int(time.time()), **job}
            if self.settings_worker is None:
                self.settings_worker = threading.Thread(target=self._settings_worker, daemon=True)
                self.settings_worker.start()
        return {"status": "pending", **job, **self._settings_waiting()}

    def _settings_waiting(self) -> dict:
        """(Lapilli, v0.16) What a queued engine settings change waits for, said in the POST's answer and in the GET's state:
        {"waiting_for": "response"} while a response is written (the restart comes at its end, new requests waiting behind
        it), "wake" while POST /sleep holds the model (its cards are another program's until POST /wake: _settings_gap); {}
        when nothing is: the restart starts now. The page says "Waiting for the current response to finish…" only in the
        first case (it said it at rest too, before the restart). Read at each answer, never kept in the state."""
        engines = self._settings_engines()
        if any(s.external_sleep for s in engines):
            return {"waiting_for": "wake"}
        with self.status_lock:                           # one lock for the engines of a pool (share_model_state)
            return {"waiting_for": "response"} if any(s.live_reqs or s.status.get("busy") for s in engines) else {}

    def _page_adapters(self, block: dict, args: list[str]) -> tuple:
        """(Lapilli, v0.16) The Apply's adapters: the page's (strict: a file gone since the POST is a LoraError), then those
        POST /v1/load_lora_adapter loaded, as at any start; a name the page no longer gives answers a 404 that says so, never
        the model alone; and the engine's arguments with the room they take (--lora-vram-mib, start_room's count), unless
        the command line keeps its own. (Adapters or None, arguments)."""
        from pathlib import Path as P
        from serve.api.lora import Adapters, start_room
        lp = self.page_settings["lora"]
        old = self.lora
        new, _ = Adapters.from_page(block, P(lp["folder"]), strict=True)
        api = [a for a in (old.adapters() if old is not None else []) if a.from_api]
        removed = (set(old.alias_names()) if old is not None else set()) - set(block.get("names") or {}) - {a.name for a in api}
        if new is None and (api or removed or (old is not None and old.gone)):
            new = Adapters([], text_only=block.get("without_image_part") is True, folder=P(lp["folder"]))
        if new is not None:
            for a in api:
                new.adopt(a)
            if old is not None:
                new.gone.update(old.gone)
            new.left.update({n: "the page no longer gives this name" for n in removed})
        if lp.get("room_given") is None and lp.get("room_flag", True):
            out, i = [], 0
            while i < len(args):
                w = args[i]
                if w == "--lora-vram-mib":
                    i += 2
                    continue
                if not w.startswith("--lora-vram-mib="):
                    out.append(w)
                i += 1
            args = out + start_room(new, None)[0]
        return new, args

    def _settings_worker(self) -> None:
        """Apply the queued settings at the first gap: the running requests finish, new ones wait (`_vram_gate`)."""
        try:
            while not self.stopping.is_set():
                with self.vram_cv:
                    job = self.settings_queued
                    if job is None:
                        self.settings_worker = None      # with the look at the queue: a change that comes now starts its own
                        return
                if self._apply_engine_settings(job, 0.2) is None:
                    time.sleep(0.05)
        finally:
            with self.vram_cv:
                if self.settings_worker is threading.current_thread():
                    self.settings_worker = None
            for s in self._settings_engines():
                with s.vram_cv:
                    if self.stopping.is_set():
                        s.settings_queued = None
                    s.vram_cv.notify_all()

    def _set_engine_vision(self, on: bool, keep=None) -> None:
        """The server side of the in-engine encoder: `keep` (the previous one) back, a new one, or none."""
        if not on:
            self.vision = None
        elif keep is not None:
            self.vision = keep
        elif self.vision is None:
            from serve.engine.vision import EngineVision
            v = EngineVision({"mode": "dynamic", "gpu": True})
            v.attach(self.engine)
            self.vision = v

    def _settings_engines(self) -> list:
        """The engines a change of the page restarts: this one and, with --gpu-mode pool, the model's others."""
        return [self, *self.pool_others]

    def _settings_gap(self, held: list, wait: float) -> bool:
        """This engine at a gap: its turn and its control lines taken within `wait` seconds each (their releases added to `held`), no
        request running, and no POST /sleep holding it: its cards are then another program's until POST /wake."""
        def take(lock):
            return lock.acquire(timeout=wait) if wait else lock.acquire(blocking=False)
        if self.external_sleep or not take(self.fifo):
            return False
        held.append(self.fifo.release)
        ctl = getattr(self.engine, "ctl", None) if getattr(self.engine, "batch", 0) else None
        if ctl is not None:
            if not take(ctl):
                return False
            held.append(ctl.release)
        return not (self.live_reqs or self.external_sleep)

    def _settings_args(self, job: dict) -> list[str]:
        """This engine's own arguments with the job's context, image input, drafts and choices."""
        from serve.engine import settings as page
        args = list(self.engine.spawn[1])
        if "context" in job:
            args = page.with_context(args, job["context"])
        if "vision" in job:
            args = page.with_vision(args, job["vision"] == "on")
        if "drafts" in job:
            args = page.with_drafts(args, job["drafts"] == "on")
        for k in page.CHOICES:
            if k in job:
                args = page.with_choice(args, page.CHOICES[k], job[k])
        return args

    def _settings_parked(self) -> bool:
        """Parked in RAM by the model cache: its cards are another model's, and it is not restarted beside that one."""
        return self.parked and getattr(self.engine, "asleep", False) is True

    def _change_engine(self, job: dict, args: list[str], lora) -> tuple:
        """This engine ended and, when it ran, started again with `args`: (what ran before, for _change_back; its failure or None)."""
        eng, parked = self.engine, self._settings_parked()
        ran = self.loaded() and not parked
        before = (eng.spawn, self.vision, self.lora, ran)
        if parked:
            eng.discard()                                # ended there without its GPU memory back
        elif ran:
            eng.unload()
        eng.spawn = (eng.spawn[0], args) + tuple(eng.spawn[2:])
        self.lora = lora
        tries = self.start_tries
        self.start_tries = 1                             # a context that does not fit is said at once, not three times
        self.lora_strict = "lora" in job                 # (v0.16) an adapter the engine refuses fails the Apply
        try:
            if "vision" in job:                          # (v0.19) makes a folder: a full disk is a failure as the others
                self._set_engine_vision(job["vision"] == "on")
            if ran:
                self.ensure_loaded(ctl_held=True)
        except Exception as e:                           # EngineStartError, GpuBusy, EngineDied: back to what ran
            return before, e
        finally:
            self.start_tries = tries
            self.lora_strict = False
        return before, None

    def _change_back(self, job: dict, before: tuple) -> str | None:
        """What _change_engine replaced, started again when it ran; the words of its own failure, or None."""
        spawn, vision, lora, ran = before
        if ran:
            try:
                self.engine.unload()
            except Exception:
                pass
        self.engine.spawn = spawn
        if "vision" in job:
            if self.vision is not None and self.vision is not vision:
                self.vision.close()                      # it never served: its work folder goes
            self._set_engine_vision(vision is not None, vision)
        self.lora = lora                                 # (v0.16) the adapters that ran, with their names
        if not ran:
            return None
        try:
            self.ensure_loaded(ctl_held=True)
        except Exception as e:
            why = str(e).strip() or type(e).__name__
            print(f"[server] warning: the previous engine settings did not start either ({why})", flush=True)
            return why
        return None

    def _apply_engine_settings(self, job: dict, wait: float) -> dict | None:
        """Restart the engine (with --gpu-mode pool, each of the model's engines in turn) with the job's settings when the turn and the
        control lines come free within `wait` seconds and no request runs; None otherwise (the job stays queued). One that does not
        start puts them all back. The state says ok or failed."""
        from serve.engine import settings as page
        engines, held, done = self._settings_engines(), [], False
        try:
            if not all(s._settings_gap(held, wait) for s in engines):
                return None
            with self.vram_cv:
                if self.settings_queued is not job:      # replaced meanwhile: the worker takes the newer one
                    return None
                self.settings_taken = job
                self.settings_state = {"status": "applying", "at": int(time.time()), **job}
            plans = [(s, s._settings_args(job), s.lora) for s in engines]
            if "lora" in job:                            # (v0.16) the page's adapters, then the API's, and their room; never a pool's
                try:
                    new_lora, args = self._page_adapters(job["lora"], plans[0][1])
                except LoraError as e:                   # a file gone since the POST: nothing restarted, nothing kept
                    print(f"[server] warning: engine settings not applied ({e})", flush=True)
                    self.settings_state = {"status": "failed", "error": str(e), "restored": True, "at": int(time.time()), **job}
                    done = True
                    return dict(self.settings_state)
                plans = [(self, args, new_lora)]
            what = ", ".join(f"{k} {v}" if k != "lora" else
                             f"lora {len(v['adapters'])} adapters and {len(v['names'])} model names" for k, v in job.items())
            running = sum(s.loaded() and not s._settings_parked() for s in engines)
            print(f"[server] engine settings: {what}" + (" (applied when the model loads)" if not running else " (restarting the engine)"
                                                         if running == 1 else f" (restarting {running} engines)"), flush=True)
            changed, failure = [], None
            for s, args, lora in plans:
                try:
                    before, failure = s._change_engine(job, args, lora)
                except EngineStuck as e:                 # (v0.18) the engine that runs does not end: it keeps its settings, and holds no request
                    failure = e
                    break
                changed.append((s, before))
                if failure is not None:
                    break
            if failure is not None:
                why = str(failure).strip() or type(failure).__name__
                print(f"[server] warning: engine settings not applied ({why}): back to the previous ones", flush=True)
                again = None                             # the previous settings' own failure, if they fail too
                for s, before in changed:
                    again = s._change_back(job, before) or again
                # restored: the page says "back on the previous settings" from this field, not from the error's words
                self.settings_state = {"status": "failed", "error": why, "restored": again is None,
                                       **({"restore_error": again} if again else {}), "at": int(time.time()), **job}
                done = True
                return dict(self.settings_state)
            for _, (_, vision, _, _) in changed:
                if job.get("vision") == "off" and vision is not None:
                    try:
                        vision.close()
                    except Exception:
                        pass
            ps = self.page_settings
            with page.LOCK:                              # (v0.16) another writer's change is never undone
                kept = page.load(ps["path"])
                if "context" in job:
                    kept["max_context"] = job["context"]
                    ps["context_source"] = "page"
                if "vision" in job:
                    kept["vision"] = job["vision"]
                    ps["vision_source"] = "page"
                if "drafts" in job:
                    kept["drafts"] = ps["drafts_kept"] = job["drafts"]
                    ps["drafts_source"] = "page"
                for k in page.CHOICES:
                    if k in job:
                        kept[k] = job[k]
                        ps["choices"][k]["source"] = "page"
                if "lora" in job:                            # (v0.16) kept for the next start, the page's from now on
                    kept["lora"] = job["lora"]
                    ps["lora"].update(kept=job["lora"], source="page", left_out=[])
                note = None
                try:
                    page.save(ps["path"], kept)
                except OSError as e:
                    note = f"not kept for the next start ({e})"
                    print(f"[server] warning: engine settings applied, {note}", flush=True)
            self.settings_state = {"status": "ok", "at": int(time.time()), **job, **({"note": note} if note else {})}
            done = True
            return dict(self.settings_state)
        finally:
            for release in reversed(held):
                release()
            for s in engines:
                with s.vram_cv:
                    if done and s.settings_queued is job:   # a newer one stays queued
                        s.settings_queued = None
                    s.vram_cv.notify_all()

    def _unqueue(self, wait_key) -> None:
        """The request is no longer waiting."""
        with self.status_lock:
            self.status["queued"] -= 1
            self.waiting.pop(id(wait_key), None)

    def _wait_turn(self, cancel, wait_key, turn, place=None):
        """Wait for the request's turn, yielding ("ping", None) keep-alives. True: the engine, as it is now, runs several at once; False:
        the request holds the FIFO, its release registered on `turn`; None: cancelled while queued (already unqueued, `turn` closed)."""
        try:
            open_gate = yield from self._vram_gate(cancel)   # a queued VRAM resize goes first
        except BaseException:                        # the consumer closed us at a ping: no longer queued
            self._unqueue(wait_key)
            raise
        if not open_gate:                            # cancelled while queued
            self._unqueue(wait_key)
            return None
        if getattr(self.engine, "batch", 0):         # batch slots run requests concurrently, so no fifo
            return True
        # A request waiting for the single turn sends a keep-alive now and then, so a client with a stream idle
        # timeout does not abort a healthy queued request; one that left while queued gives its place up.
        got = False
        try:
            while not got and not cancel.is_set():
                got = self.fifo.acquire(timeout=QUEUE_BEAT_S, place=place)   # (Lapilli) the line keeps arrival order
                if got:
                    turn.callback(self.fifo.release)
                elif cancel.is_set():
                    break
                else:
                    yield "ping", None
        except BaseException:                        # the consumer closed us at a ping: no longer queued
            self._unqueue(wait_key)
            raise
        if not got or cancel.is_set():
            turn.close()                             # cancellation may win while the FIFO is acquired
            self._unqueue(wait_key)
            return None
        if getattr(self.engine, "batch", 0):         # (Lapilli) it started again meanwhile, with batch slots
            turn.close()
            return True
        return False

    def _load_in_turn(self, par, turn, place=None):
        """(Lapilli) ensure_loaded under the FIFO, which `turn` holds already unless `par`, yielding ("ping", None) keep-alives while it
        lasts. An engine that turns out to run one request at a time (the page's "Requests served at once", changed since _wait_turn)
        leaves it to this one until its end."""
        with contextlib.ExitStack() as start:            # of its own: `turn` also holds what lasts as long as the request
            if par:
                while not self.fifo.acquire(timeout=QUEUE_BEAT_S, place=place):
                    yield "ping", None
                start.callback(self.fifo.release)
            if self._ready():
                self.ensure_loaded()
            else:                                        # the engine ended while the request waited: minutes, for a large model
                yield from self._load_beating()
            if par and not getattr(self.engine, "batch", 0):
                turn.enter_context(start.pop_all())

    def _load_beating(self):
        """ensure_loaded in a thread, with keep-alives until its end; what it raises is raised here."""
        failed = []

        def load():
            try:
                self.ensure_loaded()
            except BaseException as e:
                failed.append(e)
        loading = threading.Thread(target=load, daemon=True)
        loading.start()
        try:
            loading.join(QUEUE_BEAT_S)
            while loading.is_alive():
                yield "ping", None
                loading.join(QUEUE_BEAT_S)
        finally:                                         # the client left: the turn is this load's until its end all the same
            loading.join()
        if failed:
            raise failed[0]
