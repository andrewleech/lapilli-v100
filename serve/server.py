"""OpenAI, Anthropic and Responses endpoints over engines that map token ids to tokens, one model loaded at a time.

    basalt serve --model FILE.basalt [--alias NAME] [--host H] [--port P] [--gpu 0,1] [--api-key KEY] ...
    basalt serve FILE.basalt [--vision dynamic] ... --gpu-plan  (one JSON plan, no API listener)
    python -m serve.server --model FILE.basalt --engine-bin bin/basalt ...
    python -m serve.server --config config.json          (each entry of its "models" is one model)
    python -m serve.server --mock-engine --port 8080

The engine boundary is `Engine.generate(prompt_ids, max_new, sampling, cancel)` -> token ids. ProcessEngine keeps
one `basalt --serve` process resident; MockEngine is a scripted stand-in for tests. Prompts that do not fit the
context are rejected with a 400, never truncated.
"""
from __future__ import annotations

import faulthandler
import json
import os
import secrets
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

if sys.version_info < (3, 12):
    print("[server] error: Python 3.12 or newer is required", file=sys.stderr)
    raise SystemExit(2)

faulthandler.enable()   # a segfault leaves a Python traceback on stderr, before the serve imports can crash too

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # also runnable as a script
from serve import ROOT, service  # noqa: E402
from serve.config import (build_parser, catalog_settings, check_engine_flags,  # noqa: E402
                          engine_build_of, engine_flags_of, engine_groups, grammar_words, model_line, model_settings,
                          more_samplers_on, settings_view,
                          sampling_defaults_from_config, sampling_items, shared_line, slots_text,
                          start_items, with_spec)
from serve.engine import process as engine_process  # noqa: E402
from serve.engine import lifeline  # noqa: E402
from serve.util.telemetry import machine_cards  # noqa: E402
from serve.start_checks import check_model_cache, check_settings, check_start, model_file_problems, pack_model  # noqa: E402
from serve.engine.errors import EngineStartError  # noqa: E402
from serve.engine.image_source import image_sources_of  # noqa: E402
from serve.engine.flags import flag_int, flag_value  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.config_edit import ConfigEditor  # noqa: E402
from serve.config_text import ConfigText
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.engine.vision import (EngineVision, Vision, check_gpu, child_env, engine_args, flag_refused, gpu_card_name,  # noqa: E402
                                 VIDEO_MAX_TOKENS, gpu_text, gpus_in_play, model_plan, vision_card, vision_env, vision_item)
from serve.adapted import adapted_services  # noqa: E402
from serve.models import dialect_for  # noqa: E402
from serve.handler import Server, listen_socket, serve  # noqa: E402
from serve.security import (LOOPBACK_NAMES, allowed_hosts_of, api_key_from_file, api_key_of,  # noqa: E402
                            exposed_without_key, lan_addresses, origins_of, url_host)
from serve.router import Router  # noqa: E402
from serve.startup import Registry, Shared  # noqa: E402
from serve.images_cards import give_cards  # noqa: E402
from serve.api.lora import (ALWAYS_ADAPTED, FOLDER as LORA_FOLDER, Adapters, LoraError, always_adapted, parse_alias,  # noqa: E402
                            start_room)
from serve.service_sleep import meminfo_mib  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.engine.progress import load_progress                             # noqa: E402
from serve.util.logbuf import ColorStream, LogBuffer, TeeStream, tail_file  # noqa: E402
from serve.util.loglevel import ERR, WARN, LevelReader                     # noqa: E402
from serve.util.console import LEGEND, tagged  # noqa: E402
from serve.util.lazy import Lazy  # noqa: E402
from serve.util.parallel import parallel_map  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402


SWAP_START_TRIES = 2      # a swap's load: a second try for VRAM still being released, not a third for clients to wait on


class ModelError(Exception):
    """One model's checks failed: the server goes on without it, and says why."""


def fail(msg: str) -> None:
    """Print a startup error and exit with status 2."""
    print(f"[server] error: {msg}", file=sys.stderr)
    raise SystemExit(2)


def warn_tight_ram(arena_mib) -> None:
    """Warn at start when less than ~6 GB of RAM is left beside the expert arena (INFO arena_mib)."""
    if not isinstance(arena_mib, int) or arena_mib <= 0:
        return
    try:
        import psutil
        total = psutil.virtual_memory().total
    except Exception:  # noqa: BLE001 - psutil is optional here
        return
    left = total / 2**30 - arena_mib / 1024
    if left < 6:
        print(tagged("warning", f"low RAM: {left:.1f} of {total / 2**30:.0f} GB left after experts"), flush=True)


def grammar_entry(on: bool, cli: list[str], used: list[str]) -> tuple[bool, str] | None:
    """(on, origin) for the startup line when the command line or the config file set grammar; None for the default."""
    names = ("--grammar", "--no-grammar")
    origin = "cli" if any(w in names for w in cli) else "config" if any(w in names for w in used) else ""
    return (on, origin) if origin else None


def open_when_ready(svc, url, now=False, opener=None):
    """Open the page once, after the first weights load; at once when no load is under way (mock, lazy)."""
    if opener is None:
        import webbrowser
        opener = webbrowser.open
    if now:
        opener(url)
        return
    done, previous = [], svc.on_loaded

    def loaded():
        if previous is not None:
            previous()
        if not done:
            done.append(1)
            opener(url)
    svc.on_loaded = loaded


def check_listener(host: str, port: int, flag: str) -> None:
    """Probe the same socket the server uses, including its address family and bind options."""
    if not 0 <= port <= 65535:
        raise ValueError(f"{flag} {port} must be between 0 and 65535")
    Server((host, port), BaseHTTPRequestHandler).server_close()


def check_web_listener(a) -> str:
    """Check the page's own listener when configured and return its bind address, for both serve and doctor."""
    if a.web_host is not None and a.web_port is None:
        raise ValueError("--web-host needs --web-port N")
    if a.web_port is not None and a.web_port == a.port:
        raise ValueError("--web-port must differ from --port")
    web_host = a.web_host or "127.0.0.1"                # the page stays on this PC unless --web-host says otherwise
    if a.web_port is not None:
        try:                                             # fail fast if the web port is taken
            check_listener(web_host, a.web_port, "--web-port")
        except OSError:
            raise ValueError(f"port {a.web_port} is in use (--web-port N)") from None
    return web_host


def pool_plans(engine_bin, model, gpu, words) -> list[dict]:
    """Resolve each replica as a single-GPU engine, including CUDA visibility and model flag validation."""
    requested = gpu_text(gpu)
    if requested == "all":
        first = model_plan(engine_bin, model, "0", words)
        count = first.get("visible_count", 0)
        if count < 2:
            raise ValueError("gpu-mode pool: gpu all needs two or more visible GPUs")
        plans = [first] + [model_plan(engine_bin, model, str(i), words) for i in range(1, count)]
    else:
        plans = [model_plan(engine_bin, model, card.strip(), words) for card in requested.split(",")]
    cards = [plan["cards"][0] for plan in plans]
    identities = [card["smi"] if card["smi"] >= 0 else card["token"] for card in cards]
    if len(set(identities)) != len(cards):
        raise ValueError("gpu-mode pool: GPU selections must refer to distinct physical GPUs")
    return plans


def replica_configs(cfg: dict) -> list[dict]:
    """Give each replica its own CUDA view, engine log and disk conversation cache."""
    if "pool_plans" not in cfg:
        return [cfg]
    share = f"pool-{os.getpid()}-{secrets.token_hex(6)}"
    replicas = []
    cards = cfg.get("max_running_cards")                # per-card slot counts, checked in check_model
    for i, plan in enumerate(cfg["pool_plans"]):
        card = plan["cards"][0]
        suffix = f"gpu-{card['smi'] if card['smi'] >= 0 else card['visible']}"
        log = Path(cfg["log"])
        args = cfg["args"] + ["--gpu", "0"]
        if cards:
            # this card's own slot count in place of the shared (largest) one
            args = list(args)
            if "--max-running" in args:
                args[args.index("--max-running") + 1] = str(cards[i])
            else:
                args += ["--max-running", str(cards[i])]
        where = flag_value(args, "--conversation-cache-dir")
        if where:
            args += ["--conversation-cache-dir", str(Path(where) / suffix)]
        replicas.append({**cfg, "gpu": plan["devices"], "gpu_smi": [card["smi"]], "args": args,
                         "ram_table_share": share,
                         "log": str(log.with_stem(f"{log.stem}-{suffix}")),
                         "start_lines": plan.get("notes") or [],
                         "items": [*cfg["items"], f"pool replica {suffix}"]})
    return replicas


def plan_of(a, file_engine: list[str], cli_engine: list[str]):
    """The engine's gpu plan for a model (see model_plan), or the ValueError it gave; None for a model with no engine to
    ask. It runs the engine, so the models' plans are asked for at once."""
    if not pack_model(a) or a.mock_engine:
        return None
    try:
        if gpu_text(a.gpu_mode) == "pool":
            return pool_plans(a.engine_bin, a.model, a.gpu, file_engine + cli_engine)
        return model_plan(a.engine_bin, a.model, a.gpu, file_engine + cli_engine, a.gpu_mode, a.gpu_share)
    except ValueError as e:
        return e


def page_settings_for(a, file_engine: list[str], cli_engine: list[str]) -> tuple:
    """(Lapilli) The context and image input this model starts with (serve/engine/settings.py): the command line or
    --config first, then what the server's page kept for this model file, then the defaults. A context it picks is added
    to `cli_engine`, so the engine's plan (plan_of) sees it. (The --vision mode, what the page needs to show and change)
    for check_model; (a.vision, None) for a file it cannot read."""
    from serve.engine import modelfile
    from serve.engine import settings as page
    try:
        mf = modelfile.ModelFile(a.model)
        meta = json.loads(mf.read("meta"))
    except Exception:                                    # an unreadable file: model_config says what is wrong with it
        return a.vision, None
    store = modelfile.cache_dir(mf) / page.FILE
    saved = page.load(store)
    native = page.native_context(meta)
    has_projector = modelfile.has_image_encoder(mf, meta)
    if page.flag_given(file_engine + cli_engine, "--max-context"):
        context_source = "command line"
    else:
        want = saved.get("max_context")
        if want:
            try:
                n = page.check_context(want, native)
                context_source = "page"
            except ValueError:
                n, context_source = page.default_context(native), "default"
        else:
            n, context_source = page.default_context(native), "default"
        cli_engine += ["--max-context", str(n)]
    mode = a.vision
    if mode is None:
        want = saved.get("vision")
        mode = "dynamic" if has_projector and want != "off" else "off"
        vision_source = "page" if want else "default"
    else:
        vision_source = "command line"
    # (v0.13) the drafts: --spec on the command line or in --config wins; the page keeps only "off" (adds --spec 0) or "on"
    drafts_kept = None
    if page.flag_given(file_engine + cli_engine, page.SPEC_FLAG):
        drafts_source = "command line"
    else:
        drafts_kept = saved.get("drafts")
        drafts_source = "page" if drafts_kept else "default"
        if drafts_kept == "off":
            cli_engine += [page.SPEC_FLAG, "0"]
    # (v0.14) the choices that only some models have (page.CHOICES): a flag the user gave wins; one that the models catalog advises for a
    # pack of the folder gives way to the page's
    arch, choices = (meta.get("gguf_kv") or {}).get("general.architecture"), {}
    for key, c in page.CHOICES.items():
        if arch not in c.values:
            continue
        given, want = page.flag_given(file_engine + cli_engine, c.flag), saved.get(key)
        if given and c.flag not in getattr(a, "advised", ()):
            choices[key] = {"source": "command line"}
            continue
        choices[key] = {"source": "page" if want in c.values[arch] else "default"}
        if want in c.values[arch]:
            if given:
                file_engine[:] = page.with_choice(file_engine, c, want)
            else:
                cli_engine += page.with_choice([], c, want)
    if "table" in choices:                              # what it takes in RAM: the section that holds it, at most
        choices["table"]["gib"] = round(next((mf.sections[s][1] for s in ("engram", "gguf") if s in mf.sections), 0) / (1 << 30), 1)
    # (v0.16) the LoRA adapters: any LoRA option on the command line or in --config wins over all the page's (the adapters'
    # numbers follow the options' order, which the two together would change unseen); the Adapters are made where the
    # command line's are (start_adapters)
    lora_given = bool(getattr(a, "lora", None) or getattr(a, "lora_alias", None)
                      or getattr(a, "lora_init_without_apply", False) is True or getattr(a, "lora_text_only", False) is True)
    # a model on several engines (--gpu-mode pool) takes its adapters from its command line only: what the page kept for it
    # before stays kept, unused, until it runs on one engine again (the page says so: LOCKED_POOL). So for a model whose every
    # request runs with an adapter of --adapter (LOCKED_ADAPTED): a request takes that one or a mix, never both
    pool = gpu_text(getattr(a, "gpu_mode", None)) == "pool"
    adapted = always_adapted(list(file_engine) + list(cli_engine))
    page_may = saved.get("lora") is not None and not pool and not adapted
    lora = {"source": "command line" if lora_given else "page" if page_may else "none",
            "folder": str(Path(a.model).resolve().parent / LORA_FOLDER), "kept": None if lora_given else saved.get("lora"),
            "places": saved.get("lora_places"), "pool": pool, "adapted": adapted, "left_out": []}
    return mode, {"path": str(store), "native_context": native, "context_source": context_source,
                  "arch": arch, "choices": choices,
                  "vision_source": vision_source, "vision_available": has_projector,
                  "drafts_source": drafts_source, "drafts_kept": drafts_kept,
                  "defaults": saved.get("defaults") or {},          # (v0.13) the page's kept answer defaults
                  "lora": lora}


def start_adapters(a, ps) -> Adapters | None:
    """(Lapilli) The adapters a model starts with: its command line's or --config's (--lora, --lora-alias...), else (v0.16) the
    ones its page keeps (Adapters.from_page: an adapter whose file is gone or no longer in the adapters folder is left out,
    never the model, and `ps` says what was). LoraError for a bad option of the command line."""
    lp = (ps or {}).get("lora") or {}
    if lp.get("source") != "page":
        return Adapters.from_options(a, a.model)
    if lp.get("room_refused"):                          # the room the command line keeps holds none of them
        return None
    adapters, left = Adapters.from_page(lp.get("kept"), Path(lp["folder"]))
    lp["left_out"] = left
    return adapters


def drop_taken_page_names(s, others, configured) -> None:
    """(Lapilli, v0.16) The model names the page's adapters give `s` that another model already has (one of `others`, one of
    the `configured` names, or its own): left out with a warning, never the model, which check_models would refuse."""
    lp = (getattr(s, "page_settings", None) or {}).get("lora") or {}
    if lp.get("source") != "page" or getattr(s, "lora", None) is None:
        return
    taken = {n for x in others if x is not s for n in x.served_names()} | set(configured) | {s.model}
    path = getattr(s.engine, "model_path", None)
    if isinstance(path, str) and path:
        taken.add(path.replace("\\", "/").rsplit("/", 1)[-1])
    for alias in s.lora.alias_names():
        if alias in taken:
            why = "another model of this server has the name"
            s.lora.drop_name(alias, why)
            lp.setdefault("left_out", []).append({"name": alias, "why": why})
            print(f"[server] warning: lora: the page's {alias} is left out: {why}", flush=True)


def names_of_others(m, models) -> list[str]:
    """(Lapilli, v0.16) The names the models served beside `m` take, from their checked settings (model, cfg): the name each
    one serves (cfg's model_name: a pack without --alias serves the name its file's meta gives, not its file's name), its
    alias and its file's name; and the names of the adapter entries, those of `m` too."""
    return [n for c, cfg in models if c is not m and c.model
            for n in ((cfg or {}).get("model_name") or c.alias or Path(c.model).name, c.alias or Path(c.model).name,
                      Path(c.model).name)] + [e.alias for c, _ in models for e, _ in getattr(c, "adapters", [])]


def print_gpu_plan(settings) -> int:
    """Print the native engine's plan for an explicit one-model serving command before opening the API listener."""
    a, _, file_engine, cli_engine = settings[0]
    if a.config or a.mock_engine or not a.model or gpu_text(a.gpu_mode) == "pool":
        fail("--gpu-plan needs one explicit --model, without --config, --mock-engine or --gpu-mode pool")
    if a.max_running_cards:
        fail("--gpu-plan takes one --max-running count for this model")
    problems = model_file_problems(settings)
    if problems:
        fail(problems[0])
    words = [word for word in cli_engine if word != "--gpu-plan"]
    try:
        check_settings(a, file_engine, words)
    except ValueError as e:
        fail(str(e))
    words = ["--serve", *words]
    if a.vision != "off":
        words.append("--vision" if a.vision == "dynamic" else "--vision-external")
    try:
        answer = model_plan(a.engine_bin, a.model, a.gpu, words, a.gpu_mode, a.gpu_share)
    except ValueError as e:
        fail(str(e))
    print(json.dumps(answer))
    return 0


def check_model(a, file_engine: list[str], cli_engine: list[str], used_argv: list[str], known, plan, page=None) -> dict:
    """What one configured model's file and flags imply, by the engine's own rules and without loading anything: its
    `plan` (plan_of) is the engine's answer, `page` (Lapilli) its page settings (page_settings_for). ModelError for what
    keeps the model from starting."""
    cfg = {}                                            # what the model file implies
    lines = cfg["start_lines"] = []                     # printed with the model's other lines once all are checked
    pack = pack_model(a)
    if pack:
        from serve.engine import modelfile
        try:
            check_engine_flags(file_engine, known, f"--config {a.config}")
            check_engine_flags(cli_engine, known, "command line")
        except ValueError as e:
            raise ModelError(str(e)) from None
        mode = a.vision
        if page is not None:                            # (Lapilli) the page's choice where the command line leaves it
            mode, cfg["page_settings"] = page
        spec = modelfile.ModelSpec(a.model, alias=a.alias, gpu=a.gpu,
                                   vision=False if a.mock_engine or mode == "off" else mode,
                                   engine_words=tuple(file_engine + cli_engine),
                                   vision_exe=a.vision_exe)
        try:
            cfg.update(modelfile.model_config(spec, a.engine_bin))
        except (OSError, ValueError, KeyError) as e:
            raise ModelError(f"{a.model}: {e}") from None
        if not a.mock_engine:
            # the engine's own choice and its own flag rules, printed once here; the engine then sees only these cards,
            # main first
            if isinstance(plan, ValueError):
                # (Lapilli) engine_groups from the module's imports: imported here, it would be local to the whole
                # function, and engine_from below would read it unbound
                groups = engine_groups(file_engine + cli_engine)
                kv = next((v for k, *v in reversed(groups) if k == "--kv"), [])
                hint = f" (requested --kv {kv[0]})" if kv else ""
                raise ModelError(f"{a.model}: {plan}{hint}")
            if isinstance(plan, list):
                cfg["pool_plans"], plan = plan, plan[0]
            # a per-card slot list ("max-running": "16,8") is a pool setting: one count per replica, in gpu order
            cards = getattr(a, "max_running_cards", None)
            if isinstance(cards, list) and cards:
                if "pool_plans" not in cfg:
                    raise ModelError(f"{a.model}: max-running {','.join(map(str, cards))}: one count per card needs "
                                     "gpu-mode pool; other modes take one number")
                if len(cards) != len(cfg["pool_plans"]):
                    raise ModelError(f"{a.model}: max-running names {len(cards)} counts for "
                                     f"{len(cfg['pool_plans'])} pool cards: give one per card, in the order of gpu")
                cfg["max_running_cards"] = list(cards)
            card = vision_card(mode)
            if card is not None:                       # a numbered sidecar card: the engine's sm_120 rule is the
                if gpu_card_name(card) is None:        # engine's; the sidecar is its own build and says whether
                    raise ModelError(f"vision: GPU {card} is not found by nvidia-smi")   # the sidecar checks the card itself
            for note in plan.get("notes") or []:
                lines.append(f"[server] {note}")
            if plan.get("warning"):
                lines.append(f"[server] warning: {plan['warning']}")
            cfg["gpu"] = plan["devices"]
            cfg["spec"] = plan.get("spec")
            cfg["kv"] = plan.get("kv")                          # the model's --kv formats, if it takes the flag
            if cfg.get("page_settings") is not None:   # (v0.13) the draft window the engine plans: > 0 = a drafter
                cfg["page_settings"]["drafts_window"] = plan.get("spec")
            cfg["gpu_smi"] = [c.get("smi", -1) for c in plan.get("cards") or []]
            # (Lapilli) the VRAM the adapters of the start take, read from their files: the engine keeps it
            # (--lora-vram-mib), the user's number when it holds them; every engine of a pool gets it with the args
            given = flag_value(list(file_engine) + list(cli_engine), "--lora-vram-mib")
            lp = (cfg.get("page_settings") or {}).get("lora")
            if lp is not None:                         # (v0.16) what the page's Apply sizes the room again with
                lp["room_given"], lp["room_flag"] = given, known is None or "--lora-vram-mib" in known
            try:
                placed = start_adapters(a, cfg.get("page_settings"))
                if placed is not None and placed.adapters() and always_adapted(list(file_engine) + list(cli_engine)):
                    raise LoraError(ALWAYS_ADAPTED)
                words, said = start_room(placed, given, known)
            except LoraError as e:
                if lp is None or lp.get("source") != "page":
                    raise ModelError(str(e)) from None
                # (v0.16) the page's adapters never keep the model from starting: left out, and the page says why
                lp["room_refused"] = True
                lp["left_out"] = [{"name": x["name"], "why": str(e).removeprefix("lora: ")}
                                  for x in (lp.get("kept") or {}).get("adapters") or []]
                words, said = [], []
            cfg["args"] += words
            lines.extend(tagged("lora", s) for s in said)
            for x in (lp or {}).get("left_out") or []:
                lines.append(f"[server] warning: lora: the page's {x['name']} is left out: {x['why']}")
            if "pool_plans" not in cfg:
                cfg["args"] += ["--gpu", ",".join(str(i) for i in range(len(plan.get("cards") or [])))]
                for flag, value in (("--gpu-mode", gpu_text(a.gpu_mode)), ("--gpu-share", gpu_text(a.gpu_share))):
                    if value:
                        cfg["args"] += [flag, value]
    for flag in a.skipped:
        lines.append(tagged("engine", f"{flag[2:]} from the top level: this model has no such flag, skipped"))
    cfg["items"] = start_items(file_engine, cli_engine,
                               grammar_entry(a.grammar, sys.argv[1:], used_argv), a.debug) if pack and not a.mock_engine else []
    cfg["items"] = with_spec(cfg["items"], cfg.get("spec"))
    # (Lapilli, v0.13, the configurator's list of what the engine runs with) the flags each source gave; the page's context
    # (added to the command line's words by page_settings_for) and image input are told apart by their page settings
    cfg["engine_from"] = {"config": [g[0] for g in engine_groups(file_engine) if g[0].startswith("--")],
                          "command line": [g[0] for g in engine_groups(cli_engine) if g[0].startswith("--")]}
    if a.alias and not pack:
        cfg["model_name"] = a.alias
    if not cfg.get("model_name") and a.model:
        cfg["model_name"] = Path(a.model).name
    return cfg


def check_alone(m, used_argv: list[str], file_engine: list[str], cli_engine: list[str], known) -> dict:
    """(Lapilli) The checks of a model outside the config, a pack of the models catalog (serve/models_install.py): what
    check_settings and check_model check, its page settings before the engine's plan as register() does. ModelError for
    what keeps it out, never fail(): the server goes on without it."""
    try:
        check_gpu(m.gpu, m.gpu_mode, m.gpu_share)
    except ValueError as e:
        raise ModelError(str(e)) from None
    page = page_settings_for(m, file_engine, cli_engine)
    return check_model(m, file_engine, cli_engine, used_argv, known, plan_of(m, file_engine, cli_engine), page)


TOKENIZER_NEEDED = ("vocab.json", "merges.txt", "token_type.json")


def merge_lines(raw: bytes) -> list[str]:
    """The merges of a model file's merges.txt, one per line; a file written with CRLF reads like one written with LF."""
    return raw.decode("utf-8").replace("\r\n", "\n").split("\n")


def tokenizer_of(files: dict):
    """The tokenizer the files describe: the byte one for none."""
    if "vocab.json" not in files:
        return ByteTokenizer()
    import tokenizer as ST
    vocab = json.loads(files["vocab.json"].decode("utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = merge_lines(files["merges.txt"])
    types = json.loads(files["token_type.json"])
    pre = json.loads(files["tokenizer.json"].decode("utf-8")).get("pre", "qwen35") if "tokenizer.json" in files else "qwen35"
    return ST.Tokenizer(tokens, merges, types, pre=pre)


def drop_sidecar_vision(cfg: dict) -> None:
    """Only a sidecar encoder holds VRAM before the first request; `dynamic` encodes inside the engine, which the
    request loads first anyway."""
    if not cfg.get("vision") or cfg["vision"].get("mode") == "dynamic":
        return
    print(tagged("warning", "lazy loading drops a sidecar image encoder, vision off; --vision dynamic stays on"), flush=True)
    del cfg["vision"]


def engine_echo(engine):
    """The tail callback that repeats the engine log's warnings and errors (and the indented lines of an error's
    report) in the server window once the engine is ready; what it wrote while loading is the load bars' business.
    `engine` may be a callable returning the engines that currently own the log: several model entries can share one
    log file while the one tail thread keeps following it."""
    level = LevelReader()
    in_err_block = False

    def echo_engine_line(text: str, end_pos: int) -> None:
        nonlocal in_err_block
        lvl = level.read(text)
        if lvl == ERR:
            in_err_block = True
            echo = True
        elif in_err_block and text.startswith(("  ", "\t")) and text.strip():
            echo = True
        else:
            in_err_block = False
            echo = lvl == WARN
        if not echo:
            return
        current = engine() if callable(engine) else engine
        engines = current if isinstance(current, tuple) else (current,)
        # known_ctx survives an unload, so an old writer can otherwise echo the next writer's startup lines.
        if any(getattr(e, "known_ctx", 0) > 0 and not getattr(e, "loading", False)
               and not getattr(e, "unloaded", False) and end_pos > getattr(e, "log_ready_pos", 0) for e in engines):
            out = getattr(sys.stdout, "_stream", sys.stdout)
            out.write(text.rstrip() + "\n")
            out.flush()

    return echo_engine_line


def debug_gap_words(debug: bool, known, margs: list[str]) -> list[str]:
    """The engine words --debug adds to turn the engine's decode-gap warnings on: none when the engine does not know
    the flag or the model's own args already carry one."""
    if not debug or known is None or "--gap-warnings" not in known:
        return []
    return [] if any(w == "--gap-warnings" or w.startswith("--gap-warnings=") for w in margs) else ["--gap-warnings"]


def debug_trace_words(debug: bool, known, margs: list[str]) -> list[str]:
    """The engine words --debug adds to turn the engine's flight recorder on: none when the engine does not know
    the flag or the model's own args already carry one."""
    if not debug or known is None or "--trace-ring" not in known:
        return []
    return [] if any(w == "--trace-ring" or w.startswith("--trace-ring=") for w in margs) else ["--trace-ring"]


# log files already followed by a tail thread, and the engines currently owning each; several model entries can
# share one model log file
_TAILED_LOGS: set = set()
_LOG_ENGINES: dict = {}
_LOG_LOCK = threading.Lock()


def _log_key(path: str) -> str:
    # log paths come from one cache_root per server process; stay lexical so a symlink retarget does not look like a
    # new log to the tail while it is already following the same path
    return os.path.normcase(os.path.abspath(path))


def _track_log_engine(key: str, engine) -> None:
    """Record `engine` as a writer of the log at `key`. The tuple is replaced whole under the lock, so the tail
    thread's snapshot never changes under it and concurrent builds cannot drop the other's engine."""
    with _LOG_LOCK:
        _LOG_ENGINES[key] = tuple(e for e in _LOG_ENGINES.get(key, ()) if e is not engine) + (engine,)


def build_model(a, cfg: dict, logs, multi: bool, known) -> Service:
    """The Service of one checked model, unloaded. With several models a numbered vision sidecar waits for its model's
    turn too."""
    from serve.engine import modelfile
    files = cfg.get("tokenizer")
    if files is None:                                   # the mock engine: a directory, or the byte tokenizer without one
        tdir = Path(a.tokenizer)
        files = {n: (tdir / n).read_bytes() for n in modelfile.TOKENIZER_SECTIONS if (tdir / n).exists()}
    if not a.mock_engine:
        missing = [n for n in TOKENIZER_NEEDED if n not in files]
        if missing:                                     # check the pack before deferring tokenizer construction
            raise ModelError(f"tokenizer missing: {', '.join(missing)}" if cfg.get("tokenizer") is not None
                             else f"tokenizer missing: {a.tokenizer}/vocab.json")
        try:
            import tokenizer  # noqa: F401  # the same goes for a package the tokenizer imports
        except ModuleNotFoundError as e:
            if e.name == "tokenizer":                   # Basalt's own file, not a package uv installs
                raise ModelError(f"{ROOT / 'tools' / 'tokenizer.py'} is missing: the Basalt tree is incomplete") from None
            raise ModelError(f"the tokenizer needs the Python package {e.name} "
                             f"(`uv sync` in {ROOT})") from None
        tok = Lazy(lambda: tokenizer_of(files))
    else:
        tok = tokenizer_of(files)
    has_grammar = False
    more_samplers, gbnf_grammar = a.more_samplers == "on", a.gbnf_grammar == "on"
    if not a.mock_engine:
        vision = None
        env = child_env(cfg)
        sampling_file = sampling_defaults_from_config(cfg)       # (v0.13) kept apart: the configurator's "model file"
        sampling_defaults = {**sampling_file, **a.sampling_launch}
        if a.lazy and not multi:
            drop_sidecar_vision(cfg)
        shown = [x for x in cfg["items"] if x not in cfg.get("shared_items", ())]
        shown += sampling_items(sampling_defaults) + [x for x in [vision_item(cfg.get("vision"), cfg)] if x]
        from serve.config import unfiltered_penalty
        if unfiltered_penalty(sampling_defaults):
            print(tagged("warning", f"{cfg['model_name']} repetition penalty without a tail filter can degrade "
                         "sampled text. Try --top-p 0.95 or --top-k 40."), flush=True)
        print(model_line(cfg["model_name"], cfg.get("name_width", 0), shown), flush=True)
        for line in cfg["start_lines"]:
            print(line, flush=True)
        if cfg.get("vision"):
            mode = cfg["vision"].get("mode")
            if mode == "dynamic":
                vision = EngineVision({**cfg["vision"], "media_cache": a.media_cache})
            else:
                vision = Vision(cfg["vision"], log=cfg.get("log"), env=vision_env(env, mode), start=not multi)
            vision.cache_limit = a.vision_cache_mib << 20
        if a.lazy and not multi:
            print(tagged("model", "unloaded, the first request loads it"), flush=True)
        has_grammar = known is not None and "--grammar" in known
        if a.grammar and not has_grammar:
            print(tagged("warning", "grammar is on but this engine has no --grammar; requests go without one"), flush=True)
        gwords = grammar_words(known)
        if not more_samplers and more_samplers_on(sampling_defaults):
            raise ModelError("--more-samplers is off: a default that sets " + ", ".join(more_samplers_on(sampling_defaults))
                             + " needs --more-samplers on")
        if more_samplers and (known is None or "--more-samplers" not in known):
            print(tagged("warning", "--more-samplers is on but this engine has no --more-samplers; a request that sets "
                         "one is refused"), flush=True)
            more_samplers = False
        if more_samplers:
            gwords += ["--more-samplers", "on"]
        if gbnf_grammar and not has_grammar:
            print(tagged("warning", "--gbnf-grammar is on but this engine has no --grammar; a grammar request gets a 400"),
                  flush=True)
        cdir = flag_value(engine_args(cfg), "--conversation-cache-dir")
        cmib = flag_value(engine_args(cfg), "--conversation-cache-disk-mib") or "0"
        if cdir and cmib != "0" and a.debug:
            print(tagged("disk", f"conversations={cdir} disk-mib={cmib}"), flush=True)
        # --debug turns the engine's decode-gap warnings and flight recorder on, unless the model's args carry one
        margs = engine_args(cfg)
        gwarn_words = debug_gap_words(a.debug, known, margs) + debug_trace_words(a.debug, known, margs)
        # always built unloaded: the load itself is the lazy path's, started by the caller instead of by a request
        engine = ProcessEngine(cfg["engine_bin"], margs + gwords + gwarn_words, log=cfg.get("log"), env=env, lazy=True)
        if cfg.get("log"):                              # follow the engine's log file
            log_key = _log_key(cfg["log"])
            with _LOG_LOCK:
                follow = log_key not in _TAILED_LOGS  # entries may share one model log: follow it once
                if follow:
                    _TAILED_LOGS.add(log_key)
            if follow:
                print(f"[server] engine log: {cfg['log']}", flush=True)
                echo_engine_line = engine_echo(lambda key=log_key: _LOG_ENGINES.get(key, ()))
                threading.Thread(target=tail_file, args=(logs, cfg["log"], "eng"),
                                 kwargs={"on_line": echo_engine_line,
                                         "skip": lambda line: load_progress(line) is not None}, daemon=True).start()
        else:
            ProcessEngine.stderr_sink = lambda line: logs.add("eng", line)
        if isinstance(vision, EngineVision):
            vision.attach(engine)
    else:
        engine, vision, sampling_defaults = MockEngine(tok, a.script or [
            "Thinking about it.</think>\n\nHello from the mock engine."], batch=a.max_running or 0), None, dict(a.sampling_launch)
        has_grammar = True
    # the model's exported template, else the bundled one
    template = files["chat_template.jinja"].decode("utf-8") if "chat_template.jinja" in files else \
        (ROOT / "serve/chat_template.jinja").read_text(encoding="utf-8")
    dialect = dialect_for(cfg.get("arch"), template, cfg.get("chat_protocol"))
    if cfg.get("tokenizer") is not None and "chat_template.jinja" not in files and dialect.uses_template_source:
        print(tagged("model", f"{cfg.get('model_name', 'basalt')}: no chat template in pack; using bundled template"), flush=True)
    svc = Service(engine, tok, Lazy(lambda: dialect.template(template)),
                  model_name=cfg.get("model_name", "basalt"), vision=vision,
                  sampling_defaults=sampling_defaults, fit_max_tokens=a.fit_max_tokens, grammar=a.grammar,
                  prefill_assistant=getattr(a, "prefill_assistant", True),
                  grammar_engine=bool(a.mock_engine or has_grammar), dialect=dialect,
                  video_max_tokens=a.video_max_tokens or dialect.video_max_tokens or VIDEO_MAX_TOKENS,
                  more_samplers=more_samplers, gbnf_grammar=gbnf_grammar)
    svc.logs = logs
    try:                                                # (Lapilli) its LoRA adapters, placed at each start (Service._lora_place)
        svc.lora = start_adapters(a, cfg.get("page_settings"))
    except LoraError as e:
        raise ModelError(str(e)) from None
    svc.page_settings = cfg.get("page_settings")      # (Lapilli) what the page's Engine settings show and change
    svc.engine_from = cfg.get("engine_from") or {}    # (v0.13) which source gave each engine flag (Service.engine_running)
    # (Lapilli, v0.13) the answers' defaults by origin (Service.apply_answer_defaults): the model file's, the launch's, the
    # page's kept ones
    svc.sampling_file = sampling_file if not a.mock_engine else {}
    svc.sampling_launch = dict(a.sampling_launch)
    svc.reasoning_launch = {"reasoning_effort": a.reasoning_effort, "reasoning_budget_tokens": a.reasoning_budget_tokens}
    svc.page_defaults = dict((svc.page_settings or {}).get("defaults") or {})
    svc.idle_unload_s = a.idle_unload or 0
    svc.idle_sleep_s = a.idle_sleep or 0
    svc.min_free_vram_mib = a.min_free_vram_mib or 0
    svc.reasoning_wrap_up_mode = a.reasoning_wrap_up
    svc.answer_room = a.answer_room
    svc.apply_answer_defaults()                       # sampling_defaults, reasoning_effort, reasoning_budget_tokens
    svc.terse = a.terse
    svc.thinking_loop_tokens = a.thinking_loop_tokens
    svc.thinking_max_codeblocks = a.thinking_max_codeblocks
    svc.force_call_on_reopen = a.force_call_on_reopen
    svc.gpu_indices = gpus_in_play(cfg, engine_args(cfg) if not a.mock_engine else [])   # the cards /metrics reads
    svc.gpu_index = svc.gpu_indices[0]
    svc.vision_card = vision_card(cfg["vision"].get("mode")) if cfg.get("vision") else None   # a numbered sidecar's card
    svc.kv_formats = cfg.get("kv")
    # what the console's model menu shows: the cards and whether it reads video, and in its tooltip the KV type and slots;
    # the cards' nvidia-smi numbers name them for the chat's Salty
    svc.card = {k: v for k, v in {"gpus": len(svc.gpu_indices), "gpu_ids": list(svc.gpu_indices),
                                  "kv": flag_value(engine_args(cfg), "--kv") if not a.mock_engine else None,
                                  # with per-card counts the pool's slots are their sum, not the largest
                                  "slots": sum(cfg["max_running_cards"]) if isinstance(cfg.get("max_running_cards"), list)
                                  else (a.max_running or None),
                                  "video": vision is not None and bool(dialect.video_pad)}.items() if v}   # reads video, known before a load
    if multi:
        svc.start_tries = SWAP_START_TRIES
    if not a.mock_engine and cfg.get("log"):
        _track_log_engine(_log_key(cfg["log"]), engine)
    return svc


def check_models(services: list[Service], pools: dict[Service, list[Service]] | None = None) -> None:
    """Refuse aliases that answer for two entries, and one conversation folder shared by two: each model's chats keep
    their own budget. The model file's name is a request route too (docs/configuration/models.md), not an identity:
    several profiles of one file each have their own alias, so only the alias is checked here. ModelError names the
    last of the models given, the one that clashes with those before it."""
    pools = pools or {}
    seen: dict[str, Service] = {}
    folders: dict[str, str] = {}
    for svc in services:
        if seen.setdefault(svc.model, svc) is not svc:
            raise ModelError(f"--config: {svc.model!r} names two models: give each its own alias")
        lora = getattr(svc, "lora", None)
        for alias in (lora.alias_names() if lora is not None else []):      # (Lapilli) and the names of its adapters
            if alias == svc.model or seen.setdefault(alias, svc) is not svc:
                raise ModelError(f"lora: --lora-alias {alias}: the name is taken by a model, its file or another alias")
        for replica in pools.get(svc, [svc]):
            args = getattr(replica.engine, "spawn", (None, []))[1]
            where = flag_value(args, "--conversation-cache-dir")
            if where and (flag_value(args, "--conversation-cache-disk-mib") or "0") != "0" and \
                    folders.setdefault(where, svc.model) != svc.model:
                raise ModelError(f"--config: {svc.model} and {folders[where]} share the conversation folder {where}: give each its own")


def catalog_models(ap, folder, settings, cfgs, known, refused, config) -> list[tuple]:
    """(Lapilli) The packs of the models catalog that the model folder holds, as (catalog key, settings, cfg) to serve after
    the models the user lists (serve/models_install.py): `settings` is catalog_settings' tuple, the model's arguments first
    (settings[0], what built() takes); `cfgs` holds None for a listed model its checks refused. A pack the
    user's config or command line already serves (the same file name and size) is not doubled; one whose names a listed
    model takes, or that cannot run here, is left out with its reason (folder.unavailable): it never stops the start."""
    taken: set[str] = set()
    for (m, *_), cfg in zip(settings, cfgs):
        if not m.model:
            continue
        name, file = (cfg or {}).get("model_name") or m.alias or Path(m.model).name, Path(m.model).name
        k = folder.match(m.model)
        if k:
            folder.configure(k, name, m.model)
        taken |= {name, file}
    out = []
    for k in folder.present():
        if k in folder.configured:
            continue
        entry = folder.entry(k)
        clash = {k, Path(entry["model"]).name} & taken
        if clash:
            folder.unavailable[k] = f"a model of this server is already named {sorted(clash)[0]}"
            continue
        short = folder.short_of_cards(k)                # its settings name more cards than this server sees
        if short:
            folder.unavailable[k] = short
            continue
        try:
            st = catalog_settings(ap, sys.argv[1:], entry, config, refused)
            cfg = check_alone(st[0], st[1], st[2], st[3], known)
        except (ModelError, ValueError) as e:
            folder.unavailable[k] = str(e)
            continue
        except SystemExit:                              # argparse refused a value (its message went to stderr)
            folder.unavailable[k] = "its settings were refused"
            continue
        out.append((k, st, cfg))
    return out


RAM_FLOOR_BEAT_MIB = 1024    # kept free above the engines' own RAM reserve while models are parked
RAM_RESERVE_DEFAULT_MIB = 2048


def remove_from_router(router: Router, folder, model: str, totals_owner: dict) -> None:
    """(Lapilli) About > Models' "Remove": the router lets go of a pack of the model folder before its file is deleted
    (ModelsFolder.remove, whose on_removed this is); InstallError says why not, and then the file stays. What add_model gave the
    model goes with it: its totals file is free again for a later download (it stays on the disk and is read back then), and its
    engine's handles close as at shutdown (no engine runs: the router refuses a loaded model)."""
    from serve.models_install import InstallError
    name = folder.served.get(model)
    s = router.service_for(name) if name else None
    if s is None:
        return                                       # not in the list (any more): only the file goes
    why = router.remove(s)
    if why != "removed":
        raise InstallError({
            "loaded": f"{s.model} is the model in service: switch to another model, or unload it, first",
            "busy": f"{s.model} is loading or a request waits for it: try again when it is idle",
            "front": f"{s.model} is the server's first model, which holds the settings the models share",
            "last": f"{s.model} is the server's only model",
        }.get(why, why) + ".")
    if s.totals_path and totals_owner.get(s.totals_path) == s.model:
        del totals_owner[s.totals_path]
    for close in filter(None, [getattr(s.engine, "close", None), s.vision.close if s.vision else None]):
        close()
    print(tagged("models", f"{s.model} removed from the list"), flush=True)


def co_resident_refusal(max_loaded: int, cards: dict[str, frozenset]) -> str | None:
    """Why `max-loaded-models` above 1 cannot work with these models (name -> the cards it uses), or None. Two loaded
    models never share a card: no engine setting caps what an engine takes of a card's VRAM, so a second engine on it
    would take what the first needs. With no two models on separate cards, a second one could never load beside the first."""
    if max_loaded < 2:
        return None
    names = list(cards)
    if any(not cards[x] & cards[y] for i, x in enumerate(names) for y in names[i + 1:]):
        return None
    used = ",".join(str(c) for c in sorted(set().union(*cards.values())))
    return (f"--max-loaded-models {max_loaded}: no two models run on separate cards (GPU {used}), and two loaded models "
            f"never share a card, as no engine setting caps a model's VRAM; give the models separate cards (\"gpu\") "
            f"or leave the setting at 1")


def model_cache_plan(a, services: list[Service]) -> tuple[int, int]:
    """The model cache's budget and RAM floor in MiB, from the options and the models' own `ram-reserve-mib`; (0, 0) when
    off. The floor is the highest reserve of any model and a margin, so the cache ends a parked model before the
    engines' own RAM guard acts. A setting that cannot work stops the start."""
    try:
        check_model_cache(a, len(services))
    except ValueError as e:
        fail(str(e))
    if not a.model_cache_mib:
        return 0, 0
    reserves = [flag_int(getattr(s.engine, "spawn", (None, []))[1], "--ram-reserve-mib") for s in services]
    reserve = max(RAM_RESERVE_DEFAULT_MIB if r is None else r for r in reserves)
    floor, total = reserve + RAM_FLOOR_BEAT_MIB, meminfo_mib("MemTotal")
    if total is not None and a.model_cache_mib > total - floor:
        fail(f"--model-cache-mib {a.model_cache_mib} is more than this machine can park: {total} MiB of RAM, "
             f"{floor} MiB of it kept free (ram-reserve-mib {reserve})")
    print(tagged("parking", f"up to {a.model_cache_mib} MiB of switched-away models, least recently used out first; "
                            f"ends one when RAM available drops under {floor} MiB"), flush=True)
    return a.model_cache_mib, floor


def voice_of(a, router):
    """(Lapilli, v0.14) The voice beside the chat (serve/voice.py), with the settings the command line or --config gives; None
    without one (--voice-dir none). A setting it cannot take stops the start, as any other option's."""
    if a.voice_dir == "none":
        return None
    from serve.engine.modelfile import cache_root
    from serve.voice import Voice, VoiceConfig, VoiceError, check
    from serve.voice_catalog import LANGUAGES, full_name, voice_item
    fixed = {}
    try:
        for key, value in (("on", None if a.voice is None else a.voice == "on"), ("language", a.voice_language),
                           ("ear", a.voice_ear), ("who", a.voice_who), ("hands_free", a.voice_hands_free), ("patience", a.voice_patience),
                           ("thinking", a.voice_thinking), ("style", a.voice_style), ("voice_style", a.voice_tone), ("https", https_asked(a))):
            if value is not None:
                fixed[key] = check(key, value)
        for key, where in (("ear_place", a.voice_ear_place), ("voice_place", a.voice_place)):
            if where is not None:
                fixed[key] = check(key, f"card:{where}" if where.isdecimal() else where)
        if a.voice_name is not None:
            name, speaks = full_name(a.voice_name), []
            for lang in [a.voice_language] if a.voice_language in LANGUAGES else LANGUAGES:
                try:
                    voice_item(name, lang)
                    speaks.append(lang)
                except ValueError as e:
                    why = e
            if not speaks:
                raise VoiceError(str(why))
            fixed["voice"] = check("voice", {lang: name for lang in speaks})
    except VoiceError as e:
        key, _, why = str(e).partition(":")
        flag = {"voice": "name", "voice_place": "place", "voice_style": "tone"}.get(key, key.replace("_", "-"))
        raise SystemExit(f"[server] error: --voice-{flag}:{why}") from None
    speech = a.voice_speech
    if speech == "off":
        speech = ""
    elif not speech:                                 # the speech.cpp shipped next to basalt, as sd-server
        speech = next((str(c) for c in (ROOT / "bin" / "speech.exe", ROOT / "bin" / "speech") if c.is_file()), "")
    return Voice(VoiceConfig(folder=a.voice_dir or str(ROOT / "models" / "voice"), speech=speech, fixed=fixed), router,
                 cache_root() / "lapilli-page" / "voice.json")


def https_asked(a) -> bool | None:
    """What the command line or --config says of https; None: nothing, the page's switch decides."""
    return a.https if a.https is not None else True if a.https_cert else None


def door_of(a, router, host: str, port: int):
    """(Lapilli, v0.14) https on the same address (serve/tls.py), closed until the Voice card, --https or --https-cert opens it.
    `host` and `port` are where the page is opened, which the Voice card says."""
    from serve.engine.modelfile import cache_root
    from serve.tls import Door
    hosts = [] if host in LOOPBACK_NAMES else [host] if host not in ("0.0.0.0", "::") else lan_addresses()
    door = Door(cache_root() / "lapilli-page" / "https", lambda: router.shared.host_names, a.https_cert, a.https_key, hosts, port)
    asked = https_asked(a)
    if asked or (asked is None and router.voice is not None and router.voice.settings["https"]):
        try:
            door.open()
        except (OSError, ValueError) as e:
            if asked:
                raise SystemExit(f"[server] error: --https: {e}") from None
            print(tagged("warning", f"https could not be turned on: {e}"), flush=True)
    return door


def _use_utf8_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def configured_max_context(cli: list[str], file: list[str]) -> int:
    """The configured --max-context: the command line wins, including an explicit 0; 0 when none is given."""
    value = flag_int(cli, "--max-context")
    if value is None:
        value = flag_int(file, "--max-context")
    return 0 if value is None else value


def main() -> int:
    _use_utf8_streams()
    ap = build_parser()
    engine_bin = ap.parse_known_args(sys.argv[1:])[0].engine_bin
    try:                                                # the engine's say on each flag comes with the registration below
        settings = model_settings(ap, sys.argv[1:])
    except ValueError as e:
        fail(f"--config: {e}")
    if "--gpu-plan" in settings[0][3]:
        return print_gpu_plan(settings)
    a = settings[0][0]                                  # the options every model shares read the same in each
    multi = len(settings) > 1
    service.DEBUG, engine_process.REQUEST_LINES = a.debug, a.request_lines
    color_mode = a.log_colors or os.environ.get("BASALT_LOG_COLORS") or "auto"
    if color_mode not in ("auto", "on", "off"):
        fail(f"BASALT_LOG_COLORS: expected auto, on, or off, got {color_mode!r}")
    logs = LogBuffer()                                  # this process's and the engine's output
    sys.stdout, sys.stderr = (TeeStream(ColorStream.wrap(sys.stdout, mode=color_mode), logs, "srv"),
                              TeeStream(ColorStream.wrap(sys.stderr, mode=color_mode), logs, "srv"))
    print(tagged("legend", LEGEND), flush=True)          # first line, so the key precedes every value
    problems = model_file_problems(settings)
    for line in problems:
        print(f"[server] error: {line}", file=sys.stderr)
    if problems:
        return 2
    # everything the settings alone can say is checked before the server listens, so a bad start exits at once; what
    # needs the engine is checked after, while the page is already up
    try:
        check_start(settings)
    except ValueError as e:
        fail(str(e))
    aliases = [m[0].alias for m in settings if m[0].alias]
    # (Lapilli) the names the adapters give each model (--lora-alias): checked now, each a name of one model only
    lora_names: list[list[tuple[str, list[str]]]] = []
    for m, *_ in settings:
        try:
            Adapters.from_options(m, None)
            lora_names.append([(alias, [n for n, s in mix.items() if s != 0.0])
                               for alias, mix in (parse_alias(x) for x in (m.lora_alias or []))])
        except LoraError as e:
            fail(str(e))
    taken = aliases + [Path(m[0].model).name for m in settings if m[0].model] + [e.alias for m in settings for e, _ in m[0].adapters]
    for names in lora_names:
        for alias, _ in names:
            if alias in taken:
                fail(f"lora: --lora-alias {alias}: the name is taken by a model, its file, an adapter entry or another alias")
            taken.append(alias)
    if (a.image_url_host or a.image_dir) and not a.mock_engine and all(m[0].vision == "off" for m in settings):
        fail("--image-url-host and --image-dir need --vision (image input is off)")
    try:
        image_sources = image_sources_of(a.image_url_host, a.image_dir, a.image_remote_only)
    except ValueError as e:
        fail(str(e))
    shared = Shared(logs)
    shared.image_sources = image_sources
    shared.settings_view = settings_view(a.config, sys.argv[1:])
    shared.build = engine_build_of(engine_bin) if engine_bin else None   # the console shows it before any model loads
    used_argv = settings[0][1]
    if any(x == "--api-key" and i + 1 < len(used_argv) and not used_argv[i + 1].strip() or x.strip() == "--api-key="
           for i, x in enumerate(used_argv)):
        # an empty key would silently disable authentication
        print("[server] error: --api-key is empty (give a key, or leave it out)", file=sys.stderr)
        return 2
    if a.max_payload_mib < 1:
        fail(f"--max-payload-mib {a.max_payload_mib} must be at least 1")
    shared.max_payload = a.max_payload_mib << 20
    shared.health_loading_503 = a.health_loading == "503"
    if a.api_key_file:
        if a.api_key:
            print("[server] error: give --api-key or --api-key-file, not both", file=sys.stderr)
            return 2
        try:
            a.api_key = api_key_from_file(a.api_key_file)
        except ValueError as e:
            print(f"[server] error: {e}", file=sys.stderr)
            return 2
    try:
        shared.api_key = api_key_of(a.api_key)
    except ValueError as e:
        print(f"[server] error: {e}: give a key, or leave --api-key out", file=sys.stderr)
        return 2
    try:
        shared.cors_origins = origins_of(a.cors_origin, "--cors-origin", wildcard=True)
        shared.session_headers = tuple(h.strip().lower() for h in (a.session_headers or "").split(",") if h.strip())
        shared.allowed_hosts = allowed_hosts_of(a.allowed_host)
    except (ValueError, SystemExit) as e:
        fail(str(e).removeprefix("[server] error: "))
    listen = None
    try:
        if a.listen_fd is not None:                     # a socket passed in: its address replaces --host and --port
            listen = listen_socket(a.listen_fd)
            host, port = listen.getsockname()[:2]
            ignored = [f"--{k} {v}" for k, v, got in (("host", a.host, host), ("port", a.port, port))
                       if v != ap.get_default(k) and v != got]
            if ignored:
                print(tagged("warning", f"{' and '.join(ignored)} not used: --listen-fd {a.listen_fd} is on "
                                        f"{url_host(host)}:{port}"), flush=True)
            a.host, a.port = host, port
        else:                                           # fail fast if the port is taken
            check_listener(a.host, a.port, "--port")
        web_host = check_web_listener(a)
    except OSError:
        fail(f"port {a.port} is in use (--port N)")
    except ValueError as e:
        fail(str(e))
    split = a.web_port is not None
    if shared.allowed_hosts:
        print(tagged("warning", "Host check off, any name is accepted (--allowed-host *)") if "*" in shared.allowed_hosts
              else tagged("hosts", ",".join(shared.allowed_hosts)), flush=True)
    if shared.cors_origins:
        print(tagged("cors", ",".join(shared.cors_origins)), flush=True)
        if "*" in shared.cors_origins and not shared.api_key:
            print(tagged("warning", "any web page can use the model (--api-key KEY)"), flush=True)
    if image_sources.url_hosts or image_sources.dirs or image_sources.remote_only:
        print(tagged("images", f"from other machines{' and this one' if image_sources.remote_only else ''}: "
                               f"url-hosts={','.join(a.image_url_host) or '-'} "
                               f"dirs={','.join(image_sources.dirs) or '-'}"), flush=True)
    registry = Registry([(m.alias, Path(m.model).name if m.model else "basalt",
                          configured_max_context(cli_engine, file_engine), [e.alias for e, _ in m.adapters], names)
                         for (m, _, file_engine, cli_engine), names in zip(settings, lora_names)])
    shared.config_editor = ConfigEditor(a.config, sys.argv[1:], engine_bin, lambda: [(s.name, s.file) for s in registry.slots],
                                        cards=list if a.mock_engine else machine_cards)
    shared.config_text = ConfigText(shared.config_editor)
    from serve.engine import modelfile
    router = Router([], shared=shared, registry=registry, max_loaded=a.max_loaded_models, max_queue=a.max_queue,
                    queue_timeout=a.queue_timeout, pool_spread=a.pool_spread,
                    session_dates_path=modelfile.cache_root() / "session-dates.json")
    router.lenient = not a.config                    # (Lapilli) one model named on the command line: see Router.lenient
    # (Lapilli) a newer Lapilli published? Asked once a day (serve/update_check.py); never with the scripted engine (tests)
    from serve import LAPILLI_VERSION
    from serve.update_check import UpdateCheck
    cache_root = modelfile.cache_root
    router.update_check = UpdateCheck(bool(getattr(a, "update_check", True)) and not getattr(a, "mock_engine", False),
                                      LAPILLI_VERSION, kept=cache_root() / "lapilli-page" / "updates.json")
    # (Lapilli) the packs of the models catalog the model folder holds (serve/models_install.py), served after the models the
    # user lists, with their measured settings, once those are registered (register()); About > Models downloads the others.
    # Neither an install nor a Remove until then (ModelsFolder.starting): the registration reads the folder.
    from serve.models_install import ModelsFolder
    folder = ModelsFolder(a.models_dir or str(ROOT / "models"), ROOT)
    folder.starting = True
    router.models_folder = folder
    router.images = None
    images_server = getattr(a, "images_server", "") or ""
    if images_server == "off":
        images_server = ""
    elif not images_server:                          # (Lapilli) the sd-server shipped next to basalt: the tab by itself
        images_server = next((str(c) for c in (ROOT / "bin" / "sd-server.exe", ROOT / "bin" / "sd-server") if c.is_file()), "")
    if images_server:                                # (Lapilli, V100) images beside the chat (serve/images.py)
        from serve.images import Images, ImagesConfig
        a.images_server = images_server
        a.images_models = a.images_models or str(ROOT / "models" / "images")   # where the tab's Install puts the models
        router.images = Images(ImagesConfig(server=a.images_server, models=a.images_models, card=a.images_card,
                                            port=a.images_port, cap_gib=a.images_cap_gib,
                                            ffmpeg=getattr(a, "images_ffmpeg", "") or None), router)
        print(tagged("images", f"{a.images_server} on card {a.images_card}, models {a.images_models}"), flush=True)

    router.voice = voice_of(a, router)               # (Lapilli, v0.14) the voice beside the chat (serve/voice.py)

    # (Lapilli) About > Page settings, "Keep conversations and images on the server": off until a page turns it on, for every
    # page of this server (serve/page_conversations.py, serve/page_gallery.py); kept in the server's folder, beside the page's
    # engine settings; the images the page makes go into the gallery as their jobs finish
    from serve.page_conversations import PageConversations
    from serve.page_gallery import PageGallery
    router.page_conversations = PageConversations(cache_root() / "lapilli-page")
    router.page_gallery = PageGallery(cache_root() / "lapilli-page", router.page_conversations)
    if router.images is not None:
        router.images.on_completed = router.page_gallery.add_job
    httpd = serve(router, host=a.host, port=a.port, web_host=web_host, web_port=a.web_port, sock=listen)
    page_host, page_port = (web_host, a.web_port) if split else (a.host, a.port)
    router.door = httpd.door = door_of(a, router, page_host, page_port)
    (httpd.web or httpd).door = router.door          # (Lapilli) the page's port too: opened by https, it calls the API by https
    here, page = url_host(a.host), f"http://{url_host(page_host)}:{page_port}/"
    # the one place the addresses and the APIs are printed: the server listens before the models are checked
    print(tagged("ready", f"http://{here}:{a.port}/v1  openai+anthropic  stats {page}"
                 + (" api-key=on" if shared.api_key else "") + (f" listen-fd={a.listen_fd}" if listen else "")), flush=True)
    router.update_check.start()                      # (Lapilli) its first question a minute from now, then once a day
    # reachable from other devices: print the addresses
    listeners = [(a.host, a.port, "/v1")] + ([(web_host, a.web_port, "/")] if split else [])
    for host, port, path in [x for x in listeners if x[0] not in LOOPBACK_NAMES]:
        ips = lan_addresses()
        for ip in ips:
            print(tagged("network", f"http{'(s)' if router.door.context else ''}://{url_host(ip)}:{port}{path}"), flush=True)
        if not ips:
            print(tagged("network", f"port={port}"), flush=True)
    if any(exposed_without_key(host, shared.api_key) for host, _, _ in listeners):
        print(tagged("warning", "no api key, open to the network (--api-key KEY)"), flush=True)

    def announcer(s: Service, m):
        first_load, said_video = [True], [False]

        def announce():
            """After every weights load: the slot table once, then the weights line (no URL)."""
            engine = s.engine
            if first_load[0]:
                first_load[0] = False
                if not a.mock_engine:
                    warn_tight_ram(engine.info.get("arena_mib"))
                if getattr(engine, "batch", 0):
                    requested = None if m.max_running_cards else m.max_running
                    print(tagged("slots", slots_text(engine.batch, engine.max_context, m.kv_pool, requested) + ", others queue"),
                          flush=True)
            print(tagged("weights", f"loaded{f' {s.model}' if multi else ''}, ctx={engine.max_context} "
                                    f"images={'on' if s.vision else 'off'}"), flush=True)
            # with image input on, whether video works too: the encoder's own word (FFmpeg found or not), once
            video = s.vision.video_state() if s.vision is not None and hasattr(s.vision, "video_state") else None
            if video and not said_video[0]:
                said_video[0] = True
                state, _, why = video.partition(" ")
                print(tagged("video", f"{state}, {why}" if s.dialect.video_pad else "off, this model reads no video"),
                      flush=True)
        return announce

    stopped = threading.Event()
    from serve.totals import totals_path_of, totals_path_for_model, totals_reset_file
    pricing_cli = getattr(a, "pricing_cli", set())
    totals_owner: dict[str, str] = {}               # (Lapilli) here: About > Models adds and removes packs after the start

    def register() -> None:
        """Check each model with the engine and put its Service on the router, in the config's order. A model that fails
        is named and left out; the others serve. (Lapilli) Then the packs of the models catalog the model folder holds."""
        nonlocal multi
        refused = (lambda path, group: flag_refused(engine_bin, path, group)) if engine_bin else None
        try:
            checked = model_settings(ap, sys.argv[1:], refused)
        except ValueError as e:
            return give_up(f"--config: {e}")
        try:
            known = engine_flags_of(engine_bin) if engine_bin else None
        except ValueError as e:
            return give_up(str(e))
        # (Lapilli) the context and image input each model starts with, from the server's page (page_settings_for): before
        # the plans, which see the context it picks
        pages = [page_settings_for(m, file_engine, cli_engine) if pack_model(m) and not m.mock_engine else None
                 for m, _, file_engine, cli_engine in checked]
        plans = parallel_map(lambda m: plan_of(m[0], m[2], m[3]), checked)
        cfgs: list[dict | None] = []
        for i, ((m, used, file_engine, cli_engine), plan) in enumerate(zip(checked, plans)):
            try:
                cfgs.append(check_model(m, file_engine, cli_engine, used, known, plan, pages[i]))
            except ModelError as e:
                cfgs.append(None)
                refuse(i, str(e))
        ok = [i for i, c in enumerate(cfgs) if c is not None]
        if not ok:
            return no_models()
        # (Lapilli) the packs of the models catalog the model folder holds, checked once the listed models are and served
        # after them; counted with them, as before the server listened first: several models (their totals files, their
        # names in the lines) and the engine line of what they share
        offered = [] if a.mock_engine else catalog_models(ap, folder, checked, cfgs, known, refused, a.config)
        multi = multi or bool(offered)
        every = [cfgs[i] for i in ok] + [cfg for _, _, cfg in offered]
        width = max(len(c.get("model_name") or "") for c in every) + 1
        shared_items = [x for x in every[0].get("items", []) if all(x in c.get("items", []) for c in every[1:])] \
            if len(every) > 1 else []
        line, shared_sleep = shared_line(shared_items, [checked[i][0].idle_sleep for i in ok]
                                         + [st[0].idle_sleep for _, st, _ in offered])
        if line:
            print(tagged("engine", line), flush=True)

        def built(m, cfg: dict, several: bool, index: int | None = None) -> tuple:
            """A checked model's Service, its replicas (with --gpu-mode pool the Service then one per other card; else the
            Service alone), its totals file (None: none kept) and the services of its adapter entries; ModelError for what
            keeps it out. `index`: its place among the configured models."""
            configs = replica_configs(cfg)
            replicas = [build_model(m, c, logs, several or len(configs) > 1, known) for c in configs]
            s = replicas[0]
            # (Lapilli, v0.16) a model name the page's adapters give it that another model has: left out, not the model
            drop_taken_page_names(s, [*router.services, *router.adapted],
                                  names_of_others(m, [(checked[j][0], cfgs[j]) for j in ok] + [(st[0], c) for _, st, c in offered]))
            check_models([*router.services, s], {**router.pools, s: replicas})
            try:
                if index is not None:
                    registry.check_name(index, s.model)
                adapted = adapted_services(s, m, cfg)
            except ValueError as e:
                raise ModelError(str(e)) from None
            for replica in replicas[1:]:
                replica.share_model_state(s)
            tp = totals_path_of(a.totals_file, a.config)
            if tp and several:
                try:
                    tp = totals_path_for_model(tp, s.model)
                except ValueError as e:
                    raise ModelError(str(e)) from None
                if tp in totals_owner:
                    raise ModelError(f"models {totals_owner[tp]!r} and {s.model!r} would share the totals file {tp}; rename one of them")
                totals_owner[tp] = s.model
            return s, replicas, tp, adapted

        def started(s: Service, replicas: list, m, tp, several: bool) -> None:
            """What a model that passed gets before it serves: its prices and totals, each replica's idle timers and load lines."""
            s.cost_input_per_million = a.cost_in
            s.cost_output_per_million = a.cost_out
            s.cost_cache_write_per_million = a.cost_cache_write
            s.cost_cache_hit_per_million = a.cost_cache_hit
            if tp:
                if a.totals_reset:
                    prev = totals_reset_file(tp)
                    if prev:
                        print(tagged("totals", f"reset {s.model}, previous saved to {prev}"), flush=True)
                s.totals_path = tp
                s.load_totals(pricing_cli)
            for replica in replicas:
                replica.start_idle_unload(unloader=lambda idle_for=None, r=replica: router.unload(r, idle_for=idle_for))
                replica.start_idle_sleep(announce=not shared_sleep, name=s.model if several else None)
                replica.on_loaded = announcer(replica, m)
                give_cards(router, replica)             # (Lapilli) the Images tab borrows the cards from it

        for i in ok:
            if stopped.is_set():
                return
            m = checked[i][0]
            cfgs[i]["shared_items"], cfgs[i]["name_width"] = shared_items, width
            try:
                s, replicas, tp, adapted = built(m, cfgs[i], multi, i)
            except ModelError as e:
                refuse(i, str(e))
                continue
            started(s, replicas, m, tp, multi)
            router.add_service(s, i, replicas if len(replicas) > 1 else [], adapted)
        for k, st, cfg in offered:                      # (Lapilli) the catalog's packs, after the models the user lists
            if stopped.is_set():
                return
            cfg["shared_items"], cfg["name_width"] = shared_items, width
            try:
                s, replicas, tp, _ = built(st[0], cfg, multi)
            except ModelError as e:
                folder.unavailable[k] = str(e)
                continue
            started(s, replicas, st[0], tp, multi)
            router.add(s, replicas if len(replicas) > 1 else ())
            folder.served[k] = s.model

        def add_model(model: str) -> None:
            """(Lapilli) A pack About > Models downloaded joins the router without a restart, checked and built as at
            start; ModelError (its row shows it) when it cannot run here."""
            entry = folder.entry(model)
            try:
                st = catalog_settings(ap, sys.argv[1:], entry, a.config, refused)
            except (ValueError, SystemExit) as e:
                raise ModelError(f"its settings were refused: {e}") from None
            cfg = check_alone(st[0], st[1], st[2], st[3], known)
            names = {n for x in [*router.services, *router.adapted] for n in x.served_names()}
            clash = {model, Path(entry["model"]).name} & names
            if clash:
                raise ModelError(f"a model of this server is already named {sorted(clash)[0]}")
            cfg["shared_items"], cfg["name_width"] = [], 0
            s, replicas, tp, _ = built(st[0], cfg, True)
            router.front.start_tries = SWAP_START_TRIES     # a router of one model no longer is
            started(s, replicas, st[0], tp, True)
            router.add(s, replicas if len(replicas) > 1 else ())
            folder.served[model] = s.model
            folder.unavailable.pop(model, None)
            print(tagged("models", f"{s.model} added: {entry['model']}"), flush=True)
        folder.on_installed = add_model
        folder.on_removed = lambda model: remove_from_router(router, folder, model, totals_owner)
        folder.starting = False
        services = list(router.services)
        if not services:
            return no_models()
        refusal = co_resident_refusal(a.max_loaded_models, {s.model: router.cards(s) for s in services})
        if refusal:
            return give_up(refusal)
        if a.max_loaded_models > 1:
            print(tagged("models", f"up to {a.max_loaded_models} loaded at once, one per card; the least recently used "
                                   f"idle one makes room"), flush=True)
        try:
            if a.model_cache_mib and len(services) > 1:
                router.set_cache(*model_cache_plan(a, services))
        except SystemExit:                              # fail() printed why
            return give_up(None)
        router.start_telemetry()
        if router.cache is not None:
            router.start_guard()
        registry.finish()
        first = registry.slots[0].svc
        if a.mock_engine:
            for s in services:
                s.on_loaded()
        # A fast engine can finish while the registration thread prepares the tokenizer.
        if a.open:
            open_when_ready(router.front, page, now=bool(a.mock_engine or a.lazy))
        if not a.mock_engine and not a.lazy and first is not None and not router.paused:   # paused meanwhile: a request loads it
            if multi or first in router.pools:
                router.preload(first)                   # the first entry; a failed load leaves the others servable
            else:
                first.start_load()                      # the page and the API are up; requests wait for the load

    def refuse(index: int, why: str) -> None:
        name = registry.slots[index].name
        print(f"[server] error: model '{name}': {why}", file=sys.stderr, flush=True)
        registry.failed(index, why)

    def no_models() -> None:
        reasons = " | ".join(slot.error for slot in registry.slots if slot.error)
        give_up(f"no model passed its checks: {reasons}")

    def give_up(why) -> None:
        if why:
            print(f"[server] error: {why}", file=sys.stderr, flush=True)
        registry.abort(why or "start failed")

    def register_guarded() -> None:
        try:
            register()
        except Exception:
            import traceback
            traceback.print_exc()
            give_up("the model checks crashed")

    threading.Thread(target=register_guarded, daemon=True, name="register").start()
    # SIGTERM takes Ctrl+C's path (QUIT to the engine) so a container stop does not orphan it
    def on_sigterm(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)   # one stop: a later TERM must not cut the engine's QUIT short
        raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGTERM, on_sigterm)
        # a shell that starts the server in the background leaves SIGINT ignored, and Python then raises no
        # KeyboardInterrupt for it: Ctrl+C's path is installed whatever the server inherited
        signal.signal(signal.SIGINT, signal.default_int_handler)
    except (ValueError, OSError, AttributeError):         # not the main thread
        pass
    rc = 0
    try:
        while True:
            time.sleep(1)                               # a timed wait keeps Ctrl+C deliverable
            first = registry.slots[0].svc
            if registry.fatal is not None:              # the checks of the whole start failed
                rc = 2
                raise KeyboardInterrupt
            if first is not None and first.boot_error is not None:   # the start-up load failed: requests waiting on it get the error
                time.sleep(2)
                rc = 1
                raise KeyboardInterrupt
    except KeyboardInterrupt:
        stopped.set()
        if not rc:
            print("[server] stopping (Ctrl+C again to force)", flush=True)
        services = list(router.services)
        closers = [router.stop, httpd.shutdown, router.images.close if router.images else None,
                   router.voice.close if router.voice else None, folder.installer.cancel]
        for s in router.engines:
            closers += [getattr(s.engine, "close", None), s.vision.close if s.vision else None]
        for close in filter(None, closers):
            try:
                close()
            except KeyboardInterrupt:                   # second Ctrl+C: do not wait for the engine
                for s in router.engines:
                    if getattr(s.engine, "proc", None):
                        s.engine.proc.kill()
            except Exception as exc:                    # an engine that would not end (EngineStuck): the rest still close
                print(f"[server] warning: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        # no engine outlives a server that says it stopped: whatever one an engine object no longer holds ends here
        if lifeline.reap():
            print("[server] an engine was still running and was ended", file=sys.stderr, flush=True)
        print("[server] stopped", flush=True)
    return rc


if __name__ == "__main__":
    code = main()
    # a thread still busy with a late request must not keep a server that has stopped alive
    exiter = threading.Timer(10.0, os._exit, [code if isinstance(code, int) else 1])
    exiter.daemon = True
    exiter.start()
    sys.exit(code)
