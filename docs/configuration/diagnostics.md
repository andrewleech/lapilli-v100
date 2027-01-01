# Diagnostics and measurement flags

Flags for measuring, debugging and testing the engine. All are off by default and are not settings.
Binary: **CLI** = `bin/basalt` one-shot (`--tokens IDS`), **serve** = `--serve` engine, **bench** = `basalt-bench`.

## A native crash in the Python server

Check which process exited. If stderr shows `Fatal Python error` and frames from
`serve.server`, save the traceback from the server. The server enables Python's
`faulthandler` at import. A failing allocation in the tokenizer may be where the
allocator detected damage from an earlier write. An instrumented engine binary
cannot check the separate Python process's heap.

For a short reproduction from a Linux checkout, use the same Python environment,
engine and configuration as the failing run. Start the server with CPython's
debug allocator and allocation traces enabled.

```sh
PYTHONMALLOC=debug PYTHONTRACEMALLOC=5 python -m serve.server --engine-bin bin/basalt --config basalt_config.json
```

Replay a synthetic request with the same image count, approximate token count and
concurrency. Compare it with a text-only request and a single client. Save the first
allocator diagnostic, Python version, package versions and server revision. Tracing adds
memory and CPU overhead. The checks only cover Python-managed allocations and cannot
rule out errors in native libraries. Keep core dumps private because they can contain
credentials and prompt data. Review any backtraces for sensitive values before sharing.

## One-shot generation

<!-- flag rows: engine -->
| Flag | Binary | Default | What it does |
|---|---|---|---|
| `--tokens`, `--tokens-file` | CLI | required | The prompt as token ids. |
| `--max-new` | CLI | 16 | Tokens to generate. |
| `--greedy` | CLI | on | Argmax decoding. |
| `--seed` | CLI | | Sample with this seed under `--top-k` 20, `--top-p` 0.95, `--temperature` 1.0; the same seed gives the same text on every model, and `--temperature 0` stays greedy. |
| `--stop-eos` | CLI | off | Stop at an end-of-turn token. |
| `--eos-ids` | engine | the pack's | The end-of-turn tokens. |
| `--image FILE`, `--image-at N`, `--image-pad-id ID` | CLI, serve | | A picture for the one-shot prompt: its embedding block goes before the prompt token at index N (every `--image` needs an `--image-at`; they rise and stay inside the prompt). `--image-pad-id` is the prompt token that stands for a picture's rows (`--serve`; default the pack's). |
| `--vision-external` | serve | off | The server takes images whose embeddings come from `basalt-vision --model FILE` (the server's `vision` with a GPU number starts it). |
| `--list-flags` | engine | | Print the flags this build accepts and exit, touching no GPU; the server asks for them to check a config. |
| `--gpu-plan` | engine | | Print the `--gpu`, `--gpu-mode` and `--gpu-share` choice as JSON, with what the start would place on each card and in RAM ([the memory section](gpus.md#what-fits-the-plans-memory-section)), and exit. |
| `--plan-reclaim-mib CARD:MIB,..` | engine | none | With `--gpu-plan`: memory per card, in MiB and by `--gpu` number, to count as free on top of what the driver reports, for a start that replaces processes running now (a server it restarts). [GPUs](gpus.md#a-start-that-replaces-a-running-server) |

## Timing and profiles

<!-- flag rows: engine -->
| Flag | Binary | What it does |
|---|---|---|
| `--stats` | CLI | Per-token wall time, host phases and the pool's breakdown. |
| `--no-pool` | CLI | Skip the CPU expert pool: the GPU-only floor. |
| `--no-capture` | CLI | Run layers directly, not as graphs. Needs `--no-pool`. |
| `--stage-timing` | CLI | Per-stage shares by kernel count. Needs `--no-capture`. |
| `--graph-only` | CLI | Time the per-layer `pre` graphs only. |
| `--gpu-only-full` | CLI | Replay every graph and the head, no pool: the per-token GPU floor. Not with `gpu-mode split`. |
| `--gpu-stages` | CLI | Time each layer's three graphs, print, exit. Not with `gpu-mode split`. |
| `--profile` | serve | GPU stage times per request. Not for A/B timing. |
| `--wait-stats` | serve | Host wait times in the decode loop. |
| `--gap-warnings [N\|all]` (or `=N\|all`) | serve | A warning line per decode gap over N ms (default 50), naming its cause; `all` drops the per-slot limit; at most 1000 lines an hour, then one capped line. `basalt serve --debug` turns it on. |
| `--trace-ring[=S]` | serve | Flight recorder: keeps the last S s of trace events in RAM (default 10, at most 60), dumped to a JSON file by `POST /v1/trace`; the dumps open in [ui.perfetto.dev](https://ui.perfetto.dev). `basalt serve --debug` turns it on. |
| `--trace-dir DIR` | serve | Where the trace dumps go (default `basalt-traces`). |
| `--trace-gap-ms MS` | serve | A decode gap of MS ms or more dumps the flight recorder on its own too, at most once a minute. |
| `--decode-timing` | serve | Qwen4: decode windows, host phases, adaptive swap bytes and the time to the first token by phase. |
| `--draft-log FILE` | serve | One line per verify window (width, accepted, time), and a `K` line each time prompt lookup skips the drafter launch (match, proposals, window). |
| `--reproducible` | serve | Decisions that otherwise follow measured times use fixed costs: the draft policy prices a window by its size's prior shape, batch rounds take their fixed rules, the adaptive tier takes each step at a fixed round (waiting for its copies), the prompt split keeps its first cut, and the expert split plans with the link rate the driver reports (generation and width, not probed) and the pool's prior cost. Greedy requests replayed one at a time from the same start then repeat their text and expert placement; concurrent requests repeat only when they are admitted at the same windows. The elastic KV plans its expert-cache cuts from the free VRAM after startup checkpoint reservation (rounded to 32 MiB). If that query fails, it uses live room; otherwise only live room more than 256 MiB below the plan overrides it. Both fallbacks warn. It changes which path computes an expert (GPU or CPU), not the arithmetic of either. `qwen4exp` packs (Flash-Next, Qwen4-MoE) have all of these; other models the draft policy, and the batch rounds where the model measures them (DeepSeek V4.1, Mistral 5). For benchmarks; against `--diag-tier-frozen`: [placement](placement.md). Config: `"reproducible": true` under `engine`. |

For `--reproducible` replays with a partially resident [adaptive expert tier](adaptive.md), check the expert
cache slot count in the startup log. With [`--expert-cache auto`](index.md#expert-cache-and-memory), available
VRAM can change that count between starts. For a fresh-start comparison, choose an explicit count that fits
both runs and replay the same requests in the same order, one at a time.

Repeating a prompt later in a session can give a different result because earlier requests may have moved
experts. To exclude adaptive swaps from an identity check, set `--adapt-swaps 0` and, for a peer tier,
`--peer-adapt-swaps 0`.

On the Qwen4 request decode loop, `--decode-timing` prints `basalt decode timing` and `basalt decode host`.
The first summarizes verify, commit/emit and drafting; the second breaks out host phases at the loop's timing
marks. The `profile read` and `draft prof read` marks do little without `--profile`. Adaptive copy-worker
time overlaps the loop. Swap MiB count submitted expert copies into devices that run layers (including
promotions from peers) and evictions back to RAM, not refills of the peer cache. Batch slot reports use
shared verify timings and the engine's adaptive totals while the slot was active. These may include
other slots' work and must not be summed across slots.

When a decoding slot makes room for its KV by moving idle conversations out of VRAM, its timing report
also gives the count and total wall time of completed parks. The time includes any overlapping work and
is already part of the requesting slot's elapsed decode time. Parks during prompt admission and refused
moves are excluded.

Each request pass also prints `basalt serve: to the first token`, ahead of its `prompt` line: the time from the
engine taking the request to the first token it writes, from the request's own loop or the batch slot it moves to.
The phases sum to the total: `wait` (a save the previous request left), `match` (prefix matching), `ram` (the RAM
guard), `disk` (a stored conversation's read), `park` (the current and idle conversations parked for room), `restore` (a slot's,
a parked or a checkpointed conversation mounted), `kv` (the prompt's KV room), `read` (prompt chunks and pictures,
including slot windows run beside a chunk), `slots` (slot windows between chunks), `windows` (the prompt tail read
as decode windows, their count in parentheses), `commit`, `checkpoint`, `prompt end` (the prompt buffers given
back) and `other`; then `decode setup` and `first window`. A request that waits for room or gives way starts a new
pass; the server's queue is not counted.

With `--decode-timing`, the prompt continuation check reports the longest token ID prefix among the
candidates it examined and the eligible history length. An exact match uses the same IDs. A same-bytes
match can keep different token cuts of the same rendered text. Markers without bytes must match by ID.
A changed reply, an image boundary or insufficient context can rule out a continuation. The prompt read
line gives actual reuse, which can still include a shorter shared prefix. The check logs counts only.

For a final turn without tool calls, keep sending the same `tools` list and set `tool_choice` to
`"none"`. Basalt keeps the tool declarations in the prompt and adds a short instruction at the end
of the history. The reply parser treats tool markup as text. Omitting the list instead can change
the start of the prompt and leave very little to reuse.

For chat completions, send the same `messages` and `tools` to `POST /apply-template` twice, once with
`"tool_choice": "auto"` and once with `"tool_choice": "none"`. Compare the returned `prompt` strings
to find the first difference. The engine's prompt read line reports how many tokens it reused.

## Dumps and speculation tests

<!-- flag rows: engine -->
| Flag | Binary | What it does |
|---|---|---|
| `--dump-residual`, `--dump-mixed`, `--dump-final-r` | CLI | Write residual or head inputs as f32, for bisecting. `--dump-final-r` writes nothing today. |
| `--dump-routing` | CLI | Routed expert ids and weights per layer and position. |
| `--spec-oracle FILE` | CLI | With `--spec N` on a pack without a drafter: draft from an expected continuation. The verify exactness test. |
| `--prefill-until P` | CLI | Batch the first P prompt positions; run the rest teacher-forced. |
| `--spec-corrupt N` | CLI | Replace every Nth draft with a wrong token, to test rejection. |
| `--diag-batch-check` | CLI | With N sessions (2 or more: `--max-running N`) and a prompt: every session's windows alone from a fresh start against the same windows in company from a fresh start, bitwise. A control pass then runs the company pass again and must match it ([batched decoding](../architecture/batching.md)). On Qwen4-35B-A3B with a two-card split and the pipeline on, two more passes run. The staged pass must match the company pass bitwise. The overlapped pass must match each session's window run alone (measured on Qwen4-35B-A3B only). |
| `--diag-gpu-check` | CLI | With `--tokens-file`, `--max-new N` and two or more cards: the prompt and N greedy steps, each step's logits recorded (`--diag-gpu-trace FILE`) or compared with a reference run's (`--diag-gpu-ref FILE`, which feeds the reference's picks so every step sees the same context): bitwise steps, greedy identity, KLD (mean and worst step), top-1 ([several GPUs](../architecture/multi-gpu.md)). |
| `--diag-gpu-cut L` | CLI, serve | With `gpu-mode split`: the first layer of the second card, in place of the cut the shares make. One flag for every model. |
| `--diag-gpu-same` | serve | Flash-Next with `gpu-mode split` and `--diag-gpu-cut L`: both stages of the split on GPU 0, the split's reference. |
| `--diag-main-card-bits` | CLI, serve | Flash-Next: the other cards' stages run the main card's cuBLAS algorithms and plan by its SM count, so a peer's prompt stages and a split are bitwise against the main card (and `--diag-gpu-same`). A normal run lets each card use its own, which costs nothing and keeps the BF16 KLD level; the flag costs a little prefill speed. |
| `--diag-fixed-experts` | CLI, serve | Flash-Next: a prompt's experts all run on the GPU and a window's verifiers see none in VRAM, so the CPU pool computes every window row; two placements of the same experts (a split and its `--diag-gpu-same` reference) then compute the same rows. |
| `--diag-dump DIR` | CLI | DeepSeek and Inkling 2 Mini: write the drafter's block dumps into DIR (Inkling 2 Mini: `dspark.bin`, the screened picks against the exact head's). |
| `--diag-logits FILE` | CLI | Write each decoded row's logits (f32) to FILE: the prompt's last token and, with `--diag-serial-prompt`, every prompt token; with more than one row a window, no drafting. |
| `--diag-serial-prompt` | CLI | Run the prompt one token a step through the decode path. |
| `--diag-rows N` | CLI | Hy4-flash and ERNIE-5.5-Flash: read the prompt in windows of exactly N rows. |
| `--diag-tree-verify` | CLI | Qwen3.8-27B: also run each plain verify window as a chain-shaped tree window and compare the two. |
| `--diag-teacher` | CLI | DeepSeek, Hy4-flash and GLM-5.3-Flash with `--spec-oracle`: teacher-forces the file's tokens and counts differing picks. |
| `--diag-tensor-link host\|p2p` | CLI, serve | With `gpu-mode tensor`: the link the two cards' all-reduces and logit hand-off use. `p2p` writes into the other card's memory (and fails if CUDA reports no peer access); `host` goes through pinned host memory, which every pair of cards has. For comparing the two on one box. |
| `--diag-tier-frozen` | CLI, serve | Expert tier: no bus fetches of missed experts and no promotions, so the tier's placement is not moved by those two paths after load (the start, SSD reads, prompt staging and, on some models, KV growth are separate). A repeatability knob for reproducing or bisecting a run, not a way to fit more or go faster. DeepSeek, ERNIE-5.5, Gemma 4, GLM-5.3-Flash, Hy4-flash and Mistral 5 read it; Flash-Next and Qwen4-35B-A3B do not (`--adapt-swaps 0` stops their swaps). Against `--reproducible`: [placement](placement.md). |
| `--diag-drafter-gpu DEV` | CLI, serve | DeepSeek: the card the drafter runs on. |
| `--force-zero-doorbell` | serve | Scheduling test on a card that cannot hold every expert. The output is wrong by design. |

With `--decode-timing`, each new image encode reports its grid, row count and elapsed time.
A prompt part containing media reports media rows, total tokens and wall time for the whole part,
including text and any interleaved work. Reusing cached embeddings skips the encode.

## Experts and n-gram table

<!-- flag rows: engine -->
| Flag | Binary | Default | What it does |
|---|---|---|---|
| `--ple-delay-us U` | engine | 0 | Fault injection: each n-gram row read completes no earlier than U microseconds. Settings of the table's reads (`ple-io`, `ple-row-cache`, `ple-inflight`) are in [configuration](index.md#expert-cache-and-memory). |
| `--diag-tier-ram N`, `--diag-tier-vram N` | CLI, serve | off | Hold N experts per layer in the RAM tier, and at most N per layer in the VRAM tier, whatever fits. For reproducing and bisecting placements. Read by the models that read `--diag-tier-frozen`. |

### CPU expert pool measurements

On a hybrid CPU, an SMT CPU or a WSL2 guest comparing two counts, look in the engine log for `expert pool: comparing`. The comparison counts
CPU decode batches that have work. A generated token can account for several batches or none.
The final `active workers` line names the chosen count. If the pool shuts down early, the log
gives the batch count reached. Qwen4's `pool_workers` in the startup information counts created
threads and stays the same when the comparison parks some of them.

## Quality suite, KLD gate and bench

<!-- flag rows: bench engine -->
| Flag or key | Binary | Default | What it does |
|---|---|---|---|
| `--quality FILE` | bench | | Run the quality suite against a stored BF16 `.safetensors` reference. [quality suite](../precision/quality-suite.md) |
| `--smoke` | bench | | Quality suite: deterministic smoke slice (every 20th conversation shorter than 5,000 tokens). |
| `--quality-top K` | bench | 256 | Quality suite: top-K ids written per row (`score_top=K`, 1..256). |
| `--quality-role R` | bench | `assistant` | Quality suite: rows to score (`assistant`, `other`, or `all`). |
| `--quality-max-context N` | bench | 5120 | Quality suite: `--max-context N` for the engine (unless overridden after `--`) and skip longer conversations. |
| `--quality-boot B` | bench | 2000 | Quality suite: conversation-level bootstrap resamples (fixed seed 0). |
| `--kld [N]` | bench | 20 chunks | Run the wikitext PPL/KLD/top-1 gate through decode. [wikitext KLD](../precision/quality.md#wikitext-kld) |
| `--kld-base FILE` | bench | | The llama.cpp KL-divergence base for `--kld`. |
| `--kld-t N` | bench | 3 | Tokens per verify window in `--kld`. |
| `--ppl-base`, `--ppl-out` | serve | | Base file for `ppl=` requests (wikitext KLD), and where `ppl=` and `score=` requests write rows. |
| `ppl=K`, `ppl_t=T` | request keys | | Wikitext KLD gate: score chunk K; window width T. |
| `ppl_score`, `ppl_force` | request keys | `1`, `0` | Timing modes on a `ppl=` request. `ppl_score=0` forces the same tokens through the same windows without scoring or writing rows, so a run's cost can be read apart from its scoring. `ppl_force=1` drafts and sizes windows as decoding does and judges the drafts against the chunk's tokens, so every drafting rule writes the same text and the runs are comparable by speed alone; the rows are not scored, and relaxed drafting and grammar enforcement are off for the replay. |
| `score=N`, `score_top=K` | request keys | | Teacher-force the request's own ids and write the rows from position N to `--ppl-out` with their K likeliest ids (0: the whole row). [quality suite](../precision/quality-suite.md) |

To inspect the engine command before a run, use `bin/basalt-bench --config basalt_config.json --print-command`.

<!-- flag rows: bench -->
| Bench flag | Default | What it does |
|---|---|---|
| `-t conv,struct,prose[,grammar]` | `conv,struct,prose` | Decode fixtures, run in that order. `grammar` is opt-in: runs `conv.ids` under a multi-field JSON-object schema and passes `--grammar on` unless overridden. |
| `-p DEPTHS` | `-p 16384` with no `-t` or `-p` | Prefill depths, e.g. `32k`. |
| `--depth-decode N` | | (Lapilli) After each `-p` prompt, write N tokens and report the writing speed at that depth. |
| `-r N` | 1 | Repetitions; above 1 the table shows mean and deviation. |
| `--seed N` | | Seed decode requests and the random part of prefill prompts. `-o json` records the explicit seed as a decimal string for these runs. It does not control quality or KLD checks. |
| `--config FILE` | | Read the model, GPUs and engine flags from a [serve config](index.md#how-settings-are-given) with exactly one model (requires Python). The model path is relative to the file. Server and sampling settings are ignored. Model settings override `engine`, and command-line flags override both. The engine rejects flags the model does not accept, even in `engine`. Use without `--model`, `--community` or `--hardware`. |
| `--set "FLAG VALUE"` | | Replace or add engine arguments (repeatable). |
| `--lora FILE`, `--lora-scale F` | | (Lapilli) A LoRA adapter every engine places once started; every request runs it at `--lora-scale`. |
| `--engine PATH`, `--fixtures DIR` | `basalt` beside the bench, `data/bench` | Binary and fixtures. |
| `-o md` or `json` | md | Output format. |
| `--power-label W` | read from the GPU | The power limit to print. With `--community`, supply the system limit in watts for an [integrated GPU](../arm64.md). Discrete cards require the limit read by NVML. |
| `--logs DIR`, `--no-windows`, `--print-command` | | Logs, window stats, command printing. |
| `--hardware` | | Measure CPU, RAM and each GPU's link, then exit. |
| `--community`, `--submitter NAME`, `--notes TEXT`, `--community-dir DIR` | | The community preset and its row, which names the model ([community runs](../community.md)). |

`basalt-device` (the build folder, or an unpacked release's `bin/`): `--max-context N`, `--list-devices`, `--link-rates`, `--integrated`, `--selftest`.

## Experiment keys (`--exp`)

`--exp NAME=VALUE[,...]` sets experiment switches, on every model (Basalt reads it with a Qwen4 alone). They carry no stability promise and go away
with their experiment.

- `concur9_logit_hash=1`: print a hash of each accepted row's head logits on stderr.
- `spec_log=1`: with `--draft-log`, also write each row's target distribution.
- `host_ev=1`: print GPU time per window's verify, commit and draft, and the idle gap.

## Inkling 2 environment flags

Environment variables read once by the Inkling 2 engine.

- `BASALT_INK_PROMPT_INT8_V70=0`: on a V100, return the INT8 KV prompt (`--kv int8`) to the emulated attention kernel. By default it runs on the same WMMA tensor-core kernel as the fp16 and fp8 caches, dequantising each tile to fp16.

## Flash-Next and Qwen4 environment flags (Lapilli, V100)

Environment variables read once at the start, to compare a prompt's read with and without one of its parts. None is needed to run;
the replies are of the same quality with any of them.

- `BASALT_LANES=0`: a prompt chunk goes through the layers whole instead of in two halves one step apart; `=N` sets the fewest tokens
  a chunk needs for two halves (2,049).
- `BASALT_MOE_V70=0`: the prompt's routed experts run on MMQ's integer products, as on other cards.
- `BASALT_PEER_PIECES=0`: the second card takes no chunk longer than its buffers; its experts are then streamed to the main card.
- `BASALT_PEER_SUMS10=0`: the second card's sums cross the link as FP16 rows instead of 10 bits a value.
- `BASALT_PEER_PARTS=1`: the second card's activations and its sums cross whole, instead of in up to eight parts.
- `BASALT_LOAN_RETURN=0`: the experts a prompt's read moved out of the cache are all back before the first window.
- `BASALT_VICTIM_QUOTA=1`: on two cards with adaptive swaps, Basalt 0.9.0's victim quota: in each layer, up to a quarter as
  many experts as `--adapt-swaps` stay in the prompt's lend region without a RAM copy, as experts the swaps may move out.
  Off by default: a read took those experts back from the file before its first window (`basalt-bench`, the Flash-Next at
  4K: 25.5% slower than v0.16 with the quota, 0.7% without).
- `BASALT_PLE_VIEW=0` or `1`: the n-gram table's rows of a prompt through reads in flight, or through a view of the file (the default
  on Windows).
- `--exp prefill_q8_direct=0`: every Q8_0 matrix is turned into fp16 before its product, also for a few hundred tokens.
- `--exp prefill_narrow=0`: the products by matrices of few rows run on cuBLAS at every width; `=2`: on the V100's own kernel at every width
  instead of up to 1,024 rows, so that a token's bits never follow its chunk's width.
- `--exp skip_incoming=0`: on two cards, a round of a Qwen4's adaptive tier may take to the main card an expert that is still on its way to
  the second one, instead of leaving it alone. A prompt read after a conversation is then about 1.4 % slower.
- `BASALT_DRAFT_V70=0`: with an INT8 K/V cache, the MTP drafter's attention goes back to the kernel without tensor cores. With FP16 K/V
  it changes nothing: that kernel serves INT8 rows only.

Basalt 0.11.0 does these things differently from 0.10.0. On a V100 each keeps the way of Lapilli 0.17 until it is measured there; the
key takes the other way (`1` Basalt 0.11.0's, `0` Lapilli 0.17's). The replies do not change.

- `--exp series=1`: a lone conversation on several slots drafts chains of up to 16 rows when the lookup finds a long repeat, in the rows the
  batch windows hold already.
- `--exp qsa_seg_stream=1`: the windows of several conversations score the sparse attention's keys with the kernel that reads each
  conversation's keys once. It copies ahead with instructions a V100 lacks.
- `--exp gu_rows2=1`: NVFP4 experts of 2,048 by 512 (the 35B-A3B models) take the gate and up rows two by two in small windows.
- `--exp router_3072=1` or `=0`: the router of a model 3,072 wide (Hy4-flash, Mistral 5 Nano) reads its gate with Basalt 0.11.0's kernels for
  every call, or for none. By default a V100 takes them for a window of 2 rows or more, where they take up to 35 % less time (Hy4-flash then writes
  structured text about 0.5 % faster), and keeps Lapilli 0.17's for a prompt, which gained nothing.
- `--exp dspark_moe_grouped=1`: DeepSeek 4.1's DSpark drafter runs its experts in groups of tokens that picked the same ones.
- `--exp ds_early_copies=1`: a prompt's layer on DeepSeek 4.1 has its first experts copied from RAM while its attention runs.
- `--exp ds_down_last=1` or `=0`: on DeepSeek 4.1, the rows of a prompt's experts are gathered once the gate and up weights have landed, the
  down weights being copied behind them, in every chunk or in none; with `=N` above 1, in chunks of at most N tokens. By default a V100 does so
  up to 2,048 tokens: two of them read 200 tokens 9% faster, 300 7%, 1,000 to 1,500 4% and 2,600 the same, but 4,000 5% slower.
- `--exp df2_host_taps=1`: the rows a prompt leaves for the DFlash 2 drafter are kept in RAM instead of on the card (about 130 MiB of VRAM), and
  taken back 256 at a time.
- `--exp ple_async=1`: a lone conversation's window whose experts are not all on the main card has its n-gram rows collected by a thread of
  their own, beside the first layer's experts, instead of before them.
- `--exp ar_drain=1`: with every expert on the main card, a lone conversation's window waits for the end of the previous window's commit instead
  of taking what is left of it.
- `--exp plan_extra=1`: the plan of an expert tier (Hy4-flash, DeepSeek 4.1) leaves 2 GiB of RAM free beside `--ram-reserve-mib`. On two V100s
  with a reserve of 10 GiB, Hy4-flash's first card then holds copies alone from 60.9 GiB of free RAM at start instead of 58.9. Below that, it
  holds experts of its own that RAM does not.
- `--exp page_cache_load=1`: a load of 1 GiB or more reads the pack through the system's file cache when 32 GiB of RAM stay free beside it, and
  leaves it there, instead of reading the drive around that cache.

Basalt 0.12.0 brings these. The first six are off on a V100; the others are on, and `0` goes back to the way of
Lapilli 0.18, to compare. The replies do not change, but with `peer_balance`.

- `--exp gdn_fold=1`: with two slots or more on one card, the MTP drafter, `--spec` 2 to 8 and no image input, a window leaves the rows it
  keeps to the slot's next one, whose recurrence takes them up first, instead of launching them on their own.
- `--exp mmvf_wide=1`: the BF16 products of a decode window of nine rows or more, 3,072 or 768 values wide (Mistral 5 Nano), run on tiles that
  hold the window's rows in registers. A V100 keeps the tiles of v0.18, with the same bits: the new ones take 4.5 ms more there for a window
  of 16 rows, and 7.3 for one of 32.
- `--exp peer_balance=1`: with a second card that holds experts (`--gpu-mode peer`), on models whose layers have experts of one size (DeepSeek
  4.1, Hy4-flash), the experts used most alternate between the two cards, and a move weighs what each card computes. On a V100 the second card
  starts with a run of less used ones, and one moves there by its age alone, as up to v0.18: what it computes comes back through the PC's
  memory. With those places two V100s write a conversation with the Coder at 75 tokens a second instead of 69, prose at 63 instead of 61, and
  read a little faster. A model with few bits a weight can write another reply from one to the other, as it does whenever an expert is held elsewhere.
- `--exp hy4_warm=1`: on Hy4-flash, with an NVFP4 pack, experts in RAM and a processor of two L3 caches or more, each layer of a decode window
  guesses two experts that the next one will read there, and a request that samples sizes its drafts by their chances. The guess is a norm, a
  mix and a router more in every layer. Never measured here: our machine has one L3 cache.
- `--exp pin_map_room=1`: before it places the experts, a model whose experts live on the cards and in RAM (DeepSeek 4.1, Hy4-flash) keeps room on
  every card for the page tables of the RAM it will pin, one byte in 512. By default a V100 keeps apart only what exceeds 256 MiB: up to 128 GiB of
  pinned RAM the places are those of v0.18, the tables coming out of the room kept for the kernels, or of the second card's reserve. On two V100s
  with 96 GB of RAM the whole room is 109 MiB, and with it Hy4-flash has one expert less in every layer on each card.
- `--exp beside_pace=1`: on one card with several slots, how a prompt read beside replies being written shares the card with them (Qwen3.8-27B,
  DaisyRose-27B, Qwen3.6-35B-A3B, Gemma 4, Inkling 2). By default on a V100 the prompt reads about 2,000 tokens from one window to the next,
  however long that takes, as up to v0.18: a long prompt is read sooner, and the replies stop meanwhile. With 1 the replies wait for twice the
  time of their window at most, between 20 and 80 ms, as in Basalt: they hardly stop, and the prompt is read in the time that is left. From 2
  on, the value is the longest wait in milliseconds. Some 12,200 tokens that arrive beside three replies, time to the first token and the longest
  the replies stop: Qwen3.8-27B 9.9 s and 1.8 s, with 1 11.8 and 0.3, with 400 10.5 and 0.6; Qwen3.6-35B-A3B 2.0 and 0.4, with 1 2.2 and 0.1.
- `--exp router_5120=0`: the router of a model 5,120 wide (DeepSeek 4.1) reads its gate in a decode window with the general kernel.
- `BASALT_HC_STREAM=0`: the hyper-connections of a decode window run on the kernel used up to v0.18.
- `BASALT_KQ_ROWS=0`: the products of a decode window by Q4_K and Q5_K matrices run on the layout used up to v0.18.

Six are Lapilli's own:

- `--exp ds_peer_sums=0`: on DeepSeek 4.1 with two cards (`--gpu-mode peer`), the second card sends back an FP32 row for each expert that a
  token of a prompt picked, as Basalt does. By default on a V100 it adds those rows up and sends one FP16 row a token, about six times fewer
  bytes on its link: on two V100s, the second with four PCIe lanes, the Coder reads 1,000 tokens 8% faster, 4,000 13%, 8,000 20% and 16,000
  24%. The sums' buffers take about 90 MiB of that card. The replies can differ in their last bits, as they do when an expert is held
  elsewhere; the quality gate gives the same score (KLD 0.854 against 0.855, same top-1 70.3% against 70.4%).
- `--exp ds_arena_loan=0`: on DeepSeek 4.1 under Windows, a prompt frees the main card's whole arena of expert copies for its workspaces and
  gets it back empty. By default on a V100 they go into the end of that arena, and most copies stay for the prompt and for the first words of
  its reply: on two V100s the Coder reads 300 tokens 72% faster, 1,000 57%, 4,000 22%, 8,000 8% and 16,000 7%, and writes the first 64 tokens
  after a prompt 54% faster (they find 97% of their experts on the cards, against 72%). It takes 1 GiB free beside the arena
  (`--vram-reserve-mib 700` leaves it with one slot); with less, the log says that the arena cannot lend its end and the prompt frees it. The
  replies can differ in their last bits, as above; the quality gate gives the same score (KLD 0.854 both ways, same top-1 70.3%). `2` also
  fills the borrowed memory with NaN before the prompt uses it: a read that counted on bytes it has not written would show.
- `--exp ds_x_first=0`: on DeepSeek 4.1 with two cards (`--gpu-mode peer`), a layer's activations leave for the second card on a stream of
  the main card's lowest priority, as in Basalt: they are turned into bytes 2,048 tokens at a time, and each of those pieces waits for a
  pause in the main card's own products. There is none when that card holds a copy of every expert it computes, which a prompt's loan makes
  frequent. By default on a V100 they leave on its highest: two V100s read a prompt of 7,600 tokens 4% faster, and 12% when one phrase fills it. No value changes.
- `--exp ext_recount=1`: a prompt of more than 2,048 tokens borrows the places of some experts (DeepSeek 4.1 over two cards with `--gpu-mode split`,
  or any model of this tier whose experts do not all find a place on one card). By default a V100 takes back as many as at the start, or as many
  as the card holds when they do not go in, and keeps them as they are until an eighth more would fit. With 1 it counts the free memory again at
  every message, as Basalt does since 0.12.0, and takes one place more a layer as soon as one fits: every expert of these places is then read
  again. On two V100s the Coder took 3.4 s more before it read the first message after a long one: 14.5 GiB, for one place in 192.
- `--exp qsa_topk_v70=0`: on Qwen4, each query of the sparse attention layers picks its 512 blocks with Basalt's two kernels. By default a V100
  has two of its own, which leave the unfinished block out of the sort, since it is always picked: the same cells in half the time of v0.18,
  and a quarter of Basalt 0.12.0's in a prompt (16,384 cells under a context of 36,864, 256 queries: 0.06 ms, 0.12 and 0.25).
- `--exp drawn_rows=0`: a request without a seed, at a temperature above 0, draws the drafts of DSpark and of DFlash 2 at random instead of taking
  the likeliest ones. A row then keeps its draft according to the chances the two models give it, or draws from what the draft leaves of its own
  model's distribution. By default that is done in every row a draft was drawn for, also when a copy of earlier text or the reply's grammar has
  put other tokens in the window, and in a window of one row: on toy models, the reply is then 0.013 points a token from the model's
  distribution at most (up to v0.18, up to 1.2 where it copies). With 0 it is done in the windows made of those drafts alone. So that the reply
  keeps that distribution, every request that samples then gives up the copies and the widths that what its drafts say would choose, as in Basalt
  since 0.12.0: its windows are shorter where the reply copies.

On the models of one card (Qwen3.8-27B, DaisyRose-27B, Qwen3.6-35B-A3B), `BASALT_DENSE_DIRECT=0` does the same as
`--exp prefill_q8_direct=0`: each matrix turned into fp16 first, and short chunks on MMQ.

## Mistral 5 Nano flags (Lapilli, V100)

- `--exp prompt_chunks_v70=N`: a prompt of more than N tokens is read in chunks of up to 8,192. By default 48 while the cards hold every
  expert, and 1,280 on one V100 with experts in RAM, which copies them in for each pass. With 0, or on two V100s while an expert is on no
  card, a prompt is read 16 tokens at a time.
- `--exp prompt_chunk_rows_v70=M`: those chunks have at most M tokens (in steps of 512).
- `--exp m5_peer_solo_rows=1`: with two cards and one slot drafting three tokens, a window verifies up to 32 rows, as on one card. By default
  a V100 keeps 16 there, and leaves the room of the wider window's buffers to the experts. The replies do not change.
- `--exp m5_sparse_homes=1`: one V100 whose experts have homes on the card stores their second matrix by columns, as Basalt does on other cards
  since 0.12.0. By default it keeps the pack's order there. Prompts are read alike, with the same bits.
- `--exp m5_peer_overlap=1`: with two cards, a sparse-attention layer collects its experts while its shared MLP runs, as with one card. Off: two
  V100s write structured text 1% slower with it, conversation and prose up to 1% faster.
- `--exp image_f16_v70=0`: the image encoder's rows and weights stay in BF16, as on other cards. A V100's tensor cores multiply no BF16, so it is
  slower; by default they are FP16 there.

## `basalt-plan`

`basalt-plan`, in the build folder (built with the `qwen4exp` model), prints how Flash-Next's expert tier is sized: the slots the VRAM holds
after the fixed costs. It starts no engine and reads no card.

| Option | Default | What it does |
| --- | --- | --- |
| `--max-context N` | 20480 | Context to plan for. |
| `--vram BYTES` | 12,000,000,000 | VRAM to plan within. |
| `--dense B`, `--embd B`, `--workspace B` | 0 | Bytes of dense weights, embedding and workspace. |
| `--state B` | the geometry's own recurrent state and convolution history | Bytes of non-evictable state. |
| `--pool B` | `--vram`'s | The same budget as `--vram`, and wins over it. |

## Console colors

On a terminal, the [server log](../running.md#the-console-log) highlights loading, prompt reading and generation.
Green marks `ready`, `loaded` and `end=stop`. Yellow marks warnings and `end=length`. Red marks errors.
Redirected output stays plain, as does output with `TERM=dumb` or a nonempty `NO_COLOR`.
Pass `--log-colors {auto,on,off}` (CLI or config) or set `BASALT_LOG_COLORS` (`auto`, `on`, or `off`) to override the default `auto` mode; `--log-colors` takes precedence over `BASALT_LOG_COLORS`. `on` always wraps the console stream in ANSI colors even when redirected or with `TERM=dumb` or `NO_COLOR`; `off` disables color. The browser's log buffer stays plain.

## Environment variables

| Variable | What it does |
| --- | --- |
| `CUDA_VISIBLE_DEVICES` | Narrows the cards the engine sees; `gpu` numbers count within its list ([GPUs](gpus.md)). |
| `CUDA_BINARY_LOADER_THREAD_COUNT` | When Basalt selects eager CUDA loading for concurrent prompt reads, it uses up to eight available physical CPU cores to prepare device code at startup. Setting this variable or `CUDA_MODULE_LOADING` explicitly leaves the loader thread count under your control. |
| `CUBLAS_WORKSPACE_CONFIG` | When unset, adapters that supply their own cuBLAS workspaces (currently `qwen4exp` and `mistral5`) set `:16:8` for the default pool. An explicit value takes precedence; other adapters leave it unchanged. |
| `NO_COLOR` | Set to any nonempty value (such as `1`) to disable [console colors](#console-colors) in the server when using `auto` mode. |
| `BASALT_LOG_COLORS` | [Console color](#console-colors) mode when `--log-colors` is not passed: `auto` (default, also when unset or empty), `on`, or `off`. Any other nonempty value fails at startup when selected. |
| `BASALT_I8_RASTER` | The int8 prompt GEMM's raster group in token tiles: `0` tokens fastest, N that many tiles a group. Unset: tokens fastest below 64 MB of L2, 4 tiles above. |
| `BASALT_GEMMA4_WIDE_WINDOWS` | `1`: (Lapilli) Gemma 4 26B-A4B's batch windows up to 64 rows on a card without the driver's virtual memory management (a V100 under Windows), where Lapilli keeps v0.16's 16 rows: with eight answers at once, the wide windows gave each three drafts a round instead of one, and the eight wrote 11.5% slower on a V100. `0`: 16 rows on any card. A pack without experts always runs the wide windows. |
| `BASALT_QSA_UNION_CAP` | Qwen4-35B-A3B and Flash-Next prompt reads: cap of the sparse-attention union kernel in blocks, 1 up to its limit. For sweeps; the output is deterministic for a cap. |
| `BASALT_QSA_DUMP` | Path: append each prompt chunk's sparse-attention selection to this file, to compare with another implementation. |
| `BASALT_EXP_DRAFT_COST` | `1`: batch rounds price their draft rows in the draft cost model. (Lapilli) Unset, a V100 does it for the models that draft their whole window every round (Qwen4-35B-A3B, Qwen3.8-Flash-Next, Tinfield-1) and other cards do not; `0` turns it off. `--reproducible` keeps it off. |
| `BASALT_PARK_HEAP_RELEASE` | `1`: (Lapilli) Basalt 0.9.0's releases of freed park memory (#2987, #2878): after a park or a restore that freed some, the server gives its pooled checkpoint blocks and its free heap back to the OS, so that an idle server's RAM follows its parked conversations down. A restore, or a one-slot server's park, waits for it before the prompt's read. Unset, as in Lapilli v0.16: the memory goes back when a segment pool is cleared, and the RAM guard still sheds it when RAM runs short. |

Build-time variables (`BASALT_MODELS` and the other CMake options) are in [building](../building.md).
