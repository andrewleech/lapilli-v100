# Benchmarks

What Lapilli v0.11 does on one Tesla V100 32 GB, model by model, against the other engines that run these models on the same
card, and against Lapilli v0.10. Every figure of a chart is in the table under it, and every figure comes from
[`benchmarks.json`](benchmarks.json), which `tools/bench_charts.py` draws: a chart, its table and the data can't disagree.

**How to read them.** Solid bars were measured here, on the same machine, with the same client and the same prompts. Hatched
bars are another project's own published figures: another machine, other weights, and for some prompts another text. They are
shown because their authors publish them for the same card, at the power limit we set for that comparison, and the conditions
are written under each chart. Nothing hatched was run by us.

**One setting per engine.** Each engine runs one configuration for every prompt of a chart (NInfer's hatched bars are the
faster of two of its configurations, prompt by prompt, as its own page shows them).

## Contents

- [Qwen3.6-35B-A3B](#qwen36-35b-a3b)
- [Qwen3.8-27B](#qwen38-27b)
- [Inkling 2 Mini](#inkling-2-mini)
- [Gemma 4 26B A4B](#gemma-4-26b-a4b)
- [Qwen3.8-Flash-Next](#qwen38-flash-next)
- [Long conversations](#long-conversations)
- [Against v0.10](#against-v010)
- [The answers don't change](#the-answers-dont-change)
- [Method](#method)

## Qwen3.6-35B-A3B

A mixture of experts of 35 billion parameters, 3 billion active, on one card, with the official Basalt pack (22.6 GB).

<!-- sum-a3b -->
Against llama.cpp on the same card, at 250 W: **x1.50 to x2.52** in writing over the eight prompts (x1.81, geometric mean), **x2.17 to x6.26** in reading. Against NInfer's published figures, at 200 W: **x1.29 to x1.56** over their seven prompts (x1.39), **x1.37 to x1.49** in reading.
<!-- /sum-a3b -->

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/bench/a3b-writing-dark.svg"><img src="assets/bench/a3b-writing-light.svg" alt="Qwen3.6-35B-A3B: writing speed on eight prompts, Lapilli against llama.cpp at 250 W and against NInfer's published figures at 200 W"></picture>

<details><summary>Table</summary>

<!-- bench:a3b-writing -->
**At 250 W: Lapilli against llama.cpp, on our cards**

| | Lapilli v0.11, measured here | llama.cpp b12919 (MTP, 2 drafts: its best single setting here), measured here |
|---|---:|---:|
| thinking | **372** | 186 |
| code | **338** | 178 |
| JSON | **497** | 197 |
| conversation | **285** | 163 |
| French | **250** | 151 |
| Chinese | **244** | 143 |
| story | **232** | 155 |
| prose | **253** | 154 |

**At 200 W: Lapilli against NInfer's published figures**

| | Lapilli v0.11, measured here | NInfer, its best mode for each prompt, as published |
|---|---:|---:|
| thinking | **378** | 265 |
| code | **339** | 254 |
| JSON | **496** | 319 |
| conversation | **286** | 193 |
| French | **252** | 191 |
| Chinese | **244** | 190 |
| story | **232** | 173 |
| prose | 253 | not published |
<!-- /bench:a3b-writing -->

</details>

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/bench/a3b-reading-dark.svg"><img src="assets/bench/a3b-reading-light.svg" alt="Qwen3.6-35B-A3B: reading speed by prompt length, Lapilli against llama.cpp at 250 W and NInfer's published figures at 200 W"></picture>

<details><summary>Table</summary>

<!-- bench:a3b-reading -->
**At 250 W: Lapilli against llama.cpp, on our cards**

| | Lapilli v0.11, measured here | llama.cpp b12919, its fastest setting for each length, measured here |
|---|---:|---:|
| 4K | **6,141** | 2,836 |
| 16K | **5,403** | 1,615 |
| 32K | **4,595** | 999 |
| 64K | **3,507** | 560 |

**At 200 W: Lapilli against NInfer's published figures**

| | Lapilli v0.11, measured here | NInfer, its best mode for each prompt, as published |
|---|---:|---:|
| 4K | **5,932** | 3,984 (4.2K) |
| 16K | **5,301** | 3,866 (13.4K) |
| 32K | **4,516** | 3,118 (40.2K) |
| 64K | 3,455 | not published |
<!-- /bench:a3b-reading -->

</details>

## Qwen3.8-27B

A dense model of 27 billion parameters, on one card, with the official Basalt pack (21.1 GB).

<!-- sum-27b -->
Against NInfer's published figures, at 200 W: **x1.22 to x1.28** in reading; in writing, ahead on 2 of their 7 prompts, behind on 5 (x0.79 to x1.20; x0.96, geometric mean).
<!-- /sum-27b -->

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/bench/27b-dark.svg"><img src="assets/bench/27b-light.svg" alt="Qwen3.8-27B at 200 W: writing and reading, Lapilli against NInfer's published figures"></picture>

<details><summary>Table</summary>

<!-- bench:27b -->
**Writing**

| | Lapilli v0.11, measured here | NInfer, its best mode for each prompt, as published |
|---|---:|---:|
| thinking | **134** | 117 |
| code | 128 | **147** |
| JSON | **229** | 190 |
| conversation | 82.0 | **104** |
| French | 70.4 | **78.9** |
| Chinese | 69.8 | **73.5** |
| story | 66.4 | **71.9** |
| prose | 76.8 | not published |

**Reading a prompt**

| | Lapilli v0.11, measured here | NInfer, its best mode for each prompt, as published |
|---|---:|---:|
| 4K | **1,227** | 958 (4.2K) |
| 16K | **1,157** | 946 (13.4K) |
| 32K | 1,055 | not published |
| 64K | 888 | not published |
<!-- /bench:27b -->

</details>

**Where we are behind.** The writing panel shows it: ahead on reasoning and on JSON, behind on the conversation, code, French, the story and Chinese,
by 5 to 21 %. Their weights are lighter (14.6 GiB, ours 18.8), and a dense model of this size reads all its weights for every window: without drafts
they write 43.7 tokens/s after 4K tokens where we write 37.6. The rest is how many drafted tokens a text keeps, which moves by about 10 % from one text to
another (their five 300-token prompts are not published). Their page also says that on a V100 the 27B's verify
rounds run the attention and the recurrence at the round's width, "which differs from one-column decode at the noise floor, so
long greedy text can part from plain decode at a near-tie"
([docs/tesla-v100.md](https://github.com/ashalliants/ninfer-3090/blob/beed6429/docs/tesla-v100.md)); in Lapilli a row's bits
are the same at every width, so the answer is the one without drafts, letter for letter ([measured](#the-answers-dont-change)).

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/bench/27b-depth-dark.svg"><img src="assets/bench/27b-depth-light.svg" alt="Qwen3.8-27B: writing speed after 4K, 43K and 172K tokens of context, Lapilli against NInfer's published figures"></picture>

<details><summary>Table</summary>

<!-- bench:27b-depth -->
**With drafts**

| | Lapilli v0.11, measured here | NInfer, as published |
|---|---:|---:|
| 4,215 tokens | **93.4** (81 to 127) | 85.4 (DFlash 2; MTP 84.6 to 84.7) |
| 42,663 tokens | **113** (94 to 128) | 69.5 |
| 172,487 tokens | 52.8 (47 to 68) | **56.7** |

**Without drafts, one token at a time**

| | Lapilli v0.11, measured here | NInfer, as published |
|---|---:|---:|
| 4,215 tokens | 37.6 (37 to 40) | **43.7** |
| 42,663 tokens | 33.8 (33 to 35) | **36.1** |
| 172,487 tokens | **25.0** | 24.1 (24.1 to 24.2) |
<!-- /bench:27b-depth -->

</details>

## Inkling 2 Mini

A looped mixture of experts of 26 billion parameters: 48 layer visits for each token. One card, the official `DQ8` pack
(19.7 GB) and, for the charts that say so, the DFlash 2 drafter added to it ([how](configuration/models.md#downloading-models-from-the-page)).

<!-- sum-inkling -->
Against NInfer's published figures on the same prompts, at 200 W: **x1.44 to x1.50** with the DFlash 2 drafter, **x1.54 to x1.75** with DSpark, **x1.06 to x1.31** in reading.
<!-- /sum-inkling -->

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/bench/inkling-dark.svg"><img src="assets/bench/inkling-light.svg" alt="Inkling 2 Mini at 200 W: writing and reading, Lapilli against NInfer's published figures on the same prompts"></picture>

<details><summary>Table</summary>

<!-- bench:inkling -->
**Writing with the DFlash 2 drafter (the prompts of basalt-bench, seed 7)**

| | Lapilli v0.11, measured here | NInfer, as published |
|---|---:|---:|
| conversation | **149** | 102 |
| JSON | **258** | 179 |
| prose | **139** | 92.9 (92.7 to 93.1) |

**Writing with the DSpark drafter (the official pack's)**

| | Lapilli v0.11, DSpark (the official pack) | NInfer, as published |
|---|---:|---:|
| conversation | **138** | 89.5 (88 to 91) |
| JSON | **264** | 151 |
| prose | **119** | 75.7 (75.6 to 75.8) |

**Reading a prompt**

| | Lapilli v0.11, measured here | NInfer, as published |
|---|---:|---:|
| 1K | **2,569** | 1,962 |
| 4K | 3,012 | not published |
| 8K | **2,896** | 2,727 |
| 16K | 2,713 | not published |
| 32K | 2,423 | not published |
<!-- /bench:inkling -->

</details>

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/bench/inkling-drafters-dark.svg"><img src="assets/bench/inkling-drafters-light.svg" alt="Inkling 2 Mini at 300 W: the DSpark and the DFlash 2 drafters on eight prompts"></picture>

<details><summary>Table</summary>

<!-- bench:inkling-drafters -->
**Writing, eight prompts**

| | with the DFlash 2 drafter (added to the pack) | with the DSpark drafter (the official pack) |
|---|---:|---:|
| thinking | **192** | 163 |
| code | 218 | **222** |
| JSON | **284** | 276 |
| conversation | **146** | 135 |
| French | **141** | 98.8 |
| Chinese | **121** | 101 |
| story | **135** | 117 |
| prose | **132** | 112 |
<!-- /bench:inkling-drafters -->

</details>

## Gemma 4 26B A4B

A mixture of experts of 26 billion parameters, 4 billion active, on one card, with the official pack (18.4 GB). v0.11 gives it kernels
of the V100's own where the ones it ran on were emulated ([how](v100.md#reading-a-prompt-the-fp16-tensor-cores)).

<!-- sum-gemma4 -->
Against v0.10, the same night: **x1.80 to x3.21** in writing, **x5.51 to x5.75** in reading.
<!-- /sum-gemma4 -->

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/bench/gemma4-dark.svg"><img src="assets/bench/gemma4-light.svg" alt="Gemma 4 26B A4B at 300 W: writing and reading, Lapilli v0.11 against v0.10"></picture>

<details><summary>Table</summary>

<!-- bench:gemma4 -->
**Writing**

| | Lapilli v0.11 | Lapilli v0.10, measured the same day |
|---|---:|---:|
| conversation | **221** | 107 |
| JSON | **350** | 109 |
| prose | **173** | 96.0 |

**Reading a prompt**

| | Lapilli v0.11 | Lapilli v0.10, measured the same day |
|---|---:|---:|
| 1K | 4,486 | not run |
| 4K | 4,433 | not run |
| 16K | **3,855** | 700 |
| 32K | **3,170** | 551 |
<!-- /bench:gemma4 -->

</details>

## Qwen3.8-Flash-Next

On two cards. The pack carries a list of the tokens its drafter can propose (40,525, and 65,774 more after one of those): 9 to 11 % of
the tokens of a French text are not in it, and each one ends a chain of drafts. v0.11's drafter picks from an index of the whole
vocabulary. Thirty-two prompts of 300 tokens, one after the other, with the list (`BASALT_MTP_INDEX=0`) and with the index, at 300 W:

<!-- flashnext -->
| Prompts | with the pack's list | with the index | |
|---|---:|---:|---:|
| French (10) | 79.6 tokens/s | **85.7** | +7.9% (± 1.5) |
| code (6) | 72.9 tokens/s | **76.5** | +4.7% (± 1.5) |
| English (8) | 78.3 tokens/s | **80.0** | +2.1% (± 1.1) |
| Chinese (4) | 74.5 tokens/s | **75.2** | +1.1% (± 1.3) |
| reasoning (4) | 69.9 tokens/s | **69.8** | +0.0% (± 2.1) |
| all (32) | 76.0 tokens/s | **79.0** | +4.0% (± 0.8) |
<!-- /flashnext -->

## Long conversations

A turn should read what is new, not the conversation again. One message of about 70 tokens at the end of a conversation of 16.7K, 66.6K and 133K tokens:

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/bench/turns-dark.svg"><img src="assets/bench/turns-light.svg" alt="The time of a short turn at the end of a long conversation: Qwen3.8-27B and Gemma 4 in v0.11 and v0.10, Qwen3.6-35B-A3B in v0.11"></picture>

<details><summary>Table</summary>

<!-- bench:turns -->
**Qwen3.8-27B**

| | Lapilli v0.11 | Lapilli v0.10, measured the same day |
|---|---:|---:|
| after 16.7K tokens | **157** | 247 |
| after 66.6K tokens | **197** | 427 |
| after 133K tokens | **251** | 672 |

**Gemma 4 26B A4B**

| | Lapilli v0.11 | Lapilli v0.10, measured the same day |
|---|---:|---:|
| after 16.7K tokens | **112** | 23,875 |
| after 66.6K tokens | 204 | not run |

**Qwen3.6-35B-A3B**

| | Lapilli v0.11 |
|---|---:|
| after 16.7K tokens | 60.6 |
| after 66.6K tokens | 75.5 |
| after 133K tokens | 96.8 |
<!-- /bench:turns -->

</details>

## Against v0.10

The eight models of v0.10, in alternation, at 300 W, on December 3; Hy4-flash's and Inkling's reading again on December 4, after
the last change to their router.

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/bench/releases-dark.svg"><img src="assets/bench/releases-light.svg" alt="Lapilli v0.11 against v0.10: writing and reading, model by model, at 300 W"></picture>

<details><summary>Table</summary>

<!-- bench:releases -->
**Writing**

| | Lapilli v0.11 over v0.10, measured the same day |
|---|---:|
| Qwen3.8-27B, conversation | x0.96 (86 to 83 tokens/s) |
| Qwen3.8-27B, JSON | x1.27 (184 to 234 tokens/s) |
| Qwen3.8-27B, prose | x1.14 (65 to 74 tokens/s) |
| DaisyRose-27B, conversation | x1.01 (85 to 85 tokens/s) |
| DaisyRose-27B, JSON | x1.17 (173 to 203 tokens/s) |
| DaisyRose-27B, prose | x0.98 (61 to 60 tokens/s) |
| Inkling 2 Mini (DSpark), conversation | x1.14 (121 to 138 tokens/s) |
| Inkling 2 Mini (DSpark), JSON | x1.22 (216 to 264 tokens/s) |
| Inkling 2 Mini (DSpark), prose | x1.13 (105 to 119 tokens/s) |
| Gemma 4 26B A4B, conversation | x2.05 (108 to 221 tokens/s) |
| Gemma 4 26B A4B, JSON | x3.20 (109 to 350 tokens/s) |
| Gemma 4 26B A4B, prose | x1.82 (95 to 173 tokens/s) |
| Qwen3.8-Flash-Next, a short answer | x1.09 (92 to 100 tokens/s) |
| Qwen3.8-Flash-Next, a long answer | x1.03 (129 to 133 tokens/s) |
| Tinfield-1, a short answer | x1.13 (91 to 103 tokens/s) |
| Tinfield-1, a long answer | x1.09 (128 to 139 tokens/s) |
| DeepSeek-V4.1-Flash Coder, code | x1.00 (97 to 97 tokens/s) |
| DeepSeek-V4.1-Flash Coder, text | x0.98 (65 to 63 tokens/s) |
| Hy4-flash, code | x0.98 (82 to 80 tokens/s) |
| Hy4-flash, text | x1.03 (58 to 60 tokens/s) |
| Hy4-flash, a long answer | x1.01 (79 to 80 tokens/s) |

**Reading a prompt**

| | Lapilli v0.11 over v0.10, measured the same day |
|---|---:|
| Qwen3.8-27B, 16K | x1.19 (979 to 1,164 tokens/s) |
| Qwen3.8-27B, 32K | x1.20 (886 to 1,063 tokens/s) |
| Qwen3.8-27B, 64K | x1.21 (740 to 897 tokens/s) |
| DaisyRose-27B, 16K | x1.45 (814 to 1,183 tokens/s) |
| DaisyRose-27B, 32K | x1.43 (748 to 1,069 tokens/s) |
| Inkling 2 Mini (DSpark), 16K | x1.84 (1,584 to 2,910 tokens/s) |
| Inkling 2 Mini (DSpark), 32K | x1.77 (1,454 to 2,580 tokens/s) |
| Gemma 4 26B A4B, 16K | x5.64 (693 to 3,911 tokens/s) |
| Gemma 4 26B A4B, 32K | x5.92 (548 to 3,246 tokens/s) |
| Qwen3.8-Flash-Next, 4K | x1.01 (1,176 to 1,187 tokens/s) |
| Qwen3.8-Flash-Next, 16K | x1.00 (1,447 to 1,448 tokens/s) |
| Tinfield-1, 4K | x1.01 (1,174 to 1,182 tokens/s) |
| Tinfield-1, 16K | x1.00 (1,448 to 1,447 tokens/s) |
| Hy4-flash, 4K | x1.00 (629 to 628 tokens/s) |
| Hy4-flash, 16K | x1.00 (819 to 819 tokens/s) |
<!-- /bench:releases -->

</details>

A prompt's speed depends on its text. Some of v0.11's faster kernels round a result differently in its last bits, so an answer can
part from v0.10's at a near-tie, and the new text keeps more or fewer drafts than the old one: alone, a prompt says little. Thirty-two
prompts (French, English, code, Chinese, reasoning), written by both versions in alternation, at 300 W, the mean gap prompt by prompt and
its standard error:

<!-- thirtytwo -->
| Model | French (10) | English (8) | code (6) | Chinese (4) | reasoning (4) | all 32 | same text in both |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.8-27B | +16.7% ± 1.9 | +8.3% ± 2.5 | +18.9% ± 2.4 | +33.0% ± 8.1 | +11.7% ± 5.2 | **+16.4%** ± 1.9 | 8 of 32 |
| DaisyRose-27B | +7.9% ± 2.0 | +5.5% ± 2.3 | +10.7% ± 2.7 | +8.6% ± 2.9 | +15.1% ± 1.2 | **+8.8%** ± 1.1 | 8 of 32 |
| DeepSeek-V4.1-Flash Coder | +5.1% ± 4.9 | +1.2% ± 0.9 | +1.2% ± 1.0 | +8.4% ± 11.3 | -0.1% ± 1.0 | **+3.2%** ± 2.0 | 2 of 32 |
| Hy4-flash | +0.8% ± 0.8 | -0.1% ± 0.7 | -0.2% ± 0.7 | -0.4% ± 0.8 | +1.0% ± 2.3 | **+0.3%** ± 0.4 | 0 of 32 |
<!-- /thirtytwo -->

## The answers don't change

A drafter only proposes: every token is the one the model itself picks. Two things make that exact in Lapilli, not only close:
a row's result has the same bits whatever the number of rows computed with it, so a window of 16 drafted tokens gives what 16
windows of one token give; and it was checked on the answers themselves.

<!-- exactness -->
| Model | Drafter | Prompts with the same text as without drafts | Writing, without drafts | Writing, with | |
|---|---|---:|---:|---:|---:|
| Qwen3.6-35B-A3B | MTP | 8 of 8 | 143 tokens/s | **299** | x2.10 |
| Qwen3.8-27B | DFlash 2 and MTP | 8 of 8 | 39 tokens/s | **97** | x2.51 |
| DaisyRose-27B | DFlash 2 | 8 of 8 | 34 tokens/s | **85** | x2.46 |
| Inkling 2 Mini | DFlash 2 | 8 of 8 | 105 tokens/s | **165** | x1.56 |
| Inkling 2 Mini | DSpark | 8 of 8 | 105 tokens/s | **144** | x1.37 |
| Gemma 4 26B A4B | its assistant | 8 of 8 | 116 tokens/s | **224** | x1.94 |

Speeds: the geometric mean over the prompts (one V100 at 300 W). The text of every answer is compared by its SHA-256.
<!-- /exactness -->

The quality of the engine's arithmetic, against the BF16 reference of each model (`basalt-bench --kld` or `--quality`, Basalt's own
gate), is v0.10's, within the noise of each gate:

<!-- quality -->
| Model | Reference | v0.11: mean KLD, same top-1 token | v0.10 | Basalt's published figures |
|---|---|---|---|---|
| Qwen3.6-35B-A3B | quality suite, 417 conversations | **0.01220, 96.77%** | new in v0.11 | 0.0119, 96.82% (RTX 5090) |
| Qwen3.8-27B | wikitext, 100 chunks | **0.02280, 93.32%** | 0.02297, 93.37% | 0.0259, 92.89% (RTX 5090) |
| DaisyRose-27B | wikitext, 100 chunks | **0.02475, 92.31%** | 0.02467, 92.17% | none published |
| Inkling 2 Mini | wikitext, 100 chunks | **0.00290, 97.82%** | 0.00288, 97.78% | 0.00305, 97.76% (RTX 5090) |
| Gemma 4 26B A4B | quality suite, 417 conversations | **0.03057, 96.17%** | 0.03042, 96.19% | 0.0293, 96.25% (RTX 5090) |
<!-- /quality -->

## Method

- **Machine**: 2 × V100-SXM2-32GB (one used for every chart of one card), Intel Core i9-14900K, 96 GB of RAM, Windows 10, CUDA 12.6,
  NVIDIA driver 561.17. Power limit of the card: 300 W (its default), 250 W or 200 W, written in each chart, set and read back
  before and after each run. The figures of a release are measured in one night, one model after the other: at 300 W the card reaches 83 to 84 °C (the
  limit of a V100), its driver lowers its clocks (1.2 to 1.5 GHz instead of 1.53), and it draws about 200 W. So 300 W is here hardly faster than 200 W, and
  a cooler card would be a little faster than these figures.
- **Client**: [`tools/bench_serve.py`](../tools/bench_serve.py), the same for every engine: one warm-up pass thrown away, then three
  passes, the requests in file order on even passes and reversed on odd ones; two or three alternating rounds; medians. The
  speeds are the servers' own clocks (`timings`): tokens decoded over decode time, prompt tokens over prompt time.
- **Prompts**: [`data/bench/serve/decode.jsonl`](../data/bench/serve/decode.jsonl) (eight prompts: a reasoning problem, code, JSON,
  a conversation and an essay at temperature 0.6, French, Chinese, a story; greedy and 300 tokens but for those two and JSON) and
  [`prefill.jsonl`](../data/bench/serve/prefill.jsonl) (4K to 64K tokens, a new prefix each time, so that nothing is reused).
  `basalt-bench` uses the same conversation, JSON and prose prompts with seed 7.
- **llama.cpp**: the official b12919 build for Windows (CUDA), ggml-org's `Qwen3.6-35B-A3B` Q4_K_M with its MTP head; the best of
  four settings (no drafts, MTP with 2 or 3 drafts, DFlash with 7) by the geometric mean over the eight prompts, for writing; the
  fastest of its settings for each length, for reading.
- **NInfer**: not run here (its Windows build does not target a V100, and its Linux build needs CUDA 12.8): its published figures,
  copied by program from its own chart data
  ([`tools/docs/v100_charts.json` @ beed6429](https://github.com/ashalliants/ninfer-3090/blob/beed6429/tools/docs/v100_charts.json)).
- **To redraw**: `python tools/bench_charts.py`; `--check` fails when a chart or a table is not what the data gives.
