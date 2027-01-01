# Measured details

[Lapilli](../README.md) · [Français](measured-details.fr.md)

The figures below are v0.16's, measured from December 19 to 21, 2026, on the same machine as [The models](../README.md#the-models), in two
sessions where v0.14 ran beside it in alternation, the order turned for the second: each speed is the mean of the two ("v0.14": the same
nights). A single session measured the quality, the writing without a drafter and the DFlash 2 drafter of Qwen4-35B-A3B. Through the
server, the speed of an answer is the median of three runs after a warm-up, of two for a long one; `basalt-bench`'s speeds are the mean
of its second and third runs. More prompts, other lengths, other power limits and other engines:
[Benchmarks](benchmarks.md). v0.17 against v0.16, measured the same nights: [What's new in v0.17](whats-new/v0.17.md#whats-new-in-v017);
v0.18 against v0.17: [What's new in v0.18](whats-new/v0.18.md#whats-new-in-v018).

A writing speed depends on the text written: a drafter guesses some texts better than others. On one card a release writes
the same text run after run, but v0.16 and v0.14 do not always write the same one: for Qwen3.8-27B and DaisyRose-27B in
conversation and prose, for Qwen3.6-35B-A3B in prose and perhaps in conversation. There the gap between their two rows, up to
15% either way, comes with a change of text, and these runs cannot tell what the engine adds to it. On two cards the text
changes from run to run (see the Flash-Next and Tinfield-1).

<details>
<summary><b>Qwen4-35B-A3B on one V100</b></summary>

The whole model is on one card, its NVFP4 experts decoded as they are read and its n-gram table read from the pack at every
token. Its drafter is the model's own MTP layer, which picks its token from an index of the whole head. Two packs, the same
engine: the official one and its GPTQ version.

| Against BF16 (upstream's suite of 417 conversations) | Mean KLD | Same top-1 token |
|---|---|---|
| The official pack | 0.08923 | 92.85% |
| Its GPTQ version | 0.07022 | 93.68% |

| Writing (`basalt-bench -t conv,struct,prose`, seed 7) | conversation | structured | prose |
|---|---|---|---|
| The official pack, its MTP drafter (the default) | 147 | 186 | 135 |
| The official pack, v0.14, the same nights | 142 | 180 | 131 |
| Its GPTQ version | 145 | 187 | 136 |

| Prompt reading, tokens/s | 4K | 16K | 32K |
|---|---|---|---|
| The official pack | 5,165 | 5,077 | 4,963 |
| The official pack, v0.14, the same nights | 2,945 | 3,197 | 3,165 |
| Its GPTQ version | 5,170 | 5,079 | 4,979 |
| The official pack on two cards (`--gpu 0,1`, which v0.14 refuses) | 4,741 | 5,079 | 4,917 |

| A message through the server, first word | 200 tokens | 400 | 1,500 | 12,000 |
|---|---|---|---|---|
| v0.16 | 0.13 s | 0.18 s | 0.40 s | 2.66 s |
| v0.14, the same nights | 0.29 s | 0.39 s | 0.78 s | 4.13 s |

The official pack with RadixArk's DFlash 2 drafter added, the same engine:

| Writing (`basalt-bench -t conv,struct,prose`, seed 7) | conversation | structured | prose |
|---|---|---|---|
| Its MTP drafter (the default on a V100) | 147 | 186 | 135 |
| `--drafter dflash2` | 151 | 298 | 128 |

| Prompt reading, tokens/s | 4K | 16K | 32K |
|---|---|---|---|
| Its MTP drafter | 5,170 | 5,086 | 4,976 |
| `--drafter dflash2` | 4,815 | 5,023 | 4,960 |

</details>

<details>
<summary><b>Qwen3.6-35B-A3B on one V100</b></summary>

The whole model is on one card (19.3 GiB), its NVFP4 experts and Q8 matrices decoded as they are read; the experts of a
window are read once for all the rows that use them, a prompt's experts run on Volta's tensor cores. Its drafter is the
model's own MTP layer: each draft is a step of a chain that goes on while one more is worth it, and picks its token from an
index of the whole head.

| | Lapilli, 1 × V100 | Basalt's figures on an RTX 5090 |
|---|---|---|
| Mean KLD (upstream's suite of 417 conversations) | 0.01218 | 0.0119 |
| Same top-1 token | 96.79% | 96.82% |

| Writing (`basalt-bench -t conv,struct,prose`, seed 7) | conversation | structured | prose |
|---|---|---|---|
| v0.16, its MTP drafter (the default) | 303 | 496 | 256 |
| v0.14, the same nights | 278 | 497 | 259 |
| Without a drafter (`--spec 0`) | 143 | 139 | 143 |

| Prompt reading, tokens/s | 4K | 16K | 32K |
|---|---|---|---|
| v0.16 | 7,059 | 6,113 | 5,063 |
| v0.14, the same nights | 6,468 | 5,626 | 4,705 |

| A message through the server, first word | 200 tokens | 400 | 1,500 | 12,000 |
|---|---|---|---|---|
| v0.16 | 0.10 s | 0.11 s | 0.25 s | 1.79 s |
| v0.14, the same nights | 0.13 s | 0.15 s | 0.28 s | 1.91 s |

</details>

<details>
<summary><b>Qwen3.8-27B on one V100</b></summary>

A V100 has neither FP4 nor FP8 tensor cores. At load, the pack's NVFP4 planes become ggml's NVFP4 blocks in place and the
FP8 head becomes Q8_0; the products run on the dp4a path and, for prompts and for windows of five rows or more, on Volta's
own tensor cores. A prompt's products read the NVFP4 blocks where they are and turn them into FP16 on their way to the tensor
cores, up to about a thousand tokens at a time; past that, the weights are decoded to FP16 in slices first (exactly), with one
fixed algorithm. Both give a row the same bits, whatever the chunk's size (`BASALT_DENSE_DIRECT=0` turns the first off,
`BASALT_DENSE_HGEMM=0` the second). A window's tensor-core products give
the bits of the dp4a ones. The activations stay in 8 bits on the dp4a path, where Blackwell rounds them to 4.

| | Lapilli, 1 × V100 | Basalt's figures on an RTX 5090 (int8 cache) |
|---|---|---|
| Perplexity (BF16: 6.7411) | 6.8294 | 6.826 |
| Mean KLD | 0.02286 | 0.0259 |
| Same top-1 token | 93.45% | 92.89% |

| Writing (`basalt-bench -t conv,struct,prose`, seed 7) | conversation | structured | prose |
|---|---|---|---|
| v0.16, its two drafters (the default) | 93 | 234 | 72 |
| v0.14, the same nights | 81 | 234 | 74 |
| Without a drafter (`--spec 0`) | 39 | 39 | 39 |

| Prompt reading, tokens/s | 4K | 16K | 32K |
|---|---|---|---|
| v0.16 | 1,351 | 1,232 | 1,102 |
| v0.14, the same nights | 1,281 | 1,182 | 1,073 |

| A message through the server, first word | 200 tokens | 400 | 1,500 | 12,000 |
|---|---|---|---|---|
| v0.16 | 0.27 s | 0.40 s | 1.13 s | 9.24 s |
| v0.14, the same nights | 0.37 s | 0.51 s | 1.18 s | 9.54 s |

</details>

<details>
<summary><b>Inkling 2 Mini on one V100</b></summary>

| | Lapilli, 1 × V100 | Basalt's figures on an RTX 5090 |
|---|---|---|
| Perplexity (BF16: 7.0633) | 7.0727 | 7.0695 |
| Mean KLD | 0.00290 | 0.00305 |
| Same top-1 token | 97.82% | 97.76% |

| Writing (`basalt-bench -t conv,struct,prose`, seed 7) | conversation | structured | prose |
|---|---|---|---|
| v0.16, the pack's DSpark drafter (the default) | 137 | 262 | 118 |
| v0.16, the DFlash 2 drafter | 149 | 259 | 138 |
| v0.14, the same nights (DSpark) | 138 | 265 | 118 |
| v0.14, the same nights (DFlash 2) | 150 | 260 | 138 |
| Without a drafter (`--spec 0`) | 106 | 102 | 106 |

| Prompt reading, tokens/s | 4K | 16K | 32K |
|---|---|---|---|
| v0.16 | 3,038 | 2,707 | 2,448 |
| v0.14, the same nights | 3,005 | 2,693 | 2,439 |

A prompt runs its attention, its experts and its 8-bit projections on Volta's tensor cores, its loop controllers in FP32. On V100 the experts' L2 read-ahead,
made for Blackwell's large L2, is off.

</details>

<details>
<summary><b>DaisyRose-27B on one V100</b></summary>

| | DaisyRose-27B | Qwen3.8-27B, same runs |
|---|---|---|
| Perplexity (its own BF16: 6.7646) | 6.8338 | 6.8294 |
| Mean KLD | 0.02474 | 0.02286 |
| Same top-1 token | 92.24% | 93.45% |
| Writing with the drafter, conversation / structured / prose | 73 / 204 / 60 | 93 / 234 / 72 |
| The same, v0.14, the same nights | 82 / 204 / 59 | 81 / 234 / 74 |
| Prompt reading at 4K / 16K / 32K | 1,360 / 1,236 / 1,101 | 1,351 / 1,232 / 1,102 |
| The same, v0.14, the same nights | 1,282 / 1,183 / 1,066 | 1,281 / 1,182 / 1,073 |

| A message through the server, first word | 200 tokens | 400 | 1,500 | 12,000 |
|---|---|---|---|---|
| v0.16 | 0.27 s | 0.40 s | 1.13 s | 9.18 s |
| v0.14, the same nights | 0.37 s | 0.51 s | 1.19 s | 9.55 s |

</details>

<details>
<summary><b>Gemma 4 26B A4B on one V100</b></summary>

At load, the pack's FP8 matrices become Q8_0 blocks (229 matrices, 2.79 GiB). A window's products read them with `dp4a`, its
NVFP4 experts read each matrix once for all the rows that use it; a prompt's attention, experts and 8-bit products run on
Volta's tensor cores. Measured on one card, with its fp16 cache (the default).

| Writing (`basalt-bench -t conv,struct,prose`, seed 7) | conversation | structured | prose |
|---|---|---|---|
| v0.16, with its drafter (the default) | 221 | 351 | 174 |
| v0.14, the same nights | 221 | 352 | 174 |
| Without a drafter (`--spec 0`) | 114 | 109 | 115 |

| Prompt reading, tokens/s | 4K | 16K | 32K |
|---|---|---|---|
| v0.16 | 4,596 | 3,880 | 3,202 |
| v0.14, the same nights | 4,592 | 3,874 | 3,192 |


Against its BF16 on upstream's conversation suite (417 conversations, `--quality`): KLD 0.03057 ± 0.0015, same top-1 token
96.17% (v0.14: 0.03057, 96.17%; Basalt on an RTX 5090: 0.0293, 96.25%). Its window products are checked on a V100 against
double precision (`q8_cols_window_test`), each row of a window of 64 giving the same bits as alone.

</details>

<details>
<summary><b>DeepSeek-V4.1-Flash Coder on two V100s</b></summary>

Writing, greedy, through the server (the median of three runs after a warm-up): 96 tokens/s on code (a complete Python
class, 512 tokens), 64 on prose (256 tokens), with the DSpark drafter, both about the same as v0.14, the same
nights. Its experts move as a conversation goes, and its text and its speed with them, from one run to the next. Over twelve texts written one at a time against v0.14: +10.2%.

| Prompt reading through the server | 330 tokens | 1,500 | 5,700 |
|---|---|---|---|
| v0.18 | 1.1 s | 2.8 s | 7.1 s |
| v0.17, the same days | 2.4 s | 4.9 s | 9.7 s |
| v0.16 | 2.3 s | 4.8 s | 9.4 s |
| v0.14, the same nights | 2.4 s | 6.1 s | 12.3 s |

There is no BF16 reference for this pack. Against the one of the full DeepSeek-V4.1-Flash (384 experts, Basalt's
`dsv41-bf16-base.kld`, base PPL 2.7314), it scores PPL 5.4274, KLD 0.85421 and the same top-1 token 70.37% over the 100
chunks of wikitext-2 (v0.12: 5.4213, 0.85408 and 70.29%). These figures measure what half of the experts removed and IQ2_XXS
cost together on prose, not the pack's own error: the pack is made for code.

This model keeps a faster V100 layout for its Q5_K products, on by default for it alone: with it a row's bits depend on
the width of its window, but its text already depends on where its experts live (on a card or in RAM), run to run.
`BASALT_MULTI_V70=0` turns it off.

</details>

<details>
<summary><b>Qwen3.8-Flash-Next and Tinfield-1 on two V100s</b></summary>

| | Flash-Next | Tinfield-1 | Basalt's published figures for the Flash-Next pack (RTX 5090) |
|---|---|---|---|
| Perplexity (the Flash-Next's BF16: 3.2733) | 3.3234 | 3.2170 | 3.321 |
| Mean KLD, against the Flash-Next's BF16 | 0.04945 | 0.04867 | 0.0496 |
| Same top-1 token | 92.75% | 92.82% | 92.63% |

v0.14, run again the same night with the same command: KLD 0.04963 and 0.04923, the same top-1 token 92.68% and 92.68%.

| Tokens/s | Flash-Next, v0.16 | v0.14, the same nights | Tinfield-1, v0.16 | v0.14, the same nights |
|---|---|---|---|---|
| Writing, short answer (256 tokens, temperature 0) | 103 | 102 | 103 | 97 |
| Writing, long answer with reasoning (1,500 tokens) | 145 | 135 | 147 | 138 |
| Writing, conversation / structured / prose (`basalt-bench`) | 102 / 200 / 95 | 95 / 185 / 91 | 102 / 199 / 93 | 95 / 186 / 90 |
| Prompt reading at 4K / 16K / 32K | 2,980 / 3,524 / 3,432 | 1,262 / 1,548 / 1,575 | 2,993 / 3,529 / 3,437 | 1,258 / 1,547 / 1,571 |

| A message through the server, first word | 200 tokens | 400 | 1,500 | 12,000 |
|---|---|---|---|---|
| v0.16 | 0.22 s | 0.32 s | 0.69 s | 3.57 s |
| v0.14, the same nights | 0.48 s | 0.70 s | 1.40 s | 7.75 s |

A single prompt says little on two cards: there the text itself changes from one run to the next, even at temperature 0, with
the place of the experts, and the speed with it. Between two runs of one release, the same night: up to 7% on the short and the
long answer, 10% in conversation, 6% in prose; structured output keeps its length, and its speed within 2%. Over twelve texts written one at a time
against v0.14: Tinfield-1 +17.4%, the Flash-Next +19.2%.

</details>

<details>
<summary><b>Hy4-flash on two V100s</b></summary>

| | Lapilli, 2 × V100 | Basalt's figures (RTX 5090 and RTX 5060 Ti) |
|---|---|---|
| Mean KLD | 0.21097 | 0.201 |
| Same top-1 token | 86.20% | 86.09% |

v0.14, run again the same night with the same command and the same reserve: KLD 0.20848, the same top-1 token 86.20%.

NVFP4 costs this model more than the others, on Blackwell as here. Writing: 81 tokens/s on a long answer with reasoning
(1,500 tokens), 90 on code (a complete Python class, 512 tokens), about the same as v0.14, the same nights (its text changes
from one run to the next, and its speed with it); prompt reading 502 tokens/s at 4K, 844 at 16K (502 and 800
with v0.14). Over twelve texts written one at a time: about the same speed as v0.14. Its first card keeps 141 of the 512 experts of each layer: its reserve is 856 MiB. Its prompt attention (MLA) runs on Volta's
tensor cores (WMMA); the second card's expert rows are summed for each token in FP16 before they cross the bus.

</details>

On one V100, 184 of the 229 GPU parity tests pass and 45 are skipped: they test paths a V100 does not take and say so
(Blackwell's and Hopper's kernels: FP8, FP4, TMA, block-scaled tensor cores; thread-block clusters; int8 tensor cores; a
fused read the V100 does not run; the caches it refuses), or want a model pack or a second card the run did not give them,
or the driver's virtual memory management. 0 fail (10 in v0.14). Those ten were fingerprints recorded on Blackwell, whose
bits add in another order on Volta (the V100's own fingerprints are now kept beside them), tolerances of upstream's tighter
than the V100 paths, and a test of the GDN mixer split between two cards that wrote the whole layer and its halves into the
same buffer (the split itself was right). Upstream's check that a prompt's products give the same bits at every chunk width (`prefill_width_test`),
which a V100 failed on one shape of four, passes with the setting it asks for, `--exp prefill_narrow=2`. By default, for
speed, the shapes cuBLAS has no such algorithm for (640 × 2560 and smaller) keep those bits up to 1,024 rows a chunk only. For the models of one card, every row of a product gives the
same bits whatever the width of its window, so a drafter changes the speed, never the answer. On two cards the experts are not
placed the same way with and without the drafter, so the answer can change, in v0.16 as in v0.17 (measured on the Flash-Next and
Tinfield-1). With the experts held in the same places on both cards, from the start and without moves, the drafter does not
change the answer: the same text and the same probabilities, token by token (measured on v0.16 and v0.17 with `--spec 2`). By
default the experts also move as the model writes; `--adapt-fixed` makes those moves the same from one run to the next, for the
same requests in the same order. The same goes for one card when its experts do not all fit on it, as with the Qwen4 at a 1M
context (three quarters of them in RAM): an answer can then change from one run to the next, even with the same seed, unless
**Same text every time** is on (About, **Engine settings**), or the model's line in the config file sets `"adapt-fixed": true`.

**Continued conversations** (measured with v0.8 and v0.9). By default a conversation continued from the cache reads only its
new tokens, the fastest: its answer can differ in the last bits from the same conversation read from its start (a different
cut of the prompt into chunks rounds differently), and each way gives the same answer when replayed. Measured on the second
turn of an 8,000 to 9,300-token conversation: it differs from the 5th token for the DeepSeek Coder, the 23rd for the
Flash-Next, the 25th for Tinfield-1, the 31st for Inkling 2 Mini, the 33rd for the 27B and the 44th for Gemma 4; Hy4-flash
and DaisyRose-27B wrote the same words with other bits. With `--exact-resume`, Gemma 4, the 27B, DaisyRose-27B and Inkling 2
Mini (on one card) cut a prompt in chunks of a fixed size counted from its start and the server keeps each turn's checkpoint
on that grid: a continued conversation then gives the same answer, bit for bit, as the same conversation read from the start
(measured), at a cost: each turn reads again up to one chunk (measured after about 9,000 tokens: 1.3 s for Gemma 4, 1.2 s
for the 27B and DaisyRose-27B, 0.5 s for Inkling), and Inkling reads a 10,000-token prompt 1.2 % slower. The flag changes
nothing for the DeepSeek Coder, Hy4-flash, the Flash-Next and Tinfield-1, and the server says so at start: they keep their
most used experts on the cards and compute the others on the CPU or the second card, and that placement follows the
conversation; the CPU rounds differently from the cards. Frozen, that placement would cost them 13 to 43 % of their writing
speed depending on the model and the task (measured: the Flash-Next -27 % on a long answer, Tinfield-1 -28 %, the DeepSeek
Coder and Hy4-flash -43 % on structured output), so they keep it. Qwen4-35B-A3B and Mistral 5 Nano have no such
grid either: the flag changes nothing for them. Qwen3.6-35B-A3B has it, but we have not measured it.

**Requests that start alike** (`--max-running`). When several requests held at the same time begin with the same 2,048
tokens or more, one reads them, the others copy them, and each text is cut where it leaves the other. An answer can then
differ in the last bits from that of the same request alone, for the reason above. With `--exact-resume`, the models
that have the grid keep the cuts of a request alone, and so its answer; what the texts share past the last of those cuts
is then read again (from the code, not measured).

Since v0.11, a turn's checkpoint goes before the start of the answer when the model's template writes that start another way
once the answer is over (Qwen3.6-35B-A3B leaves the thinking of the earlier answers out of the history, Gemma 4 the empty
thinking channel): before, those two read the whole conversation again at every turn
([measured](benchmarks.md#long-conversations)). In an agent's loop, the checkpoints of its steps leave the cache before
the checkpoint of the user's own turn.
