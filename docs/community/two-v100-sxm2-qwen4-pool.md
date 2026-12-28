# Two V100 SXM2 on Linux: Qwen4-35B-A3B against 1Cat-vLLM

Reported by **SabaTech-dev** in [issue #35](https://github.com/chris83-dev/lapilli-v100/issues/35), December 16, 2026, with
v0.14 built from source. Qwen4-35B-A3B runs on one V100, then on two with one engine per card (`--gpu-mode pool`), against
the engine they have in production, 1Cat-vLLM 1.6.1, which spreads the model over both cards (tensor parallel 2). One harness
measured all three on the same day. The figures below are as reported.

## The machine

| | |
|---|---|
| GPU | 2 x Tesla V100 SXM2 32 GB on PCIe (no NVLink), power limit 200 W, SM clock locked at 1,275 MHz |
| CPU | one without AVX-512 |
| Memory | 61 GB |
| CUDA Toolkit | 12.9 (a build with 12.8 gives the same greedy output, byte for byte) |
| Version | v0.14 (`5e0c719`, the `v0.14.0-v100.1` release); the report names it 0.6.2, the version of Basalt it is built on |
| Model | Qwen4-35B-A3B NVFP4, a pack from `RadixArk/Qwen4-35B-A3B-NVFP4`, with its MTP drafter and `--kv int8` |
| Slots | 64, each with up to 256K of context (1Cat-vLLM: 128K) |

## One answer, then six at once

Both servers were asked not to think. One answer: greedy, 256 tokens, four runs.

| | 1Cat-vLLM, two cards | Lapilli, one card | Lapilli, two cards (`pool`) |
|---|--:|--:|--:|
| One answer, tokens/s | 113.6 | 139.0 | 140.9 |
| One answer after 24K of context, tokens/s | 116.2 | 149.2 | 145.1 |
| Six at once, all together, tokens/s | 266.8 | 208.2 | 330.6 |
| Six at once, the slowest, tokens/s | 42.9 | 34.3 | 53.2 |
| Six at once, the longest wait for a first token | 1.22 s | 1.40 s | 0.73 s |
| Reading 3.1K, tokens/s | 4,278 | 2,748 | 2,744 |
| Reading 8.2K, tokens/s | 4,438 | 3,170 | 3,193 |
| Reading 24K, tokens/s | 4,510 | 3,292 | 3,291 |
| Ready after | 331 s | 167 s | 142 s |
| Wrong answers out of 40 | 0 | 1 | 1 |

After 24K of context, each figure is the mean of two runs. On one card they gave 159.4 and 138.9 tokens/s: the report takes that
row as plus or minus 10%.

In a pool, one prompt is read by one card: that is where 1Cat-vLLM, which reads it on both, is ahead. v0.16 has since made
that reading faster ([What's new in v0.16](../whats-new/v0.16.md#whats-new-in-v016)); these figures are v0.14's.

## More answers at once

All together, tokens/s:

| Answers | 1Cat-vLLM, two cards | Lapilli, one card | Lapilli, two cards (`pool`) |
|--:|--:|--:|--:|
| 1 | 121 | 125 | 134 |
| 2 | 176 | 133 | 162 |
| 4 | 233 | 195 | 301 |
| 6 | 273 | 211 | 350 |
| 8 | 300 | 246 | 379 |

## Two notes for a pool

- With `--ple-io ram`, each engine of a pool copied the model's n-gram table into RAM, 20.3 GiB each: too much for this machine.
  On one card, the default (`direct`) was as fast. Since v0.17 the engines of a pool share one copy, a change of Basalt 0.8.0 that
  we have not run ourselves.
- Locking that table needs a higher limit than a service has by default: `LimitMEMLOCK=infinity` in its unit.

## The report

The full report is in [issue #35](https://github.com/chris83-dev/lapilli-v100/issues/35). Thank you, SabaTech-dev.
