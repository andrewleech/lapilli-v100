# Three V100 SXM2 on Linux: the Flash-Next split over the cards

Reported by **BumBee-dev** in [issue #13](https://github.com/chris83-dev/lapilli-v100/issues/13), December 9, 2026, with
v0.11. A variant of Qwen3.8-Flash-Next runs on three V100s, its layers split over them (`--gpu-mode split`), with a context
of a million tokens, and beside it another engine, with the same weights on the same cards. The figures below are as
reported.

## The machine

| | |
|---|---|
| GPU | 3 x Tesla V100 SXM2 32 GB |
| Memory | 192 GB |
| System | Ubuntu 26.04, driver 580.178.04 |
| Version | v0.11 (`e684ba17`) |
| Model | a variant of Qwen3.8-Flash-Next (`Uncensored`) at `IQ4_XS`, a pack of 94.5 GiB made by the converter |
| Settings | `--gpu-mode split`, `--kv int8`, `--max-context 1048576` with YaRN, `--spec 8`, `--ple-io ram`, one answer at a time |

The server loaded 88.6 GiB in 231 s: 21.5, 21.6 and 23.4 GiB on the three cards, 22.1 GiB in RAM. Every expert is on a card.

## Reading a prompt

One request at a time, temperature 0, a new text each time, so that nothing comes from the prompt cache:

| Prompt tokens | Lapilli, tokens/s | First token | The other engine, tokens/s | First token |
|--:|--:|--:|--:|--:|
| 6,806 | 1,327 | 5.1 s | 2,015 | 3.4 s |
| 27,111 | 1,440 | 18.8 s | 2,929 | 9.3 s |
| 91,382 | 2,352 | 38.9 s | 3,546 | 25.8 s |

The report asked why. Since v0.16, a prompt is cut so that no card waits for the others. With Qwen4-35B-A3B on our two
V100s, cards in line read prompts 1.7 to 2.1 times as fast, 1.7 at 26,000 tokens
([What's new in v0.16](../whats-new/v0.16.md#whats-new-in-v016)). We have not measured the Flash-Next in line, nor three cards.
The figures above are v0.11's.

## Writing

135.4 tokens/s overall: 84.6 in prose, 143.4 in Python, 178.2 in JSON. The model accepts 62%, 77% and 88% of its drafts. That
is about 20% faster than the other engine.

## Two more measurements

- `--kv k8v4`, a smaller cache, was slower than `int8`: 27,111 tokens read at 1,309 tokens/s instead of 1,453, writing at 75.6
  instead of 94.0.
- An image of 1,568 x 1,568 pixels took 7.1 s with the image encoder on a card (`--vision 0`), 94 s with the encoder on the CPU.

## The report

The full report is in [issue #13](https://github.com/chris83-dev/lapilli-v100/issues/13). Thank you, BumBee-dev.
