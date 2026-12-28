# One V100 PCIe on Linux: Qwen4-35B-A3B from two drives

Reported by **SingingFrog7** in [issue #14](https://github.com/chris83-dev/lapilli-v100/issues/14), December 10, 2026, with
v0.12. Qwen4-35B-A3B NVFP4-GPTQ runs on one V100 PCIe 32 GB, from one NVMe drive, then from a faster one, with the card at
180 W, then at 250 W. The figures below are as reported.

## The machine

| | |
|---|---|
| GPU | Tesla V100 PCIe 32 GB (board PG500-216) on PCIe x16, 1,380 MHz, memory at 1,107 MHz |
| CPU | 2 x Xeon E5-2697A v4 (no AVX-512) |
| Memory | 192 GB of DDR4 in four channels |
| Version | v0.12 (`c9618b442`) |
| Model | Qwen4-35B-A3B NVFP4-GPTQ: 19.7 GiB of weights, 19.2 of them on the card |
| Settings | `--kv int8 --max-context 262144` |

## One prompt, read five ways

A real prompt of 23,719 tokens, sent to the server:

| The n-gram table is read from | Power limit | Reading, tokens/s |
|---|--:|--:|
| the first NVMe drive | 180 W | 1,392 |
| a faster NVMe drive | 180 W | 2,862 |
| RAM (`--ple-io ram`) | 180 W | 2,666 |
| RAM (`--ple-io ram`) | 250 W | 3,018 |
| the faster NVMe drive | 250 W | 3,044 |

The Qwen4 reads rows of that table from its pack at every token. Under Linux they come straight from the drive, so a slow one
holds the card back ([Requirements](../../README.md#requirements)).

`basalt-bench` does not show it, because its filler text needs few different rows. At 4K / 16K / 32K it read 2,498 / 2,821 /
2,692 tokens/s from the first drive and 2,502 / 2,771 / 2,668 from the faster one (the last of three runs, 180 W).

## Writing

117.8 tokens/s over an answer of 19,497 tokens, with 69% of the drafts accepted (the first drive, 180 W).

One V100 **16 GB** in the same machine read the same prompt at 2,911 tokens/s and wrote its answer at 99.0.

The report also gives another engine, ninfer-volta, on the 32 GB card at 180 W and from the first drive: 3,600 tokens/s for the
same prompt, about 145 in writing.

v0.16 has since made the Qwen4 read 1.6 to 2.3 times as fast on one V100, measured on ours
([What's new in v0.16](../whats-new/v0.16.md#whats-new-in-v016)). The figures above are v0.12's.

## The report

The full report is in [issue #14](https://github.com/chris83-dev/lapilli-v100/issues/14). Thank you, SingingFrog7.
