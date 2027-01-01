# Six V100 in an IBM POWER9 server: DeepSeek-V4.1-Flash, on a community port

Reported by **penink-WH** in [issue #55](https://github.com/chris83-dev/lapilli-v100/issues/55), December 28 to 31, 2026. Lapilli is
written for x86-64 processors; penink-WH ported it to POWER9 (ppc64le) and runs the full DeepSeek-V4.1-Flash on six cards of 16 GB. The
port is theirs, in its own repository, under the MIT license:
[penink-WH/lapilli-ppc64le-power9](https://github.com/penink-WH/lapilli-ppc64le-power9). The figures below are as reported.

## The machine

| | |
|---|---|
| Computer | IBM Power System AC922, POWER9, two processor nodes |
| GPU | 6 x Tesla V100-SXM2 **16 GB**, one main card and five peers (`--gpu-mode peer`) |
| Software | CUDA 12.4, the last toolkit for this processor, and GCC 13.3 |
| Version | v0.18 (`v0.18.0-v100.1`) with [their patch](https://github.com/penink-WH/lapilli-ppc64le-power9/blob/main/patches/lapilli-v018-ppc64le.patch) |
| Model | Unsloth's DeepSeek-V4.1-Flash 1214 `UD-IQ1_M`, its DSpark drafter in Q8_0, 241.7 GiB once converted |

The patch adds the build for this processor, its vector kernels for the experts that the CPU computes, and a sixth card: DeepSeek takes five of them
otherwise.

## The speed

The GPURanked bench (natural-v1), temperature 0, low effort, replies of 256 tokens, the median of three runs, each shown:

| v0.18 | One request, tokens/s | 4 / 8 requests | Reading 8K / 32K | Right answers |
|---|--:|--:|--:|--:|
| No option | 56.3 (55.6 / 56.3 / 58.9) | 32.7 / 34.0 | 857 / 1,075 | 19 of 20 |
| `--peer-reserve-mib 128 --kv fp16 --exp dspark_moe_grouped=1` | **60.8** (59.0 / 62.1 / 60.8) | 35.0 / 36.2 | 882 / 1,105 | 19 of 20 |
| the same with `--route-prior 0.1 --route-tail-skip 3` | 69.8 (69.8 / 64.2 / 70.1) | 36.2 / 37.7 | 882 / 1,103 | 20 of 20 |

The options of the second line change neither the experts a token takes nor the values it gets. Those of the third do: `--route-prior` prefers
experts that are already on a card, and `--route-tail-skip` leaves out the last ones of a token ([what they cost in precision](../precision/deepseek41.md)).
v0.17 wrote 52.9 tokens/s there and read 867 and 1,093. The question missed twice gives "service relay" where the bench expects "relay".

In real sessions with an agent, 72,000 to 75,000 tokens of context, on a server that has been running for a while: 81.7, 90.1 and 87.6 tokens/s, with the
options of the third line.

## To know on such a machine

- **The placement of the memory comes first.** `numactl --interleave=0,8 --cpunodebind=0,8` took v0.17 from 40 to 55 tokens/s on a
  conversation, and from 267 to 571 tokens/s for a prompt of 4,096 tokens.
- Direct copies between the cards (NVLink) passed a check on all 30 ordered pairs, and gained nothing: DeepSeek's cards exchange through the RAM.
- The prompt changes of v0.18 bring nothing there. One serves cards under Windows, the other a narrow PCIe link.
- Their report also lists what did not help: [the report and the raw results](https://github.com/penink-WH/lapilli-ppc64le-power9).

Thank you, penink-WH.

Back to the [README](../../README.md).
