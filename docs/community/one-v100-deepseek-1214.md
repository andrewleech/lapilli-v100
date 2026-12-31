# One V100 PCIe on Linux: the full DeepSeek-V4.1-Flash, and Mistral 5 Nano

Reported by **nebod99** on Reddit, December 29 and 30, 2026, with v0.18. It is the first report of DeepSeek-V4.1-Flash with its 384
experts a layer on a single V100: the machine Lapilli is developed on has 96 GB of RAM, too little for them, and runs the Coder,
which keeps 192. The figures below are as reported.

## The machine

| | |
|---|---|
| GPU | 1 x Tesla V100 PCIe 32 GB |
| Computer | HP Z4 G4, Intel Core i9-10940X, 192 GB of DDR4, NVMe drives in RAID |
| System | Linux, in a Docker container |
| Version | v0.18, unmodified |
| Model | DeepSeek-V4.1-Flash 1214, [dbirks' GSQ-RCO `IQ2_XXS` pack](https://huggingface.co/dbirks/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Basalt) (revision `44ec7559`, 258.6 GB), its DSpark drafter included |

## The speed

One request at a time, temperature 1.0, thinking on at its highest effort, fp16 KV, image input off. **One run for each context
size.**

| | 128K of context | 32K of context |
|---|--:|--:|
| Writing after a short prompt, tokens/s | 38.81 | 38.50 |
| Writing after a 7K prompt, tokens/s | 34.79 | 35.56 |
| Reading the 7K prompt, tokens/s | 475.9 | 478.1 |
| Drafts kept | 67.5% | 66.8% |
| Experts found on the card, after the 7K prompt | 83.9% | 84.8% |

A smaller context gained next to nothing.

## Where the model sits

With 128K of context:

- Every expert is in RAM: 123.0 GiB, loaded in 147 seconds. 137 GiB of RAM are in use and 51 GiB stay available.
- The card holds copies of 2,720 experts, 68 a layer. It has 1,144 MiB free after loading.
- After a short prompt, 87.5% of the experts looked up are on the card; after the 7K prompt, 83.9%. There, the card also reads 6.4%
  of the experts it needs over PCIe, and the processor computes the others.
- The Engram table stays on the drives: 1.9 seconds of reads for the 7K prompt, of which the card waited 1 ms.

## The command

```sh
/opt/basalt/bin/basalt serve \
  /model/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS.basalt \
  --alias deepseek-v41-1214-iq2xxs \
  --max-context 131072 \
  --gpu 0 \
  --vision off \
  --host 0.0.0.0 \
  --port 8080 \
  --health-loading 503 \
  --no-update-check \
  --kv fp16 \
  --max-running 1
```

`--max-context 32768` for the second column. `--host 0.0.0.0` lets the server out of its container; outside one, leave it out, or
add `--api-key`.

Not tested: several requests at once, images, the quality of the answers. A second card, a V100S 32 GB, is to come.

## Mistral 5 Nano on the same card

The official pack, v0.18, Debian and Docker (CUDA 12.6), the card held at 180 W, 128K of context, FP8 K/V, one slot. Replies of 1,024
tokens, three runs:

| | after a message of 78 tokens | after one of 7,155 |
|---|--:|--:|
| Writing, thinking off, tokens/s | 129.1 | 128.6 |
| Writing, thinking at its highest effort, tokens/s | 130.4 | 132.3 |
| First word | 0.2 s | 12 s |

The card holds copies of the experts used most, and 96% of those looked up are there; 47.7 GiB of them are in RAM. The drafts are kept 49% of
the time. It also starts with 512K of context.

The 12 seconds are the reading: about 600 tokens/s. v0.18 read a prompt 16 tokens at a time on a single V100 with experts in RAM. Later versions
read it in large pieces: [Mistral 5 Nano](../models/mistral5.md).

Thank you, nebod99.

Back to the [README](../../README.md).
