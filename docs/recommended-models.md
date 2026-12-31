# Recommended models

[Lapilli](../README.md) · [Français](recommended-models.fr.md)

The packs every figure of the [README](../README.md#the-models) was measured with, and where to download them. Each pack has its own license on its Hugging
Face page. The `hf` command below is Hugging Face's own tool; where it is not installed, write
`uv tool run --from huggingface-hub hf` in place of `hf`.

The context length, the image input and the settings that only some models have are set in the page (About, **Engine
settings**) and kept for each model file: without a choice, 65,536 tokens and images on when the pack carries a vision
encoder. The commands below leave them to the page; `--max-context N` or `--vision` on the command line override it. Several
packs can share one server: list them in a config file and switch between them in the page (About, **Models**), as in
[docs/configuration/models.md](configuration/models.md#on-two-v100s). About, **Models**, also downloads the packs below
that the server does not have, builds those that have no ready pack, and adds them to its list without a restart: see
[Downloading models from the page](configuration/models.md#downloading-models-from-the-page).

<p align="center"><img src="img/lapilli-downloads.png" alt="The Models section of the About window: the model this server has, and the ones it can download, each with its size and the V100s it was measured on" width="600"></p>

## Qwen4-35B-A3B, on one V100

Qwen's mixture of experts of 35 billion parameters, 3 billion active: 40 layers (30 Gated DeltaNet, 10 attention layers with
an indexer), 256 experts of which 8 are chosen for each token and a shared one beside them, thinking and tools, image input,
and the model's own MTP drafter in the pack. Its n-gram table stays on the disk and is read at every token: keep the pack on
an NVMe drive.

Two packs of the same model. Take the second one, or the first if you want nothing to be built:

- **Qwen4-35B-A3B**: the pack as Basalt published it. Nothing to build.
- **Qwen4-35B-A3B, GPTQ 1207**: the same pack with the experts of Basalt's newer pack, calibrated by GPTQ, and the newer
  drafter Qwen published on 7 December 2026. Its answers are closer to the full-precision model's: over 417 conversations, a
  divergence (KLD) of 0.0702 against 0.0892, and the same first token as the full model 93.7% of the time against 92.9%. The
  drafter changes no answer, only how fast it is written. About, **Models**, builds it from the first pack and about 18 GB of
  two newer ones.

If you have **Qwen4-35B-A3B, GPTQ**, the pack of Lapilli v0.12 to v0.18, it runs as before, under the same name. About,
**Models**, makes the new one from it with 0.3 GB to download; you can then remove the older one there.

About, **Models**, also builds **Qwen4-35B-A3B, DFlash 2**, the same pack with RadixArk's DFlash 2 block drafter added, and starts it with that drafter:
JSON is written much faster, prose a little slower ([What's new in v0.16](whats-new/v0.16.md#whats-new-in-v016)).

Basalt's newest pack for this model (revision `1b307022` and later) also changes its other weights to formats this release
does not read (int8 dense layers and head, FP8 hyper-connections): use the revisions below.

- **Pack**: `Qwen4-35B-A3B-NVFP4.basalt`, 45.4 GB: the official Basalt pack, revision `48ac2749`. Its figures here were measured
  with its first upload (`c0bba5d2`): the same weights; only the license text embedded in its metadata differs.
- **Download**: [jesdga/Qwen4-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) (revision `48ac2749`) ·
  [direct
  link](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/resolve/48ac27498ea36dbcc56db55fe96eba6b4b05626a/Qwen4-35B-A3B-NVFP4.basalt)
- **Needs**: one V100 32 GB, the pack on an NVMe drive

```bat
hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --revision 48ac27498ea36dbcc56db55fe96eba6b4b05626a --local-dir models
bin\basalt.exe serve models\Qwen4-35B-A3B-NVFP4.basalt --gpu 0 --port 8080
```

**The GPTQ 1207 pack by hand**: the converter takes every section of the first pack, the `experts` section of Basalt's newer
one (the same size and layout) and the drafter of a third pack, and notes in the pack's metadata where they come from. The
page downloads only the parts it needs (18.4 GB). By hand, take the whole newer pack (34.4 GB) and the
[three parts of the drafter](mtp-graft.md#the-drafter-of-7-december-2026) (0.3 GB, into `checkpoints\mtp1207`); the file is the
same:

```bat
hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --revision 1b3070221a6b6d8fd40a591049c0db298378ed5f --local-dir checkpoints\qwen4-gptq
.venv\Scripts\python tools\convert\convert.py --sections-from models\Qwen4-35B-A3B-NVFP4.basalt --experts-from checkpoints\qwen4-gptq\Qwen4-35B-A3B-NVFP4.basalt --mtp-from checkpoints\mtp1207 --out models\Qwen4-35B-A3B-NVFP4-GPTQ-1207.basalt
bin\basalt.exe serve models\Qwen4-35B-A3B-NVFP4-GPTQ-1207.basalt --gpu 0 --port 8080
```

The finished pack is 45,373,385,163 bytes (SHA-256 `0b6e2b41…`), the one About, **Models**, builds. From the GPTQ pack of v0.12
to v0.18, `--sections-from models\Qwen4-35B-A3B-NVFP4-GPTQ.basalt --mtp-from checkpoints\mtp1207` gives the same file.

**How close to the full model**: two full-precision references (vLLM and transformers, BF16) agree with each other within a
KLD of 0.023. To tell the engine from the pack, the reference was also run with the weights read from the pack: the rounding
of the weights alone costs 0.072, and the engine adds nothing measurable to it (+0.0001 ± 0.0009). With equal weights, the
V100 engine is 0.016 from the full computation, closer than vLLM. Better answers need better weights: hence the GPTQ pack.

## Qwen3.6-35B-A3B, on one V100

A mixture of experts of 35 billion parameters, 3 billion active: 40 layers (30 Gated DeltaNet, 10 gated attention), 256
experts of which 8 are chosen for each token and a shared one beside them, thinking and tools, image input, a context of up
to 262,144 tokens, and the model's own MTP drafter in the pack.

- **Pack**: `Qwen3.6-35B-A3B-NVFP4.basalt`, 22.6 GB: the official Basalt pack
- **Download**: [jesdga/Qwen3.6-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) (revision `6db0622a`)
  · [direct
  link](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt/resolve/6db0622af0e2027f6537c9e5d48ee537d429d63c/Qwen3.6-35B-A3B-NVFP4.basalt)
- **Needs**: one V100 32 GB

```bat
hf download jesdga/Qwen3.6-35B-A3B-Basalt Qwen3.6-35B-A3B-NVFP4.basalt --revision 6db0622af0e2027f6537c9e5d48ee537d429d63c --local-dir models
bin\basalt.exe serve models\Qwen3.6-35B-A3B-NVFP4.basalt --gpu 0 --kv int8 --port 8080
```

**Continued conversations**: a turn continued from the cache reads the reply before it and its new message. The model's own
template leaves the thinking of the earlier answers out of the history, so those tokens are never kept.

## Qwen3.8-27B, on one V100

A dense model of 27 billion parameters: 64 layers (48 Gated DeltaNet, 16 gated attention), thinking and tools, a context of
up to 262,144 tokens, and two drafters in the pack that write several tokens at a time: the DFlash 2 block drafter and the
model's own MTP layer. The engine drafts with the one that keeps more tokens on the text at hand.

- **Pack**: `Qwen3.8-27B-QUASAR-NVFP4.basalt`, 21.1 GB: the official Basalt pack (NVFP4 weights, from QUASAR's checkpoint)
- **Download**: [jesdga/Qwen3.8-27B-Basalt](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) · [direct
  link](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt/resolve/main/Qwen3.8-27B-QUASAR-NVFP4.basalt)
- **Needs**: one V100 32 GB

```bat
hf download jesdga/Qwen3.8-27B-Basalt Qwen3.8-27B-QUASAR-NVFP4.basalt --local-dir models
bin\basalt.exe serve models\Qwen3.8-27B-QUASAR-NVFP4.basalt --gpu 0 --kv int8 --port 8080
```

**Continued conversations**: a turn continued from the cache reads only its new tokens (1.6 s for a turn after 9,038 tokens,
measured with v0.9; 2.7 s in v0.8); its answer can differ in the last bits from the same conversation read from the start.
With `--exact-resume`, the server keeps each turn's checkpoint where a read from the start cuts a chunk (every 4,096 tokens,
on one card): the same answer, bit for bit (measured), for up to 4,095 tokens read again (1.2 s more in the measured case).

## Inkling 2 Mini, on one V100

Thinking Machines Lab's mixture of experts: 26.2 billion parameters, 3.4 billion active (128 experts, 8 chosen for each
token), its 12 middle layers run three times for each token, image input, a context of up to 1,048,576 tokens, and a DSpark
drafter in the pack. Basalt's drafter for it is written for Blackwell; Lapilli gives it a V100 path, on by default, with the
same text as without it.

- **Pack**: `Inkling-2-Mini-NVFP4-DQ8.basalt`, 19.7 GB, the official pack at revision `3d27b47c`: the routed experts of its
  last four layers, MXFP8 in the release, hold the same values in Q8_0, which a V100 runs on its dp4a path. The newer `MX8`
  pack keeps them in MXFP8, which Lapilli does not compute for this model: it is refused at start.
- **Download**:
  [jesdga/Inkling-2-Mini-Basalt](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt/tree/3d27b47c40f290ecfbf3ae70265bddb65c2635c1)
  · [direct
  link](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt/resolve/3d27b47c40f290ecfbf3ae70265bddb65c2635c1/Inkling-2-Mini-NVFP4-DQ8.basalt)
- **Needs**: one V100 32 GB

```bat
hf download jesdga/Inkling-2-Mini-Basalt Inkling-2-Mini-NVFP4-DQ8.basalt --revision 3d27b47c40f290ecfbf3ae70265bddb65c2635c1 --local-dir models
bin\basalt.exe serve models\Inkling-2-Mini-NVFP4-DQ8.basalt --gpu 0 --vram-reserve-mib 700 --port 8080
```

**The DFlash 2 drafter**: [incoai's block drafter](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) for Inkling, added
to the pack above in a few seconds, in the page (About, **Models**, *Inkling 2 Mini, DFlash 2*) or by hand
([how](configuration/models.md#downloading-models-from-the-page)). The same text: with v0.16, 149 / 259 / 138 tokens/s
(conversation / structured / prose) against 137 / 262 / 118 with DSpark.

**Continued conversations**: a turn continued from the cache reads only its new tokens; its answer can go on differently
from the same conversation read from the start (from the 31st token in the case measured with v0.9). With `--exact-resume`
(on one card), Inkling reads a prompt in fixed chunks of 4,096 tokens counted from its start and the server keeps each
turn's checkpoint on them: the same answer, bit for bit (measured), for about 0.5 s more a turn, and a 10,000-token prompt
read 1.2 % slower.

## DaisyRose-27B, a fine-tune of the 27B, on one V100

RadixArk's [DaisyRose-27B](https://huggingface.co/RadixArk/DaisyRose-27B) is the Qwen3.8-27B trained further by reinforcement
learning (Apache 2.0), better than its base on agent tasks according to its authors. It has the 27B's architecture and
tokenizer, so Basalt's converter builds its pack from RadixArk's NVFP4 checkpoint, with the 27B's DFlash 2 drafter, in about
two minutes. A V100 has no FP8: its FP8 attention and Gated DeltaNet weights become Q8_0 at load, so it takes 2.8 GiB more on
the card than the 27B and reads 17% more bytes for each token.

- **Checkpoint**: [RadixArk/DaisyRose-27B-NVFP4](https://huggingface.co/RadixArk/DaisyRose-27B-NVFP4) (revision `d7a48599`,
  6 files)
- **Drafter**: [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) (revision `50307d4c`)
- **Needs**: one V100 32 GB

```bat
hf download RadixArk/DaisyRose-27B-NVFP4 --revision d7a485994f1cc0c756efb9f157a9842b2df703fc --local-dir checkpoints\daisyrose-nvfp4
hf download z-lab/Qwen3.8-27B-DFlash2 --revision 50307d4c4cde6860d4eee73e2547cd786fe8e8a4 --local-dir checkpoints\dflash2
.venv\Scripts\python tools\convert\convert.py --checkpoint checkpoints\daisyrose-nvfp4 --drafter checkpoints\dflash2 --name "DaisyRose-27B NVFP4" --out models\DaisyRose-27B-NVFP4.basalt
bin\basalt.exe serve models\DaisyRose-27B-NVFP4.basalt --gpu 0 --kv int8 --port 8080
```

The finished pack is 23,749,973,433 bytes. There is no BF16 reference for it upstream: the one its quality figure was
measured against was made the same way as Basalt's, from the BF16 GGUF
([bartowski](https://huggingface.co/bartowski/RadixArk_DaisyRose-27B-GGUF)) through llama.cpp's `llama-perplexity`.

**Continued conversations**: as for the 27B: 1.6 s for a turn continued from the cache, measured with v0.9 (2.8 s in v0.8); the
same answer, bit for bit, with `--exact-resume` (measured; 1.2 s more in the measured case).

## Gemma 4 26B A4B, on one V100

Google's mixture of experts: 26 billion parameters, 4 billion active, 30 layers (25 of them read a sliding window of 1,024
tokens), image input, up to 262,144 tokens of context, and a drafter in the pack. A V100 has no FP8: at load its FP8
matrices become Q8_0 blocks. Since v0.11 its attention, its prompt's experts and its 8-bit matrices run on kernels of the
V100's own instead of emulated BF16 products, and its drafter picks from an index of the whole vocabulary that knows the
conversation's own tokens.

- **Pack**: `Gemma-4-26B-A4B-it-NVFP4-F8.basalt`, 18.4 GB, the official pack at revision `aec7c37c`.
- **Download**:
  [jesdga/Gemma-4-Basalt](https://huggingface.co/jesdga/Gemma-4-Basalt/tree/aec7c37c4ed2c0066d56d8597aa064f0114c81e6) ·
  [direct
  link](https://huggingface.co/jesdga/Gemma-4-Basalt/resolve/aec7c37c4ed2c0066d56d8597aa064f0114c81e6/Gemma-4-26B-A4B-it-NVFP4-F8.basalt)
- **Needs**: one V100 32 GB
- **LoRA adapters**: GGUF or PEFT, with llama.cpp's options and request field, a second model name for the model with its
  adapter: [docs/lora.md](lora.md)

```bat
hf download jesdga/Gemma-4-Basalt Gemma-4-26B-A4B-it-NVFP4-F8.basalt --revision aec7c37c4ed2c0066d56d8597aa064f0114c81e6 --local-dir models
bin\basalt.exe serve models\Gemma-4-26B-A4B-it-NVFP4-F8.basalt --gpu 0 --port 8080
```

**Continued conversations**: on a V100, a prompt read cut in another place gives some of its rows other bits. By default a
turn continued from the cache reads only its new tokens (1.9 s for a turn after 9,290 tokens, measured with v0.9; 3.2 s in
v0.8), and its answer can go on differently from the same conversation read from the start (from the 44th token in the
measured case). With `--exact-resume`, the server keeps each turn's checkpoint where a read from the start cuts a chunk
(every 2,048 tokens): the next turn reads from there, in the same chunks, and gives the same answer, bit for bit (measured),
for up to 2,047 tokens read again (1.3 s more in the measured case).

## DeepSeek-V4.1-Flash Coder, on two V100s

DeepSeek-V4.1-Flash is a mixture of experts: 40 layers of 384 experts, 6 chosen for each token plus a shared one.
ISTA-DASLab's GSQ-RCO Coder is a version for code that keeps 192 of the 384 experts of each layer, in IQ2_XXS; Unsloth's DSpark
drafter writes several tokens at a time. There is no ready-made Basalt pack for it: you build it from the GGUF files (about
192 GB to download with the drafter, and 192 GB once built).

- **Model**:
  [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF)
  (revision `54229d38`): the five parts of `IQ2_XXS/` (72.1 GB), the Engram table `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`
  (110.6 GB) and `mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf` (1.0 GB)
- **Drafter**: [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF)
  (revision `dfcee0ec`): `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` (8.0 GB)
- **Needs**: two V100 32 GB, 96 GB of RAM with 20 GB kept free (its RAM tier is pinned), a fast NVMe SSD

1. Put the five `IQ2_XXS` parts, the `mmproj` file and the Engram table in one folder, the Engram table renamed as the sixth
   part: `DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00006-of-00006.gguf`.
2. Convert, then add the drafter (the converter reads the GGUF files memory-mapped: about 10 minutes from an NVMe SSD, over an
   hour from a hard disk), then start the server:

```bat
.venv\Scripts\python tools\convert\convert.py --gguf <folder>\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf --mmproj <folder>\mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf --out models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.basalt
.venv\Scripts\python tools\convert\convert.py --dspark dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf --into models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.basalt --undo-dir models\dspark-undo
bin\basalt.exe serve models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.basalt --gpu 0,1 --kv fp16 --vram-reserve-mib 700 --ram-reserve-mib 20480 --port 8080
```

The finished pack is 192,059,655,012 bytes, in 14 sections. Its expert ranking for 192 experts, derived from the base model's
by `tools/profiles/derive_pruned_profile.py`, is in `data/profiles/`. A V100 has no FP8: the cache is fp16.

**The full model, with 192 GB of RAM.** The 384 experts of a layer do not fit in 96 GB. With 192, one V100 runs a ready pack, with nothing
to build: [DeepSeek-V4.1-Flash 1214, `IQ2_XXS`, by dbirks](https://huggingface.co/dbirks/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Basalt)
(258.6 GB, its drafter included). nebod99 measured 38.8 tokens/s after a short prompt
([the report, with the command](community/one-v100-deepseek-1214.md)). It has not been run on the machine Lapilli is developed on.

## Qwen3.8-Flash-Next, on two V100s

A mixture of experts: 48 layers (36 Gated DeltaNet, 12 QSA attention) of 512 experts, 10 chosen for each token, an MTP drafter
in the pack, and image input. The experts that do not fit in VRAM are read from RAM, and its per-layer token table is read
from the pack for every token: keep the pack on an NVMe SSD.

- **Pack**: `Qwen3.8-FN-UD-Q4_K_XL.basalt`, 115 GB (K-quants: the NVFP4 packs of this model need FP4 hardware)
- **Download**: [jesdga/Qwen3.8-Flash-Next-Basalt](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) · [direct
  link](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt/resolve/main/Qwen3.8-FN-UD-Q4_K_XL.basalt)
- **Needs**: two V100 32 GB, 96 GB of RAM, a fast NVMe SSD
- **Smaller**: `Qwen3.8-FN-UD-IQ3_XXS.basalt` (87.6 GB, same page), run by a user on one V100 16 GB: see [the
  report](community/v100-16gb-linux.md)

```bat
hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-UD-Q4_K_XL.basalt --local-dir models
bin\basalt.exe serve models\Qwen3.8-FN-UD-Q4_K_XL.basalt --gpu 0,1 --kv int8 --mmap-experts --resident-experts --peer-exclusive --vram-reserve-mib 700 --ram-reserve-mib 16384 --port 8080
```

## Tinfield-1, a fine-tune of the Flash-Next, on two V100s

badtheorylabs' [Tinfield-1](https://huggingface.co/badtheorylabs/Tinfield-1) is the Flash-Next trained further for terminal
work and long software tasks (Qwen Community License 1.0). Only its attention, Gated DeltaNet and hyper-connection weights
changed: its experts, routers, head, embeddings, vision encoder and MTP layer are the Flash-Next's. So its pack is its own GGUF
with the Flash-Next pack's drafter and vision sections, and it runs at the Flash-Next's speed.

- **Model**: [badtheorylabs/Tinfield-1-Q4_K_XL-GGUF](https://huggingface.co/badtheorylabs/Tinfield-1-Q4_K_XL-GGUF) (revision
  `ea53c4c6`, six parts, 111 GB)
- **Base pack**: the Flash-Next pack above (its drafter and vision sections are copied into the new pack)
- **Needs**: two V100 32 GB, 96 GB of RAM, a fast NVMe SSD

```bat
hf download badtheorylabs/Tinfield-1-Q4_K_XL-GGUF --revision ea53c4c66cff9efdd08c96423838d9a221cca53e --local-dir checkpoints\tinfield
.venv\Scripts\python tools\convert\convert.py --gguf checkpoints\tinfield\tinfield-1-Q4_K_XL-00001-of-00006.gguf --sections-from models\Qwen3.8-FN-UD-Q4_K_XL.basalt --compat-bf16 --name "Tinfield-1 Q4_K_XL" --out models\Tinfield-1-Q4_K_XL.basalt
bin\basalt.exe serve models\Tinfield-1-Q4_K_XL.basalt --gpu 0,1 --kv int8 --mmap-experts --resident-experts --peer-exclusive --vram-reserve-mib 700 --ram-reserve-mib 16384 --port 8080
```

`--compat-bf16` turns the small matrices this GGUF stores in Q8_0 into the BF16 form the engine reads. The finished pack is
115,250,943,691 bytes; `convert.py --verify` reads it back against the GGUF: every tensor is the same, byte for byte, except
the 483 turned into BF16. `--dry-run` lists the sections it would write, and writes nothing.

## Mistral 5 Nano, on two V100s

[Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) is a mixture of experts: 95 billion parameters,
about 7 billion active for each token; 32 linear-attention layers (DeltaProduct) and 8 sparse-attention layers, 28 layers of 512
experts, 10 chosen for each token, an MTP drafter in the pack, image input, and a context of up to 1,048,576 tokens (Mistral 5
Ecosystem Open-Weight License, a modified MIT: its commercial terms are in the checkpoint's `LICENSE.md`).

- **Pack**: `Mistral-5-Nano-Preview-MXFP4.basalt`, 59.2 GB: the official Basalt pack
- **Download**: [jesdga/Mistral-5-Nano-Basalt](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) · [direct
  link](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt/resolve/main/Mistral-5-Nano-Preview-MXFP4.basalt) · or About, **Models**
- **Needs**: two V100 32 GB, which hold every expert, up to the longest context with one conversation at a time; the engine and its server
  took 6 GB of RAM here (3.4 with image input off). One V100 (`--gpu 0`) writes almost as fast with 21.6 GiB of experts in RAM, and reads prompts about seven times slower

```bat
hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt --local-dir models
bin\basalt.exe serve models\Mistral-5-Nano-Preview-MXFP4.basalt --gpu 0,1 --kv fp8 --port 8080
```

A V100 has no instruction for the formats of this pack (MXFP4 and MXFP8): Lapilli computes them in fp16 on the tensor cores, and
the experts with integer products while it writes; a long prompt is read up to 8,192 tokens at a time. The image encoder runs in
fp16: on five pictures its rows are about three times closer to a float32 reference than in BF16. The second card holds about two
thirds of the experts and trades activations with the first through the RAM (peer access is off by default on a V100). `--gpu-mode tensor`
needs newer cards.

## Hy4-flash, on two V100s

Tencent's mixture of experts: 220 billion parameters, 12 billion active, an Engram table read from the pack as it goes, image
input, and a context of up to 1,048,576 tokens (Tencent Hy License 1.0).

- **Pack**: `Hy4-flash-NVFP4.basalt`, 159 GB: the official Basalt pack
- **Download**: [jesdga/Hy4-flash-Basalt](https://huggingface.co/jesdga/Hy4-flash-Basalt) · [direct
  link](https://huggingface.co/jesdga/Hy4-flash-Basalt/resolve/main/Hy4-flash-NVFP4.basalt)
- **Needs**: two V100 32 GB, 96 GB of RAM, a fast NVMe SSD. Every expert must fit on a card or in RAM: on 96 GB, keep the
  reserve at 10 GB as below.

```bat
hf download jesdga/Hy4-flash-Basalt Hy4-flash-NVFP4.basalt --local-dir models
bin\basalt.exe serve models\Hy4-flash-NVFP4.basalt --gpu 0,1 --kv fp16 --vram-reserve-mib 856 --ram-reserve-mib 10240 --port 8080
```

Choose the context you need: without CUDA's virtual memory management (the test machine's V100s, under Windows, have none),
the engine reserves the whole cache at start. There, 262,144 tokens take 3.6 GiB of the first card; 1,048,576 take 14.3 GiB,
which leaves fewer experts on the card and slows writing by about a third.
