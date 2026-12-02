<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/lapilli-banner-dark.png">
    <img src="docs/img/lapilli-banner-light.png" alt="Lapilli: Basalt on NVIDIA V100 GPUs. Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash, Qwen3.8-27B, Hy4-flash, Inkling 2 Mini, Gemma 4 26B A4B, DaisyRose-27B, Tinfield-1, images and video" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/chris83-dev/lapilli-v100/releases"><img src="https://img.shields.io/github/v/release/chris83-dev/lapilli-v100?label=release&color=c2410c" alt="Latest release"></a>
  <img src="https://img.shields.io/badge/GPU-NVIDIA%20V100%20%C2%B7%20sm__70-76b900" alt="GPU: NVIDIA V100, sm_70">
  <img src="https://img.shields.io/badge/CUDA-12.6%20to%2012.9-0b6bcb" alt="CUDA 12.6 to 12.9">
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux-57534e" alt="Platforms: Windows and Linux">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-57534e" alt="License: MIT"></a>
</p>

<p align="center">
  <b>Your V100 isn't done yet.</b><br>
  A port of <a href="https://github.com/jesdga95/basalt">Basalt</a> to Volta (compute capability 7.0), with a chat page,
  images and video, and a live monitor.
</p>

<p align="center">
  <a href="#the-models">Models</a> ·
  <a href="#images-and-video">Images and video</a> ·
  <a href="#recommended-models">Downloads</a> ·
  <a href="#whats-new-in-v010">What's new</a> ·
  <a href="#tested-by-the-community">Community</a> ·
  <a href="#quick-start-windows">Quick start</a> ·
  <a href="#build">Build</a> ·
  <a href="README.fr.md">Français</a>
</p>

Upstream Basalt targets Blackwell (sm_120) only. Lapilli is for V100 cards only (sm_70): for a Blackwell card, use Basalt. One
`basalt.exe` runs six of Basalt's eight model families on V100 cards, and fine-tunes of them made with Basalt's own converter;
the server keeps Basalt's OpenAI and Anthropic APIs and serves the Lapilli page at `/` (Basalt's dashboard moves to
`/dashboard`). The page's **Images** tab draws, edits and films, with sound, through
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)'s `sd-server`, on the same cards.

*Lapilli are the small fragments a volcano throws out: small pieces of basalt.*

<p align="center"><img src="docs/img/lapilli-chat.png" alt="The Lapilli chat page: a question, the collapsed reasoning and the formatted answer with its table" width="860"></p>
<p align="center"><img src="docs/img/lapilli-images.png" alt="The Images tab: a picture made by Qwen Image 2.1 Turbo from a prompt" width="390">&nbsp;&nbsp;<img src="docs/img/lapilli-video.png" alt="The Images tab with LTX-2.3 Video: a video with its sound, ready to play" width="462"></p>
<p align="center"><img src="docs/img/lapilli-monitor.png" alt="The Monitor while the model writes: its status, the writing speed, both V100s and the CPU" width="600">&nbsp;&nbsp;<img src="docs/img/lapilli-phone.png" alt="The chat page on a phone" width="178"></p>
<p align="center"><img src="docs/img/lapilli-about.png" alt="About: the page's settings with Keep conversations and images on the server turned on, and what the server keeps" width="600"></p>
<p align="center"><img src="docs/img/lapilli-settings.png" alt="The Engine settings card: the context length and the image input, kept for each model" width="600"></p>
<p align="center"><img src="docs/img/lapilli-experts.png" alt="The Experts tab: all 24,576 experts of the Flash-Next, by where they are kept and how much they are used" width="860"></p>
<p align="center"><sub>The chat page and the same page on a phone, with Qwen3.8-Flash-Next on two V100s; a picture made by Qwen Image
2.1 Turbo and a video with its sound made by LTX-2.3, in the Images tab; the Monitor and the Experts tab, all 24,576 experts of
the Flash-Next, while it writes code; About, with the conversations and the images kept on the server; the Engine settings card.
Screenshots of this build.</sub></p>

> Based on Basalt 0.6.0 and the 469 upstream commits after it (`main` at `c4556f21`, November 30, 2026).
> Provided as is, without support (see [Support](#support)).

## The models

| | GPUs | Pack | Writing speed | Prompt reading | Quality against BF16 |
|---|---|---|---|---|---|
| **Qwen3.8-27B**<br><sub>dense, NVFP4</sub> | **1 × V100** | 21 GB, the official pack | **86** tokens/s with its drafter on a conversation, 185 on structured output | 974 tokens/s at 16K, 878 at 32K | KLD 0.02297, same top-1 93.37% |
| **Inkling 2 Mini**<br><sub>26B mixture of experts</sub> | **1 × V100** | 19.7 GB, the official `DQ8` pack | **119** tokens/s with its drafter on a conversation, 212 on structured output | 1,573 tokens/s at 16K, 1,441 at 32K | KLD 0.00288, same top-1 97.78% |
| **DaisyRose-27B**<br><sub>a fine-tune of the 27B</sub> | **1 × V100** | 23.7 GB, converted (see below) | **84** tokens/s with its drafter on a conversation, 173 on structured output | 817 tokens/s at 16K, 748 at 32K | KLD 0.02467, same top-1 92.17% |
| **Gemma 4 26B A4B**<br><sub>mixture of experts, image input</sub> | **1 × V100** | 18.4 GB, the official pack | **106** tokens/s with its drafter on a conversation, 109 on structured output | 699 tokens/s at 16K, 552 at 32K | no BF16 reference here ([see below](#measured-details)) |
| **DeepSeek-V4.1-Flash Coder**<br><sub>192 experts, IQ2_XXS</sub> | 2 × V100 | 192 GB, converted (see below) | **96** tokens/s on code, 64 on prose, with its DSpark drafter | | no BF16 reference for this pack ([see below](#measured-details)) |
| **Qwen3.8-Flash-Next**<br><sub>mixture of experts</sub> | 2 × V100 | 115 GB, `UD-Q4_K_XL` | **139** tokens/s on a long answer with reasoning, 91 on a short one | 1,171 tokens/s at 4K, 1,448 at 16K | KLD 0.04900, same top-1 92.67% |
| **Tinfield-1**<br><sub>a fine-tune of the Flash-Next</sub> | 2 × V100 | 115 GB, converted (see below) | **137** tokens/s on a long answer with reasoning, 91 on a short one | 1,172 tokens/s at 4K, 1,446 at 16K | against the Flash-Next's BF16: KLD 0.04850, same top-1 92.62% |
| **Hy4-flash**<br><sub>220B, 12B active</sub> | 2 × V100 | 159 GB, the official pack | **75** tokens/s on a long answer with reasoning, 80 on code | 812 tokens/s at 16K | KLD 0.20753, same top-1 86.01% |

Measured on one machine: 2 × V100-SXM2 32 GB at their default 300 W power limit (on PCIe 3.0 x16 and x4 links, peer-to-peer
off: see below), Intel Core i9-14900K, 96 GB of RAM, Windows 10, CUDA 12.6, NVIDIA driver 561.17, the packs on an NVMe SSD.
Measured on November 29, 2026, with the build from this repository. Speeds measured through the server are the median of
three runs; `basalt-bench`'s are its mean of three runs. Quality is Basalt's own gate (`basalt-bench --kld 100`: 100 chunks
through the decode path, against the BF16 reference). Tinfield-1 has no BF16 reference of its own: against the Flash-Next's,
its figure measures how far it is from the Flash-Next in BF16, its fine-tuning included.

## Images and video

The page's **Images** tab draws a picture from a prompt, edits your own pictures, and makes videos of up to five seconds,
with their sound for LTX-2.3. It runs stable-diffusion.cpp's `sd-server` on one card, as a second engine: the cards hold one
engine at a time, so a picture unloads the chat model and starts `sd-server`, and the next chat message stops it and loads
the chat model again. While it draws, the page shows a rough preview and the time left. A video comes back as an MP4 made by
`ffmpeg`, ready to play in the page.

| In the page | What it does | On one V100 | License of the model |
|---|---|---|---|
| **Qwen Image 2.1 Turbo** | pictures in 8 steps, and edits from reference pictures | 11.4 s for 1024 × 1024 | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) |
| **Qwen Image 2.1** | slower and finer, with guidance and a negative prompt | 101 s for 1024 × 1024 | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) |
| **Qwen Image Edit 2511 Lightning** | edits your pictures in 8 steps | 55 s for 1024 × 1024 | Apache 2.0 |
| **Qwen Image Edit 2511** | edits your pictures and keeps faces, objects and text as they are | 229 s for 1024 × 1024 | Apache 2.0 |
| **Wan 2.2 Video** | a video from a prompt, or from a start picture | 276 s for 5 s at 832 × 480 | Apache 2.0 |
| **LTX-2.3 Video** | a video **with its sound**, from a prompt or a start picture | 59 s for 5 s at 768 × 512 | [LTX-2 Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2) |

Times from the click to the finished file in the page, the model already loaded (the second job in a row). The first job
after a chat message, or after a change of model, starts `sd-server` and reads the model's files first: 12 s more
for the Turbo, its files on an NVMe SSD.

**The tab installs its models itself.** The Windows archive includes `sd-server`, built for sm_70, and no image model:
choose a model in the tab, accept its licenses, click **Install**. The server downloads its files from Hugging Face, at the
revisions measured here, checks each one by its SHA-256 and puts it in place; a cut download goes on where it stopped. Each
model has its own license, and so do the text encoders some of them use: read them before you use what they make. Sizes,
licenses, the setup by hand (Linux, your own files) and the server's options: [docs/images.md](docs/images.md).

## Recommended models

The packs every figure above was measured with, and where to download them. Each pack has its own license on its Hugging
Face page.

The context length and the image input are set in the page (About, **Engine settings**) and kept for each model file:
without a choice, 65,536 tokens and images on when the pack carries a vision encoder. The commands below leave them to the
page; `--max-context N` or `--vision` on the command line override it. Several packs can share one server: list them in a config
file and switch between them in the page (About, **Models**), as in [docs/configuration/models.md](docs/configuration/models.md#on-two-v100s).
About, **Models**, also downloads the packs below that the server does not have, builds those that have no ready pack, and adds
them to its list without a restart: see [Downloading models from the page](docs/configuration/models.md#downloading-models-from-the-page).

### Qwen3.8-27B, on one V100

A dense model of 27 billion parameters: 64 layers (48 Gated DeltaNet, 16 gated attention), thinking and tools, a context of
up to 262,144 tokens, and a DFlash 2 block drafter in the pack that writes several tokens at a time.

- **Pack**: `Qwen3.8-27B-QUASAR-NVFP4.basalt`, 21.1 GB: the official Basalt pack (NVFP4 weights, from QUASAR's checkpoint)
- **Download**: [jesdga/Qwen3.8-27B-Basalt](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) · [direct link](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt/resolve/main/Qwen3.8-27B-QUASAR-NVFP4.basalt)
- **Needs**: one V100 32 GB

```bat
hf download jesdga/Qwen3.8-27B-Basalt Qwen3.8-27B-QUASAR-NVFP4.basalt --local-dir models
bin\basalt.exe serve models\Qwen3.8-27B-QUASAR-NVFP4.basalt --gpu 0 --kv int8 --port 8080
```

**Continued conversations**: a turn continued from the cache reads only its new tokens (1.6 s for a turn after 9,038
tokens, 2.7 s in v0.8); its answer can differ in the last bits from the same conversation read from the start. With
`--exact-resume`, the server keeps each turn's checkpoint where a read from the start cuts a chunk (every 4,096 tokens, on one
card): the same answer, bit for bit (measured), for up to 4,095 tokens read again (1.2 s more in the measured case).

### Inkling 2 Mini, on one V100

Thinking Machines Lab's mixture of experts: 26.2 billion parameters, 3.4 billion active (128 experts, 8 chosen for each
token), its 12 middle layers run three times for each token, image input, a context of up to 1,048,576 tokens, and a DSpark
drafter in the pack. Basalt's drafter for it is written for Blackwell; Lapilli gives it a V100 path, on by default, with the
same text as without it.

- **Pack**: `Inkling-2-Mini-NVFP4-DQ8.basalt`, 19.7 GB, the official pack at revision `3d27b47c`: the routed experts of its last four
  layers, MXFP8 in the release, hold the same values in Q8_0, which a V100 runs on its dp4a path. The newer `MX8` pack keeps
  them in MXFP8; it is not tested on V100.
- **Download**: [jesdga/Inkling-2-Mini-Basalt](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt/tree/3d27b47c40f290ecfbf3ae70265bddb65c2635c1) · [direct link](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt/resolve/3d27b47c40f290ecfbf3ae70265bddb65c2635c1/Inkling-2-Mini-NVFP4-DQ8.basalt)
- **Needs**: one V100 32 GB

```bat
hf download jesdga/Inkling-2-Mini-Basalt Inkling-2-Mini-NVFP4-DQ8.basalt --revision 3d27b47c40f290ecfbf3ae70265bddb65c2635c1 --local-dir models
bin\basalt.exe serve models\Inkling-2-Mini-NVFP4-DQ8.basalt --gpu 0 --kv fp16 --vram-reserve-mib 700 --port 8080
```

**Continued conversations**: a turn continued from the cache reads only its new tokens; its answer can go on differently from
the same conversation read from the start (from the 31st token in the measured case). With `--exact-resume` (on one card),
Inkling reads a prompt in fixed chunks of 4,096 tokens counted from its start and the server keeps each turn's checkpoint on
them: the same answer, bit for bit (measured), for about 0.5 s more a turn, and a 10,000-token prompt read 1.2 % slower.

### DaisyRose-27B, a fine-tune of the 27B, on one V100

RadixArk's [DaisyRose-27B](https://huggingface.co/RadixArk/DaisyRose-27B) is the Qwen3.8-27B trained further by reinforcement
learning (Apache 2.0), better than its base on agent tasks according to its authors. It has the 27B's architecture and
tokenizer, so Basalt's converter builds its pack from RadixArk's NVFP4 checkpoint, with the 27B's DFlash 2 drafter, in about
two minutes. A V100 has no FP8: its FP8 attention and Gated DeltaNet weights become Q8_0 at load, so it takes 2.8 GiB more on
the card than the 27B and reads 17% more bytes for each token.

- **Checkpoint**: [RadixArk/DaisyRose-27B-NVFP4](https://huggingface.co/RadixArk/DaisyRose-27B-NVFP4) (revision `d7a48599`, 6 files)
- **Drafter**: [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) (revision `50307d4c`)
- **Needs**: one V100 32 GB

```bat
hf download RadixArk/DaisyRose-27B-NVFP4 --revision d7a485994f1cc0c756efb9f157a9842b2df703fc --local-dir checkpoints\daisyrose-nvfp4
hf download z-lab/Qwen3.8-27B-DFlash2 --revision 50307d4c4cde6860d4eee73e2547cd786fe8e8a4 --local-dir checkpoints\dflash2
.venv\Scripts\python tools\convert\convert.py --checkpoint checkpoints\daisyrose-nvfp4 --drafter checkpoints\dflash2 --name "DaisyRose-27B NVFP4" --out models\DaisyRose-27B-NVFP4.basalt
bin\basalt.exe serve models\DaisyRose-27B-NVFP4.basalt --gpu 0 --kv int8 --port 8080
```

The finished pack is 23,749,973,433 bytes. There is no BF16 reference for it upstream: the one its quality figure was
measured against was made the same way as Basalt's, from the BF16 GGUF ([bartowski](https://huggingface.co/bartowski/RadixArk_DaisyRose-27B-GGUF))
through llama.cpp's `llama-perplexity`.

**Continued conversations**: as for the 27B: 1.6 s for a turn continued from the cache (2.8 s in v0.8); the same answer, bit
for bit, with `--exact-resume` (measured; 1.2 s more in the measured case).

### Gemma 4 26B A4B, on one V100

Google's mixture of experts: 26 billion parameters, 4 billion active, 30 layers (25 of them read a sliding window of 1,024
tokens), image input, up to 262,144 tokens of context, and a drafter in the pack. A V100 has no FP8: at load its FP8 matrices
become Q8_0 blocks, and its prompt's experts run on the decode path's kernels.

- **Pack**: `Gemma-4-26B-A4B-it-NVFP4-F8.basalt`, 18.4 GB, the official pack at revision `aec7c37c`.
- **Download**: [jesdga/Gemma-4-Basalt](https://huggingface.co/jesdga/Gemma-4-Basalt/tree/aec7c37c4ed2c0066d56d8597aa064f0114c81e6) · [direct link](https://huggingface.co/jesdga/Gemma-4-Basalt/resolve/aec7c37c4ed2c0066d56d8597aa064f0114c81e6/Gemma-4-26B-A4B-it-NVFP4-F8.basalt)
- **Needs**: one V100 32 GB

```bat
hf download jesdga/Gemma-4-Basalt Gemma-4-26B-A4B-it-NVFP4-F8.basalt --revision aec7c37c4ed2c0066d56d8597aa064f0114c81e6 --local-dir models
bin\basalt.exe serve models\Gemma-4-26B-A4B-it-NVFP4-F8.basalt --gpu 0 --port 8080
```

**Continued conversations**: on a V100, a prompt read cut in another place gives some of its rows other bits. By default
a turn continued from the cache reads only its new tokens (1.9 s for a turn after 9,290 tokens, 3.2 s in v0.8), and its answer
can go on differently from the same conversation read from the start (from the 44th token in the measured case). With
`--exact-resume`, the server keeps each turn's checkpoint where a read from the start cuts a chunk (every 2,048 tokens): the
next turn reads from there, in the same chunks, and gives the same answer, bit for bit (measured), for up to 2,047 tokens read
again (1.3 s more in the measured case).

### DeepSeek-V4.1-Flash Coder, on two V100s

DeepSeek-V4.1-Flash is a mixture of experts: 40 layers of 384 experts, 6 chosen for each token plus a shared one.
ISTA-DASLab's GSQ-RCO Coder is a version for code that keeps 192 of the 384 experts of each layer, in IQ2_XXS; Unsloth's DSpark
drafter writes several tokens at a time. There is no ready-made Basalt pack for it: you build it from the GGUF files (about
184 GB to download, 192 GB once built).

- **Model**: [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF) (revision `54229d38`): the five parts of `IQ2_XXS/` (72.1 GB), the Engram table `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` (110.6 GB) and `mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf` (1.0 GB)
- **Drafter**: [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (revision `dfcee0ec`): `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` (8.0 GB)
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

### Qwen3.8-Flash-Next, on two V100s

A mixture of experts: 48 layers (36 Gated DeltaNet, 12 QSA attention) of 512 experts, 10 chosen for each token, an MTP drafter
in the pack, and image input. The experts that do not fit in VRAM are read from RAM, and its per-layer token table is read
from the pack for every token: keep the pack on an NVMe SSD.

- **Pack**: `Qwen3.8-FN-UD-Q4_K_XL.basalt`, 115 GB (K-quants: the NVFP4 packs of this model need FP4 hardware)
- **Download**: [jesdga/Qwen3.8-Flash-Next-Basalt](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) · [direct link](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt/resolve/main/Qwen3.8-FN-UD-Q4_K_XL.basalt)
- **Needs**: two V100 32 GB, 96 GB of RAM, a fast NVMe SSD
- **Smaller**: `Qwen3.8-FN-UD-IQ3_XXS.basalt` (87.6 GB, same page), run by a user on one V100 16 GB: see [the report](docs/community/v100-16gb-linux.md)

```bat
hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-UD-Q4_K_XL.basalt --local-dir models
bin\basalt.exe serve models\Qwen3.8-FN-UD-Q4_K_XL.basalt --gpu 0,1 --kv int8 --mmap-experts --resident-experts --peer-exclusive --vram-reserve-mib 700 --ram-reserve-mib 16384 --port 8080
```

### Tinfield-1, a fine-tune of the Flash-Next, on two V100s

badtheorylabs' [Tinfield-1](https://huggingface.co/badtheorylabs/Tinfield-1) is the Flash-Next trained further for terminal
work and long software tasks (Qwen Community License 1.0). Only its attention, Gated DeltaNet and hyper-connection weights
changed: its experts, routers, head, embeddings, vision encoder and MTP layer are the Flash-Next's. So its pack is its own GGUF
with the Flash-Next pack's drafter and vision sections, and it runs at the Flash-Next's speed.

- **Model**: [badtheorylabs/Tinfield-1-Q4_K_XL-GGUF](https://huggingface.co/badtheorylabs/Tinfield-1-Q4_K_XL-GGUF) (revision `ea53c4c6`, six parts, 111 GB)
- **Base pack**: the Flash-Next pack above (its drafter and vision sections are copied into the new pack)
- **Needs**: two V100 32 GB, 96 GB of RAM, a fast NVMe SSD

```bat
hf download badtheorylabs/Tinfield-1-Q4_K_XL-GGUF --revision ea53c4c66cff9efdd08c96423838d9a221cca53e --local-dir checkpoints\tinfield
.venv\Scripts\python tools\convert\convert.py --gguf checkpoints\tinfield\tinfield-1-Q4_K_XL-00001-of-00006.gguf --sections-from models\Qwen3.8-FN-UD-Q4_K_XL.basalt --compat-bf16 --name "Tinfield-1 Q4_K_XL" --out models\Tinfield-1-Q4_K_XL.basalt
bin\basalt.exe serve models\Tinfield-1-Q4_K_XL.basalt --gpu 0,1 --kv int8 --mmap-experts --resident-experts --peer-exclusive --vram-reserve-mib 700 --ram-reserve-mib 16384 --port 8080
```

`--compat-bf16` turns the small matrices this GGUF stores in Q8_0 into the BF16 form the engine reads. The finished pack is
115,250,943,691 bytes; `convert.py --verify` reads it back against the GGUF: every tensor is the same, byte for byte, except
the 483 turned into BF16. `--dry-run` does not work with `--sections-from`: run the conversion itself.

### Hy4-flash, on two V100s

Tencent's mixture of experts: 220 billion parameters, 12 billion active, an Engram table read from the pack as it goes, image
input, and a context of up to 1,048,576 tokens (Tencent Hy License 1.0).

- **Pack**: `Hy4-flash-NVFP4.basalt`, 159 GB: the official Basalt pack
- **Download**: [jesdga/Hy4-flash-Basalt](https://huggingface.co/jesdga/Hy4-flash-Basalt) · [direct link](https://huggingface.co/jesdga/Hy4-flash-Basalt/resolve/main/Hy4-flash-NVFP4.basalt)
- **Needs**: two V100 32 GB, 96 GB of RAM, a fast NVMe SSD. Every expert must fit on a card or in RAM: on 96 GB, keep the
  reserve at 10 GB as below.

```bat
hf download jesdga/Hy4-flash-Basalt Hy4-flash-NVFP4.basalt --local-dir models
bin\basalt.exe serve models\Hy4-flash-NVFP4.basalt --gpu 0,1 --kv fp16 --vram-reserve-mib 700 --ram-reserve-mib 10240 --port 8080
```

Choose the context you need: without CUDA's virtual memory management (the test machine's V100s, under Windows, have none),
the engine reserves the whole cache at start. There, 262,144 tokens take 3.6 GiB of the first card; 1,048,576 take 14.3 GiB,
which leaves fewer experts on the card and slows writing by about a third.

## Measured details

The tables below give v0.6's figures where v0.8 gives the same accuracy to the last digit and speeds within 2 % (the 27B,
DaisyRose-27B, the Flash-Next, Tinfield-1); Inkling 2 Mini's, the DeepSeek Coder's and Hy4-flash's are v0.8's, and Gemma 4 is
new.

<details>
<summary><b>Qwen3.8-27B on one V100</b></summary>

A V100 has neither FP4 nor FP8 tensor cores. At load, the pack's NVFP4 planes become ggml's NVFP4 blocks in place and the
FP8 head becomes Q8_0; the products run on the dp4a path and, for long prompts, on Volta's own tensor cores. New in v0.6:
from 1,024 rows a chunk, the prompt's products decode the NVFP4 weights to FP16 in slices (exactly) and run as FP16 products
on the tensor cores, with one fixed algorithm, so that a row's result does not depend on the chunk's size
(`BASALT_DENSE_HGEMM=0` turns it off). The activations stay in 8 bits on the dp4a path, where Blackwell rounds them to 4.

| | Lapilli, 1 × V100 | Basalt's figures on an RTX 5090 (int8 cache) |
|---|---|---|
| Perplexity (BF16: 6.7411) | 6.8304 | 6.826 |
| Mean KLD | 0.02297 | 0.0259 |
| Same top-1 token | 93.37% | 92.89% |

| Writing (`basalt-bench -t conv,struct,prose`, seed 7) | conversation | structured | prose |
|---|---|---|---|
| With the DFlash 2 drafter (the default) | 86 | 187 | 65 |
| Without a drafter (`--spec 0`) | 40 | 37 | 38 |

| Prompt reading, tokens/s | 16K | 32K | 64K |
|---|---|---|---|
| v0.6 | 994 | 894 | 740 |
| v0.5, same machine | 693 | 633 | 554 |

Writing after a long prompt, without a drafter: 33.3 tokens/s after 32K, 29.9 after 64K
(`basalt-bench --depth-decode`). Tokens/s, in tokens of the answer.

</details>

<details>
<summary><b>Inkling 2 Mini on one V100</b></summary>

| | Lapilli, 1 × V100 | Basalt's figures on an RTX 5090 |
|---|---|---|
| Perplexity (BF16: 7.0633) | 7.0756 | 7.0695 |
| Mean KLD | 0.00288 | 0.00305 |
| Same top-1 token | 97.78% | 97.76% |

| Writing (`basalt-bench -t conv,struct,prose`, seed 7) | conversation | structured | prose |
|---|---|---|---|
| With the DSpark drafter (the default) | 119 | 212 | 105 |
| Without a drafter (`--spec 0`) | 94 | 91 | 94 |

Prompt reading: 1,573 tokens/s at 16K tokens, 1,441 at 32K, its prompt attention on Volta's tensor cores (WMMA).
On V100 the experts' L2 read-ahead, made for Blackwell's large L2, is off.

</details>

<details>
<summary><b>DaisyRose-27B on one V100</b></summary>

| | DaisyRose-27B | Qwen3.8-27B, same runs |
|---|---|---|
| Perplexity (its own BF16: 6.7646) | 6.8360 | 6.8304 |
| Mean KLD | 0.02467 | 0.02297 |
| Same top-1 token | 92.17% | 93.37% |
| Writing with the drafter, conversation / structured / prose | 85 / 174 / 59 | 86 / 187 / 65 |
| Prompt reading at 16K / 32K | 835 / 757 | 994 / 894 |

</details>

<details>
<summary><b>Gemma 4 26B A4B on one V100</b></summary>

At load, the pack's FP8 matrices become Q8_0 blocks (229 matrices, 2.79 GiB) and run on the dp4a path; its NVFP4 experts run
on the decode path's grouped kernels, for the prompt as well. The attention of its window layers and of the prompt runs on
Volta's tensor cores. Measured on one card, with its fp16 cache (the default).

| Writing (`basalt-bench -t conv,struct,prose`, seed 7) | conversation | structured | prose |
|---|---|---|---|
| With its drafter (the default) | 106 | 109 | 94 |
| Without a drafter (`--spec 0`) | 74 | 60 | 76 |

Prompt reading: 699 tokens/s at 16K tokens, 552 at 32K. No BF16 reference here: the gate's wikitext reference gives this
instruction model a perplexity of 7,003 in BF16 itself. Upstream measures this pack at KLD 0.0293, same top-1 96.25%, on its
own conversation suite (RTX 5090). A new test, `q8_blocks_window_test`, checks its window products on a V100 against double
precision, each row of a window of 16 giving the same bits as alone.

</details>

<details>
<summary><b>DeepSeek-V4.1-Flash Coder on two V100s</b></summary>

Writing, greedy, through the server (the median of three runs after a warm-up): 96 tokens/s on code (a complete
Python class, 512 tokens), 64 on prose (256 tokens), with the DSpark drafter.

There is no BF16 reference for this pack. Against the one of the full DeepSeek-V4.1-Flash (384 experts, Basalt's
`dsv41-bf16-base.kld`, base PPL 2.7314), it scores PPL 5.4245, KLD 0.85501 and the same top-1 token 70.32% over
the 100 chunks of wikitext-2 (v0.6: 5.4196, 0.85367 and 70.27%). These figures measure what half of the
experts removed and IQ2_XXS cost together on prose, not the pack's own error: the pack is made for code.

This model keeps a faster V100 layout for its Q5_K products, on by default for it alone: with it a row's bits depend on
the width of its window, but its text already depends on where its experts live (on a card or in RAM), run to run.
`BASALT_MULTI_V70=0` turns it off.

</details>

<details>
<summary><b>Qwen3.8-Flash-Next and Tinfield-1 on two V100s</b></summary>

| | Flash-Next | Tinfield-1 | Basalt's published figures for the Flash-Next pack (RTX 5090) |
|---|---|---|---|
| Perplexity (the Flash-Next's BF16: 3.2733) | 3.3245 | 3.2172 | 3.321 |
| Mean KLD, against the Flash-Next's BF16 | 0.04900 | 0.04850 | 0.0496 |
| Same top-1 token | 92.67% | 92.62% | 92.63% |

| | Flash-Next, v0.6 | Flash-Next, v0.5 (same machine and runs) | Tinfield-1 |
|---|---|---|---|
| Writing, short answer (256 tokens, temperature 0) | 92 tokens/s | 91 tokens/s | 91 tokens/s |
| Writing, long answer with reasoning (1,500 tokens) | 137 tokens/s | 140 tokens/s | 135 tokens/s |
| Prompt reading, ~4,200 / ~16,000 tokens | 1,173 / 1,448 tokens/s | 1,169 / 1,446 tokens/s | 1,177 / 1,447 tokens/s |

</details>

<details>
<summary><b>Hy4-flash on two V100s</b></summary>

| | Lapilli, 2 × V100 | Basalt's figures (RTX 5090 and RTX 5060 Ti) |
|---|---|---|
| Mean KLD | 0.20753 | 0.201 |
| Same top-1 token | 86.01% | 86.09% |

NVFP4 costs this model more than the others, on Blackwell as here. Writing: 75 tokens/s on a long answer with reasoning (1,500
tokens), 80 on code (a complete Python class, 512 tokens); prompt reading 627 tokens/s at 4K, 812 at 16K. With
upstream's newer budget its main card keeps 143 copies of experts a layer, against 139 in v0.7. Its prompt attention (MLA) runs on Volta's tensor cores
(WMMA); the second card's expert rows are summed for each token in FP16 before they cross the bus.

</details>

On one V100, 141 of the 185 GPU parity tests pass and 33 are skipped; 19 of those test paths a V100 does not take and say
so (Blackwell's and Hopper's kernels: FP8, FP4, TMA, block-scaled tensor cores; thread-block clusters; int8 tensor cores; a
fused read the V100 does not run; the caches it refuses), the others want a model pack or a second card the run did not give
them, or the driver's virtual memory management. 11 fail: five fingerprints recorded on Blackwell, whose bits add in another order on Volta (their
numerical checks pass); three of upstream's tolerances, tighter than the V100 paths (by at most 6 × 10⁻⁵); and three
differences on a V100: Gemma 4's window layers when a prompt read does not start on a multiple of 16 rows (the server keeps
its turns on whole chunks, so a conversation does not see it: see [Gemma 4 26B A4B](#gemma-4-26b-a4b-on-one-v100)), the GDN
mixer split between two cards (wrong in one case, and never taken
with two cards alike), and one fused kernel of Inkling 2 Mini's DFlash 2 drafter (Inkling runs its DSpark drafter). For the
27B and the Flash-Next, every row of a product gives the same bits whatever the width of its window, so a drafter changes
the speed, never the answer.

**Continued conversations.** By default a conversation continued from the cache reads only its new tokens, the fastest:
its answer can differ in the last bits from the same conversation read from its start (a different cut of the prompt into
chunks rounds differently), and each way gives the same answer when replayed. Measured on the second turn of an 8,000 to
9,300-token conversation: it differs from the 5th token for the DeepSeek Coder, the 23rd for the Flash-Next, the 25th for
Tinfield-1, the 31st for Inkling 2 Mini, the 33rd for the 27B and the 44th for Gemma 4; Hy4-flash and DaisyRose-27B wrote the
same words with other bits. With `--exact-resume`, Gemma 4, the 27B, DaisyRose-27B and Inkling 2 Mini (on one card) cut a
prompt in chunks of a fixed size counted from its start and the server keeps each turn's checkpoint on that grid: a continued
conversation then gives the same answer, bit for bit, as the same conversation read from the start (measured), at a cost:
each turn reads again up to one chunk (measured after about 9,000 tokens: 1.3 s for Gemma 4, 1.2 s for the 27B and
DaisyRose-27B, 0.5 s for Inkling), and Inkling reads a 10,000-token prompt 1.2 % slower. The flag changes nothing for the
DeepSeek Coder, Hy4-flash, the Flash-Next and Tinfield-1, and the server says so at start: they keep their most used experts
on the cards and compute the others on the CPU or the second card, and that placement follows the conversation; the CPU
rounds differently from the cards. Frozen, that placement would cost them 13 to 43 % of their writing speed depending on the
model and the task (measured: the Flash-Next -27 % on a long answer, Tinfield-1 -28 %, the DeepSeek Coder and Hy4-flash -43 %
on structured output), so they keep it.

## What's new in v0.10

- **Basalt of November 30** (`main` at `c4556f21`): the 409 upstream commits since v0.9's base, among them fixes for the
  models split over two cards (Hy4-flash and the Flash-Next: bounds, leaks, races), Hy4-flash's pre-tokenizer and the grammar
  of its tool calls; in the server, a reasoning that reaches its budget wraps up, a tool call written inside the reasoning
  ends it, and sleep and wake controls; and copy drafts for the DeepSeek Coder, which reuses spans already in the
  conversation (`--suffix-draft`).
- **Lapilli is for V100 cards only**: the build targets compute capability 7.0 and refuses any other with a pointer to
  Basalt, which runs on Blackwell; the server checks the card before it starts the image server.
- **The same speeds**: against v0.9 on the same machine, runs alternated (nine a side where it was close), the 27B,
  DaisyRose-27B, Gemma 4, Inkling 2 Mini, the Flash-Next, Tinfield-1 and the DeepSeek Coder write and read as fast (within
  1 %, or faster), and Hy4-flash writes its long answers 4 % faster. Two of Basalt's new defaults cost on the V100 and stay
  off:
  - Basalt reads a long prompt in chunks of up to 65,536 tokens: for the Flash-Next and Tinfield-1 the larger chunk keeps
    about 7 GB more of RAM locked, for a prompt read only 1.4 % faster past 32,768 tokens. Lapilli keeps 32,768;
    `--prefill auto:65536` asks for the larger chunk.
  - Hy4-flash keeps v0.9's drafting: without Basalt's copy drafts it writes code 2.9 % and long answers 3.9 % faster;
    `--suffix-draft 3` turns them on. The DeepSeek Coder keeps them: they do not slow it.
- **The same answers**: Basalt's quality gate (100 chunks against the BF16 reference) gives v0.9's figures to the last digit
  for the 27B, DaisyRose-27B, Gemma 4, Inkling 2 Mini, the Flash-Next and Tinfield-1; Hy4-flash a mean KLD of 0.20753
  instead of 0.21130 (same top-1 token 86.01 % instead of 86.40 %); the DeepSeek Coder within its spread from one run to the
  next.
- **Caches not ported to the V100 are refused** at start: Basalt's new `--kv k8v5` (the 27B and DaisyRose-27B, the
  Flash-Next and Tinfield-1) and the Flash-Next's new `--kv nvfp4`. Neither the page nor the server offers them.
- **Lapilli 0.10.0** in About and `/metrics`.

The previous releases, [v0.9.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.9.0-v100.1), [v0.8.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.8.0-v100.1), [v0.7.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.7.0-v100.1), [v0.6.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.6.0-v100.1), [v0.5.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.5.0-v100.1) and [v0.4.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.4.0-v100.1), stay available.

## What's new in v0.9

- **See your conversations and images on every device.** About, **Page settings**, **Keep conversations and images on the
  server**: off by default (each browser keeps its own, as before); on, the server keeps the page's conversations and the
  Images tab's gallery, and the PC, the phone, any device that opens the page sees the same within a second: it can go on with
  any conversation, and open, save or delete any image or video (the server keeps each one made from the page as its job
  finishes, with a thumbnail it makes). Each browser's own join the server's when it is turned on; turned off, each browser
  goes back to its own and the server keeps its files
  ([docs/running.md](docs/running.md#the-pages-conversations-and-images-in-each-browser-or-kept-by-the-server)).
- **A continued conversation is fast again by default**: a turn continued from the cache reads only its new tokens, 1.2 to
  1.4 s faster than v0.8 after about 9,000 tokens (Gemma 4 1.9 s instead of 3.2, the 27B 1.6 s instead of 2.7, DaisyRose-27B
  1.6 s instead of 2.8); its answer can then differ in the last bits from the same conversation read from the start. v0.8's
  bit-for-bit resume is an option, `--exact-resume`, now for Inkling 2 Mini too (see [Measured details](#measured-details)).
- **Remove a model from the page**: About, **Models**, **Remove** deletes a pack of the model folder after asking, once the
  server has let go of it ([docs/configuration/models.md](docs/configuration/models.md#downloading-models-from-the-page)).
- **The same speeds**: against v0.8 on the same day, runs alternated, Gemma 4, the 27B, DaisyRose-27B, Hy4-flash and the
  DeepSeek Coder write their first turn as fast, Inkling 2 Mini 3.5 % faster (the copy of a turn's checkpoint to RAM now waits
  for the answer's end), and every one reads a full prompt as fast; the Flash-Next and Tinfield-1 keep v0.8's path.
- **About tells only what the server said**: the image input read "no" for a second at the page's start; it reads
  "reading…" until the server answers.
- **Lapilli 0.9.0** in About and `/metrics`.

## What's new in v0.8

- **Gemma 4 26B A4B on one V100**, the eighth model: Google's mixture of experts with image input, its full 262,144-token
  context on one 32 GB card. **106** tokens/s with its drafter on a conversation, 109 on structured output; 699 tokens/s
  reading 16K. Its FP8 matrices run as Q8_0 blocks (a V100 has no FP8), its window attention and its prompt on Volta paths.
  See [Gemma 4 26B A4B](#gemma-4-26b-a4b-on-one-v100).
- **A conversation continued from the cache gives the same answer as read from the start**, bit for bit, for Gemma 4, the
  27B and DaisyRose-27B: the server keeps each turn's checkpoint where a read from the start cuts a chunk, so a turn reads
  again up to one chunk (2,048 or 4,096 tokens; about 1.2 s more in the measured case). The other five can still go on
  differently: see [Measured details](#measured-details).
- **Download the models from the page.** About, **Models**, lists the eight packs this fork measured. **Download** gets one,
  builds it when it is made here (DaisyRose-27B, Tinfield-1, the DeepSeek Coder), checks it byte for byte against the pack
  measured, and adds it to the list without a restart; each step says its speed and the time left. See
  [Downloading models from the page](docs/configuration/models.md#downloading-models-from-the-page).
- **The Images API's address** in About, beside the chat API's.
- **CPUs without AVX2**: the experts' CPU tier runs on a CPU with AVX alone, from Igorxp5's pull request. Not tried here
  (this machine has AVX2); its tests check every entry point on such a CPU.
- **Basalt 0.6.0 and after** (`main` at `148bc449`, 437 upstream commits since v0.7's base): the fork follows upstream again,
  every Volta path kept, with Lapilli v0.7's defaults on two V100s (no `--gpu-mode` needed; the Flash-Next's prompt shares its
  experts with the second card as in v0.7).
- **Inkling 2 Mini** refuses `--kv nvfp4` on a V100 at the start: its windows of two rows or more came out non-finite there.
- **The same results**: the 27B, DaisyRose-27B, the Flash-Next and Tinfield-1 give v0.6's accuracy figures to the last digit;
  Inkling 2 Mini, Hy4-flash and the DeepSeek Coder move by a few thousandths with upstream's changes. Against v0.7 on the same
  day, three runs each, the speeds are the same within ±2 %; Inkling 2 Mini writes 1 to 2 % slower.
- **The parity tests a V100 cannot run say so**: ten of upstream's GPU tests skip there with their reason instead of failing,
  and a new one checks Gemma 4's window products on a V100 (see [Measured details](#measured-details)).
- **Lapilli 0.8.0** in About and `/metrics`.

## What's new in v0.7

<p align="center"><img src="docs/img/lapilli-models.png" alt="The Models card in About: the seven recommended packs on one server, the Flash-Next loaded, Use beside each of the others" width="600"></p>

- **Switch models from the page.** A server started with a config file that lists several packs
  ([docs/configuration/models.md](docs/configuration/models.md#on-two-v100s)) shows them in About, in the new **Models** card,
  one row each: its state, its context and what it reads. **Use** switches to a model: the server unloads the one running,
  then loads the other, and requests wait meanwhile. **Unload** frees the running model's memory on the GPUs; **Load** brings
  it back. Load and Unload are an idea from Igorxp5's fork, adapted here.
- **The page in English or French.** English by default; **Français** in About, **Page settings**, switches it, and the
  browser keeps the choice. About 900 texts in both languages; what the model writes is not translated.
- **A long conversation keeps its text.** The page's **Room kept for the next response** setting now defaults to **Longest
  response, text only**: the thinking adapts to the room left, and the conversation is summarized only when its text no
  longer fits.
- **A container image for the V100**, from wzcl1: the `Dockerfile` builds on CUDA 12.6.3 for sm_70 (CUDA 13 no longer builds
  for Volta).
- **The same engine as v0.6**: the programs in the archive are those of v0.6.0-v100.1, so its accuracy and speed figures
  hold. About and `/metrics` give Lapilli 0.7.0.

## What's new in v0.6

- **Two new model families on Volta.** **Hy4-flash** on two V100s: its MLA prompt attention on the tensor cores, the second
  card's expert rows summed in FP16 before they cross the bus, the experts' L2 read-ahead off on a card with a small L2.
  **Inkling 2 Mini** on one V100: its DSpark drafter on V100, its prompt attention on the tensor cores, the same quality as
  upstream on an RTX 5090.
- **Fine-tunes, converted in minutes** with Basalt's own converter: DaisyRose-27B from its NVFP4 checkpoint, Tinfield-1 from
  its GGUF with the Flash-Next pack's drafter and vision.
- **The 27B reads long prompts faster**: +43% at 16K, from FP16 products on the tensor cores (an idea from
  [ninfer-v100-fast](https://github.com/ddominet/ninfer-v100-fast), Apache 2.0). At the end of its context, it now stops writing
  instead of failing.
- **Images and video**: the Images tab, with `sd-server` as a second engine on the same cards, and its models installed from
  the tab with one click (see [Images and video](#images-and-video)).
- **Engine settings in the page** (About): the context length and the image input, kept for each model file and applied by
  restarting the engine.
- **A long conversation goes on**: when it nears the end of the context, the page leaves earlier thinking out, or replaces
  the oldest turns by a summary; a response that the context cuts goes on in its bubble (**Continue**), as in llama.cpp's
  page. The server continues a conversation that ends with an assistant message (`--prefill-assistant`, on by default).
- **"This page was updated"**: the page says when the server's files are newer than the ones it runs.
- **Basalt 0.5.6**: the fork follows upstream `main` again (515 upstream commits since v0.5's base), with every
  Volta path kept.
- **From the community**: koldfrontier's two fixes, a vision test that builds with CUDA 12.8 and gcc 14.3, and the
  converter's dry run that no longer stops at the `hc8` section.
- **Lapilli's own version**: the About tab and `/metrics` give Lapilli's number (0.6.0) beside Basalt's (0.5.6).

## Tested by the community

People tested Lapilli on their own machines and shared everything. Their figures, as they reported them:

| | Machine | What they ran | Their results |
|---|---|---|---|
| **[nebod99](docs/community/one-v100-pcie-linux.md)** | 1 × V100 PCIe 32 GB, Linux (CUDA 12.6.3 in Docker), i9-10940X, 96 GB | v0.4, Qwen3.8-Flash-Next `IQ3_S`, a 7,242-token prompt, thinking on | **100.9 tokens/s** at 128K context (Strata: 55.6), first token **8.7 s** (22.6); on 2,500+ questions, the same quality as Strata |
| **[ildargiv](docs/community/v100-16gb-linux.md)** | 1 × V100-SXM2 **16 GB**, Ubuntu 22.04, Ryzen 5 5600G, 96 GB | v0.4, Qwen3.8-Flash-Next `IQ3_XXS`, the first 16 GB card | **67.8 / 76.0 / 70.4 tokens/s** writing after 1K / 8K / 32K prompts; prompt reading 497 / 1,033 / 1,174 tokens/s; a stable 16 GB setup |
| **[Csavoldi](docs/community/inkling2-mini.md)** | 2 × V100 PCIe 32 GB, one in use | **Inkling 2 Mini** ported onto Lapilli: upstream Basalt v0.5.5 merged with the Volta paths | **69 tokens/s** writing (60.5 at 42K, 44.4 at 165K); prompt 850 tokens/s; 512K context; 5/5 top-1 against llama.cpp |
| **[koldfrontier](docs/community/two-v100-pcie-linux.md)** | 2 × V100 32 GB, both in use, Ubuntu 26.04, 2 × Xeon Gold 6138, 192 GB | v0.4 and v0.5, Qwen3.8-Flash-Next fine-tunes at Q5_K, two 262K slots | v0.4: two requests at once **69.8 tokens/s each** (Strata: 52.0), longest stall beside a 109K prompt **0.19 s** (7.0); one request 76 (Strata: 86); v0.5 the same speed as v0.4; peer access byte-exact on this board |
| **[nkhaooat](docs/community/three-engines-two-v100-pcie.md)** | 2 × V100 PCIe 32 GB (Gen3 x8, peer access on), Ryzen 9 7945HX3D, 96 GB, Linux | v0.5, Qwen3.8-Flash-Next `UD-Q4_K_XL`, 262K context, two slots, against Strata and sFNX on 966 graded trials | the same quality as the two others (860 passes; Strata 864, sFNX 858); **146.2 tokens/s** on edits and **117.6** on code (sFNX 107.7 / 101.3, Strata 59.5 / 77.1); prompt reading 1,453 tokens/s at 35.8K (sFNX 2,060) |
| **[igorxp5](docs/community/one-v100-avx-only-xeon.md)** | 1 × V100 PCIe 32 GB, 2 × Xeon E5-2660 v2 (**no AVX2**, no FMA), 112 GB over 2 NUMA nodes (48 + 64 GB, 3 of 4 channels on one), Linux | v0.7 with the AVX1 CPU expert kernels, Qwen3.8-Flash-Next `UD-IQ3_XXS`, int8 KV, 66K context | the CPU expert tier runs on a CPU without AVX2, where the engine refused to start: **135.7 tokens/s** writing (conv 97.5 / struct 159.4 / prose 83.6), prompt reading 1,107 / 1,110 tokens/s at 16K / 64K, one card at 250 W |

Thank you, nebod99, ildargiv, Csavoldi, koldfrontier and nkhaooat. Lapilli had only ever run on one machine; you took it to
Linux, to a single card, to a 16 GB V100, to a new model and to PCIe pairs with peer access on, measured it carefully against
other engines and wrote down what others need to do the same. Every V100 owner benefits from your work.

## Quick start (Windows)

1. Download `lapilli-v100-v0.10.0-v100.1-windows-x64.zip` from the [releases](https://github.com/chris83-dev/lapilli-v100/releases)
   and unzip it. It holds `bin\` (`basalt`, `basalt-bench`, `basalt-probe`, `basalt-vision`, and `sd-server`, `sd-cli` for
   the Images tab), the server, the page, `data\`,
   `docs\`, `requirements.txt` and the licences, built for the six model families; like Basalt's archives, no CUDA libraries
   and no Python environment.
2. Install an NVIDIA driver that supports CUDA 12.6 (tested: 561.17), the CUDA 12 runtime libraries on the `PATH`
   (`cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`: the CUDA Toolkit 12.6 to 12.9 installs them) and the Microsoft
   Visual C++ 2015-2022 Redistributable (x64).
3. Create the Python environment at the archive's top directory: `py -3 -m venv .venv` then
   `.venv\Scripts\pip install -r requirements.txt`.
4. Download a pack and start the server with its command (see [Recommended models](#recommended-models)), then open
   `http://127.0.0.1:8080/`. The Images tab is there from the start: install a model from it.

## Requirements

- One or more NVIDIA V100 GPUs: one 32 GB card for the 27B, DaisyRose-27B and Inkling 2 Mini; two for the DeepSeek Coder, the
  Flash-Next, Tinfield-1 and Hy4-flash as measured. Tested by users: V100 PCIe 32 GB cards, alone and in pairs, and one
  V100-SXM2 16 GB with the Flash-Next (see [Tested by the community](#tested-by-the-community)).
- Windows 10 or 11 x64, or Linux (run by users with CUDA 12.6.3 in Docker, on Ubuntu 22.04, and on Ubuntu 26.04 with CUDA
  12.8; the build steps below are for Windows).
- CUDA Toolkit 12.6 to 12.9 (CUDA 13 dropped Volta), the Visual Studio 2022 Build Tools (C++), CMake 3.24+, Python 3.10+.
- System RAM and a fast SSD for the experts that do not fit in VRAM. Tested with 96 GB of RAM.
- For the Images tab: room on the disk for its models (13 to 40 GB each); the Windows archive includes `sd-server`, and the tab
  installs `ffmpeg` for the videos (on Linux: build `sd-server` and install `ffmpeg`, see [docs/images.md](docs/images.md)).

## Build

From an *x64 Native Tools Command Prompt for VS 2022*:

```bat
git clone https://github.com/chris83-dev/lapilli-v100 lapilli && cd lapilli
cmake -S . -B build70 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared ^
  "-DBASALT_MODELS=qwen4exp;deepseek41;qwen35;hy4flash;inkling2;gemma4"
cmake --build build70
py -3 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

The executables land in `bin\`, built for the six model families of the eight models in [The models](#the-models)
(DaisyRose-27B and Tinfield-1 are fine-tunes of the 27B and the Flash-Next). `-DBASALT_MODELS` is required since
Basalt 0.6.0: a shorter list such as `qwen4exp;qwen35` builds fewer, and `all` also builds Qwen3.6-35B-A3B and
ERNIE-5.5-Flash, not tested on V100. A full build of the six model families, tests included, took 1 hour 18 minutes on a
24-core i9-14900K with 8 parallel jobs. `-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared` avoids a duplicate `cudart` at link time on Windows.
`-DBUILD_TESTING=ON` adds the parity tests (`ctest --test-dir build70 -L gpu`). On Linux, users built it with the same CMake
options (see their reports).

## What changed from Basalt

- **Build**: compute capability 7.0 only, the default (any other is refused, with a pointer to Basalt), with CUDA 12.6
  to 12.9 (CUDA 13 dropped the V100).
- **A compatibility layer** (`include/basalt/kernels/volta_compat.cuh`): the newer PTX instructions the engine uses
  (`cp.async`, `ldmatrix`, the `mma` shapes of Turing and Ampere, tf32 and bf16 conversions) get a correct sm_70 equivalent,
  and `griddepcontrol` and the L2 prefetch become no-ops, so the kernels compile and run right on a V100. The kernels that
  need thread-block clusters get V100 versions without them.
- **V100 paths for the hot kernels**: llama.cpp's dp4a path for the quantized prompt products, and their NVFP4 version on
  Volta's tensor cores with the same bits; FP16 tensor-core products for the 27B's long prompts; int8 prompt attention on the
  V100 tensor cores (`mma.m8n8k4`, from Strata); the prompt attention of the 27B, Inkling 2 Mini and Hy4-flash on WMMA;
  hyper-connection reads, the router, the decode experts and the GDN recurrence rewritten for Volta; Inkling's DSpark drafter
  on V100; the DeepSeek indexer without clusters; the expert exchange between two cards tuned for V100.
- **Peer-to-peer access is off by default on Volta**: on the test machine, direct copies between the two V100s returned wrong
  data. The copies go through the host instead. `BASALT_PEER_NO_P2P=0` turns peer access back on, at your own risk. Two users
  run it on with PCIe pairs after a byte-exact test passed on their boards (see koldfrontier's and nkhaooat's reports): run
  such a test before you turn it on.
- **Server**: the exact resume of a follow-up turn (`--exact-resume`); the page's conversations and its gallery kept by
  the server when asked (`/api/conversations/`, `/api/galerie/`); the expert map and the slots' figures on `/metrics` and `/slots`; a
  request's `fit_max_tokens: true` cuts its `max_tokens` to the room the context leaves; a conversation that ends with an
  assistant message continues it; the page's engine settings (`/api/engine-settings`); images and videos through `sd-server`
  (`/api/images`, and `POST /v1/images/generations`).
- **The Lapilli page** at `/`, with its Images tab; Basalt's dashboard at `/dashboard`.

The `BASALT_*` environment variables added by the port are the A/B switches used while measuring it; their defaults are the
best measured on V100, and they are not meant as settings. A few may help: `BASALT_MMQ_HMMA=0` and `BASALT_ATTN_PROMPT=i8`
put the prompt products and the prompt attention back on their v0.4 paths if a new path misbehaves on your card;
`BASALT_DENSE_HGEMM=0` puts the 27B's long prompts back on the v0.5 path; `BASALT_MULTI_V70=0` turns off the DeepSeek's faster
Q5_K layout (and `auto` turns it on for the other models).

## Not tested

NVLink with peer access on; the models other than the Flash-Next, and the Images tab, on Linux; packs other than those above
(and `IQ3_S`, `IQ3_XXS` and fine-tunes of the Flash-Next, run by users); the `MX8` pack of Inkling 2 Mini;
Gemma 4 26B A4B's accuracy against its BF16 (no reference here); ERNIE-5.5-Flash and upstream's other models
not listed above; NVFP4 packs of the Flash-Next family; the GDN mixer split between two cards that are not alike; Inkling 2
Mini's DFlash 2 drafter; a CPU without AVX2 (the AVX1 path, Igorxp5's).

## Support

This fork is shared as is, in the hope that it helps other V100 owners. There is no promise of support or updates. Issues
may be read, but may not get an answer.

## Credits and license

MIT, like Basalt ([LICENSE](LICENSE)). Lapilli stands on the work of others:

- [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (MIT): the engine, its model families and the expert
  map's console.
- [Strata](https://github.com/Niko1221/Strata) by Niko1221 and the Strata contributors (MIT): Basalt's origin, and the V100
  prompt-attention kernel used here.
- [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (MIT): the dp4a prompt products; its page's compaction and
  **Continue**, which the Lapilli page follows.
- [ninfer-v100-fast](https://github.com/ddominet/ninfer-v100-fast) by ddominet (Apache 2.0, after geoffwatts' ninfer-v100 and
  Neroued's ninfer): the idea of the 27B's FP16 prompt products.
- [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) by leejet (MIT): the `sd-server` of the Images tab.
- The models' authors (Qwen, DeepSeek, Tencent, Thinking Machines Lab, RadixArk, badtheorylabs, Wan-AI, Lightricks), and the
  packs and files: [ISTA-DASLab](https://huggingface.co/ISTA-DASLab) (the 192-expert Coder),
  [Unsloth](https://huggingface.co/unsloth) (the DSpark drafter, LTX-2.3 and other files in GGUF),
  [z-lab](https://huggingface.co/z-lab) (DFlash 2), lightx2v (the Lightning LoRA), leejet, QuantStack, city96 and
  mradermacher (GGUF files), jesdga (the Basalt packs).
- [marked](https://github.com/markedjs/marked) (MIT): the chat page's text formatting. Geist font (SIL Open Font License).

Every notice is in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Basalt's own README, with its models and documentation, is at
[github.com/jesdga95/basalt](https://github.com/jesdga95/basalt); this repository's `docs/` is Basalt's documentation, written
for Blackwell, with Lapilli's own pages added (the Images tab, the community's reports).

French: [README.fr.md](README.fr.md).
