<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/lapilli-banner-dark.png">
    <img src="docs/img/lapilli-banner-light.png" alt="Lapilli: Basalt on NVIDIA V100 GPUs. Qwen4-35B-A3B, Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash, Mistral 5 Nano, Qwen3.6-35B-A3B, Qwen3.8-27B, Hy4-flash, Inkling 2 Mini, Gemma 4 26B A4B, DaisyRose-27B, Tinfield-1, images and video, voice" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/chris83-dev/lapilli-v100/releases"><img src="https://img.shields.io/github/v/release/chris83-dev/lapilli-v100?label=release&color=c2410c" alt="Latest release"></a>
  <img src="https://img.shields.io/badge/GPU-NVIDIA%20V100%20%C2%B7%20sm__70-76b900" alt="GPU: NVIDIA V100, sm_70">
  <img src="https://img.shields.io/badge/CUDA-12.6%20to%2012.9-0b6bcb" alt="CUDA 12.6 to 12.9">
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux-57534e" alt="Platforms: Windows and Linux">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-57534e" alt="License: MIT"></a>
  <a href="https://www.reddit.com/user/Fit-Blueberry-5390/"><img src="https://img.shields.io/badge/Reddit-Lapilli-ff4500?logo=reddit&logoColor=white" alt="Lapilli on Reddit"></a>
</p>

<p align="center">
  <b>Your V100 isn't done yet.</b><br>
  A port of <a href="https://github.com/jesdga95/basalt">Basalt</a> to Volta (compute capability 7.0), with a chat page,
  a voice, images and video, and a live monitor.<br>
  News, questions and your own figures: <a href="https://www.reddit.com/user/Fit-Blueberry-5390/"><b>Lapilli on Reddit</b></a>
</p>

<p align="center">
  <a href="#what-makes-it-fast-on-a-v100">Speed</a> ·
  <a href="#the-models">Models</a> ·
  <a href="#quick-start-windows">Quick start</a> ·
  <a href="docs/recommended-models.md">Downloads</a> ·
  <a href="#whats-new-in-v018">What's new</a> ·
  <a href="#images-and-video">Images and video</a> ·
  <a href="#the-voice">Voice</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#tested-by-the-community">Community</a> ·
  <a href="#build">Build</a> ·
  <a href="README.fr.md">Français</a>
</p>

Upstream Basalt targets Blackwell (sm_120) only. Lapilli is for V100 cards only (sm_70): for a Blackwell card, use Basalt. One
`basalt.exe` runs eight of Basalt's eleven model families on V100 cards, and fine-tunes of them made with Basalt's own converter;
the server keeps Basalt's OpenAI and Anthropic APIs and serves the Lapilli page at `/` (Basalt's dashboard moves to
`/dashboard`). The page's **Images** tab (a framed landscape) draws, edits and films, with sound, through
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)'s `sd-server`, on the same cards. And you can talk to
the model and hear it answer ([The voice](docs/voice-overview.md#the-voice)).

*Lapilli are the small fragments a volcano throws out: small pieces of basalt.*

> Based on Basalt 0.11.0 (`14a54d72`, December 22, 2026).
> Provided as is, without support (see [Support](#support)).

## What makes it fast on a V100

**A port, not just a rebuild.** Basalt is written for Blackwell. A V100 has no FP4, FP8, INT8 or BF16 tensor cores, only FP16 ones, and 6 MB
of L2 cache. The newer instructions Basalt uses have a correct equivalent here, or a kernel that does without them, and the kernels that set
the speed have versions written for this card. On one V100, 217 of the 276 GPU parity tests pass, and none fails: the 59 others test kernels
for newer cards and are skipped. Each release is measured against the one before, for speed and for accuracy, on our two cards.

**Compute**

- **NVFP4 without FP4 cores.** The 4-bit weights are read as they are and decoded exactly, into FP16 for the tensor cores or into INT8 for
  integer dot products.
- **Prompts on the FP16 tensor cores**: products, experts and attention. Qwen4-35B-A3B reads a 4K prompt at 5,166 tokens/s on one card.
- **Experts read once.** On a V100, reading an expert's weights is nearly the whole cost: the tokens of a window that chose the same expert
  share one read. When the Flash-Next reads a prompt, up to 192 experts of a layer are computed in one launch.
- **INT8 attention on the same cores.** With an INT8 cache, Inkling 2 Mini read its prompts about three times as fast once its attention ran
  there (v0.13, Andrew Leech's work).
- **The recurrent state, sixteen tokens at a time.** When a prompt is read, the Gated DeltaNet layers update their state with matrix
  products for the tensor cores. With this and products that read the pack's own blocks, Qwen3.8-27B reads a message of 200 tokens in 215 ms
  instead of 310.
- **Kernels that stay in the cache.** Weights are read with a hint that makes them the first to leave the L2, so the code of the next
  kernels stays there. Inkling 2 Mini wrote a conversation 11% faster with it.

**Memory and execution**

- **Drafts that pay.** Each model has its drafter (MTP, DFlash 2, DSpark...), and a chain of drafts stops when one more is not worth its
  time. Over eight prompts, Qwen4-35B-A3B writes 146 tokens/s with its drafter and 98 without. With the models of one card, the text is the
  one written without drafts, letter for letter ([measured](docs/benchmarks.md#the-answers-dont-change)).
- **CUDA graphs.** Decode windows replay captured graphs. With Qwen4-35B-A3B on one card, the card picks the experts itself, with no round
  trip to the processor.
- **Models larger than the cards.** Experts that do not fit stay in RAM, where the processor computes part of them, and a large token table
  stays on the SSD. DeepSeek-V4.1-Flash Coder, a pack of 192 GB of which about 110 are that table, writes code at 103 tokens/s on two V100s.
- **One card or several.** The other cards hold experts (`peer`), layers (`split`) or an engine each (`pool`). With the Flash-Next on two
  cards, a long prompt goes through the layers as two halves, one step apart: one computes while the data of the other is on its way. With
  the rest of v0.16, it read its prompts 2.0 to 2.3 times as fast as with v0.14.
- **Several answers in one window**, when you ask for it (`--max-running`, or *Requests served at once* in the page). Qwen4-35B-A3B on one
  card: about 147 tokens/s for one answer, 220 in all for four. It reads a long prompt in pieces, between the windows of the others.
- **A K/V cache that grows with the conversations**, under Linux. Under Windows, a V100's driver has no virtual memory management: there,
  each conversation being served has its whole context from the start.

**What it does not do:** no tensor parallel, nothing made for NVLink, nothing tuned for four cards and more, and no card set aside for
prompts. Our two V100s are on PCIe, without NVLink: we work on what we can measure.

**[How Lapilli runs on a V100](docs/v100.md)**: all of it, what each part brought, and what was tried and left out.

## The models

| | GPUs | Pack | Writing speed | Prompt reading | Quality against BF16 |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B**<br><sub>35B mixture of experts, 3B active</sub> | **1&nbsp;×&nbsp;V100** | 45.4 GB, the official pack, or its [GPTQ version](docs/recommended-models.md#qwen4-35b-a3b-on-one-v100) | **147** tokens/s with its drafter on a conversation, 186 on structured output | 5,166 tokens/s at 4K, 5,071 at 16K, 4,946 at 32K | KLD 0.08923, same top‑1 92.85% (its conversation suite); GPTQ: 0.07022, 93.68% |
| **Qwen3.6-35B-A3B**<br><sub>35B mixture of experts, 3B active</sub> | **1&nbsp;×&nbsp;V100** | 22.6 GB, the official pack | **303** tokens/s with its drafter on a conversation, 497 on structured output | 7,047 tokens/s at 4K, 5,976 at 16K, 4,949 at 32K | KLD 0.01218, same top‑1 96.79% (its conversation suite) |
| **Qwen3.8-27B**<br><sub>dense, NVFP4</sub> | **1&nbsp;×&nbsp;V100** | 21 GB, the official pack | **93** tokens/s with its drafters on a conversation, 233 on structured output | 1,333 tokens/s at 4K, 1,225 at 16K, 1,096 at 32K | KLD 0.02286, same top‑1 93.45% |
| **Inkling 2 Mini**<br><sub>26B mixture of experts</sub> | **1&nbsp;×&nbsp;V100** | 19.7 GB, the official `DQ8` pack | **138** tokens/s with its DSpark drafter on a conversation, 264 on structured output; **150** and 259 with DFlash 2 | 2,979 tokens/s at 4K, 2,689 at 16K, 2,435 at 32K | KLD 0.00290, same top‑1 97.82% |
| **DaisyRose-27B**<br><sub>a fine-tune of the 27B</sub> | **1&nbsp;×&nbsp;V100** | 23.7 GB, [converted](docs/recommended-models.md#daisyrose-27b-a-fine-tune-of-the-27b-on-one-v100) | **73** tokens/s with its drafter on a conversation, 204 on structured output | 1,343 tokens/s at 4K, 1,229 at 16K, 1,096 at 32K | KLD 0.02474, same top‑1 92.24% |
| **Gemma 4 26B A4B**<br><sub>mixture of experts, image input</sub> | **1&nbsp;×&nbsp;V100** | 18.4 GB, the official pack | **221** tokens/s with its drafter on a conversation, 351 on structured output | 4,592 tokens/s at 4K, 3,842 at 16K, 3,151 at 32K | KLD 0.03057, same top‑1 96.17% (its conversation suite) |
| **DeepSeek-V4.1-Flash Coder**<br><sub>192 experts, IQ2_XXS</sub> | 2&nbsp;×&nbsp;V100 | 192 GB, [converted](docs/recommended-models.md#deepseek-v41-flash-coder-on-two-v100s) | **103** tokens/s on code, 71 on prose, with its DSpark drafter | 719 tokens/s at 4K | no BF16 reference for this pack ([the details](docs/measured-details.md#measured-details)) |
| **Qwen3.8-Flash-Next**<br><sub>mixture of experts</sub> | 2&nbsp;×&nbsp;V100 | 115 GB, `UD-Q4_K_XL` | **152** tokens/s on a long answer with reasoning, 107 on a short one | 3,008 tokens/s at 4K, 3,547 at 16K, 3,438 at 32K | KLD 0.04929, same top‑1 92.73% |
| **Tinfield-1**<br><sub>a fine-tune of the Flash-Next</sub> | 2&nbsp;×&nbsp;V100 | 115 GB, [converted](docs/recommended-models.md#tinfield-1-a-fine-tune-of-the-flash-next-on-two-v100s) | **151** tokens/s on a long answer with reasoning, 113 on a short one | 3,012 tokens/s at 4K, 3,496 at 16K, 3,407 at 32K | against the Flash-Next's BF16: KLD 0.04900, same top‑1 92.82% |
| **Mistral 5 Nano**<br><sub>95B mixture of experts, 7B active, image input</sub> | 2&nbsp;×&nbsp;V100 | 59.2 GB, the official pack | **142** tokens/s with its drafter on a conversation, 559 on structured output | 4,063 tokens/s at 4K, 4,057 at 16K, 3,917 at 32K | KLD 0.00539, same top‑1 97.34% (21 conversations of its suite) |
| **Hy4-flash**<br><sub>220B, 12B active</sub> | 2&nbsp;×&nbsp;V100 | 159 GB, the official pack | **81** tokens/s on a long answer with reasoning, 90 on code | 507 tokens/s at 4K, 837 at 16K | KLD 0.20921, same top‑1 86.22% |

Measured on one machine: 2 × V100-SXM2 32 GB at their default 300 W power limit (on PCIe 3.0 x16 and x4 links, [peer-to-peer
off](docs/changed-from-basalt.md)), Intel Core i9-14900K, 96 GB of RAM, Windows 10, CUDA 12.6, NVIDIA driver 561.17, the packs on NVMe SSDs (DFlash 2's
and Mistral 5 Nano's on a SATA SSD). Measured on December 27 and 28, 2026, with the build from this repository, one model after
the other, v0.17 beside it: the two versions one after the other, now one first, now the other. A second session, in the other
order, measured Qwen3.8-27B, DaisyRose-27B, the writing of Tinfield-1 and the writing of Hy4-flash: these speeds are the mean of
the two, the others one session's. v0.17's `basalt-bench` figures of the same days are in [What's new in
v0.18](docs/whats-new/v0.18.md#whats-new-in-v018). Mistral 5 Nano, new in v0.18, was measured alone, its quality on 21 conversations of its suite. The
writing speeds of the DeepSeek Coder, the Flash-Next, Tinfield-1 and Hy4-flash are measured through the server, after a warm-up:
the median of three answers, of two for a long one. The other speeds are `basalt-bench`'s: the mean of its second and third
runs, without the first, a cold one. Quality is Basalt's own gate (`basalt-bench --kld 100`: 100 chunks through the decode path,
against the BF16 reference; for Qwen4-35B-A3B, Qwen3.6-35B-A3B and Gemma 4, `--quality` on upstream's suite of 417
conversations). For the Flash-Next and Hy4-flash that run sets how their experts move (`--adapt-fixed`, `--diag-tier-frozen`),
so that the figure repeats from run to run; Tinfield-1's moves a little. Tinfield-1 has no BF16 reference of its own: against
the Flash-Next's, its figure measures how far it is from the Flash-Next in BF16, its fine-tuning included.

## The page

The server has a page of its own, in English or in French: conversations, kept in your browser or, if you choose, on the server; pictures and
videos; the voice; a live monitor; and the engine's main settings.

<p align="center"><img src="docs/img/lapilli-chat.png" alt="The Lapilli chat page: a question, the collapsed reasoning and the formatted answer with its table" width="720"></p>

<details><summary><b>The Monitor, a phone, About, the engine's settings and the experts</b></summary>

<p align="center"><img src="docs/img/lapilli-monitor.png" alt="The Monitor while the model writes: its status, the writing speed, both V100s and the CPU" width="600">&nbsp;&nbsp;<img src="docs/img/lapilli-phone.png" alt="The chat page on a phone" width="178"></p>
<p align="center"><img src="docs/img/lapilli-about.png" alt="The About window: the page's settings with Keep conversations and images on the server turned on, and what the server keeps" width="860"></p>
<p align="center"><img src="docs/img/lapilli-settings.png" alt="The Engine settings section of the Flash-Next: the context length, the image input, the drafts and the same text every time, kept for each model" width="600"></p>
<p align="center"><img src="docs/img/lapilli-experts.png" alt="The Experts tab: all 24,576 experts of the Flash-Next, by where they are kept and how much they are used" width="860"></p>
<p align="center"><sub>The chat page and the same page on a phone, with Qwen3.8-Flash-Next on two V100s; a picture made by Qwen Image
2.1 Turbo and a video with its sound made by LTX-2.3, in the Images tab; the Monitor (the tab with a pulse line) and the Experts tab
(three hexagons), all 24,576 experts of the Flash-Next, while it writes code; the About window (the ⓘ button at the end of the
tabs), with the conversations and the images kept on the server; the Flash-Next's Engine settings. Screenshots of this build. The
page is in English or in French (About, <b>Page settings</b>).</sub></p>

</details>

## Quick start (Windows)

<a name="prebuilt-archive-windows"></a><a name="run"></a>

1. Download `lapilli-v100-v0.18.0-v100.1-windows-x64.zip` from the
[releases](https://github.com/chris83-dev/lapilli-v100/releases) and unzip it. It holds `bin\` (`basalt`, `basalt-bench`,
`basalt-device`, `basalt-vision`, `sd-server` and `sd-cli` for the Images tab, `speech` for the voice), the server, the page,
`data\`, `docs\`, `pyproject.toml` and `uv.lock`, and the licences, built for the eight model families; like Basalt's archives, no CUDA
libraries and no Python environment.
2. Install an NVIDIA driver that supports CUDA 12.6 (tested: 561.17), cuBLAS 12 on
the `PATH` (`cublas64_12.dll`, `cublasLt64_12.dll`: the CUDA Toolkit 12.6 to 12.9 installs it; the CUDA runtime is linked into the
programs) and the Microsoft Visual C++ 2015-2022 Redistributable (x64) for the Images tab and the voice.
3. Create the Python environment at the archive's top
directory with [uv](https://docs.astral.sh/uv/getting-started/installation/): `uv sync` (it installs a Python 3.12-3.14 when the
machine has none), then `bin\basalt doctor` checks the driver, the cards, cuBLAS and the Python packages.
4. Download a pack and start the server with its
command (see [Recommended models](docs/recommended-models.md#recommended-models)), then open `http://127.0.0.1:8080/`. The Images tab is there from
the start: install a model from it. The voice is in About: turn it on there ([step by step](docs/voice-tutorial.md)).

## Requirements

- One or more NVIDIA V100 GPUs: one 32 GB card for Qwen4-35B-A3B, Qwen3.6-35B-A3B, the 27B, DaisyRose-27B, Inkling 2 Mini
  and Gemma 4 26B A4B; two for the DeepSeek Coder, the Flash-Next, Tinfield-1, Mistral 5 Nano and Hy4-flash as measured. Tested by users:
  V100 PCIe 32 GB cards, alone and in pairs, V100-SXM2 32 GB cards, two and three, one V100-SXM2 16 GB and four with NVLink,
  with the Flash-Next, Qwen4-35B-A3B, Gemma 4 or Inkling 2 Mini (see [Tested by the community](#tested-by-the-community)).
- Windows 10 or 11 x64, or Linux (run by users in Docker with CUDA 12.6 (once on Linux Mint 22.3), on Ubuntu 22.04, on Ubuntu
  26.04 with CUDA 12.8 or 12.9 and on Debian 13 with CUDA 12.9; the build steps below are for Windows).
- CUDA Toolkit 12.6 to 12.9 (CUDA 13 dropped Volta), the Visual Studio 2022 Build Tools (C++), CMake 3.24+, Ninja, and
  [uv](https://docs.astral.sh/uv/getting-started/installation/) for the server's Python environment (it installs Python 3.12-3.14).
- System RAM and a fast SSD for the experts that do not fit in VRAM. Tested with 96 GB of RAM. The Qwen4, the Flash-Next,
  Tinfield-1, the DeepSeek Coder and Hy4-flash also read a table from the pack at every token (the Qwen4's n-gram table,
  the Flash-Next's per-layer token table, the DeepSeek's and Hy4-flash's engram tables). Under Linux the engine reads it
  straight from the drive, past the file cache (`--ple-io direct`, the default), so the drive's speed shows in prompt
  reading; `--ple-io ram` locks the whole table in RAM at start instead, if the RAM can hold it. Under Windows the reads go
  through the file cache ([docs/platforms.md](docs/platforms.md#windows-limitations)).
- For the Images tab: room on the disk for its models (13 to 40 GB each); the Windows archive includes `sd-server`, and the tab
  installs `ffmpeg` for the videos (on Linux: build `sd-server` and install `ffmpeg`, see [docs/images.md](docs/images.md)).
- For the voice: 1 GB on the disk for one language and 4 GB of free RAM, and a microphone on the device whose browser shows the
  page. No second card is needed ([before you start](docs/voice-tutorial.md#before-you-start)).

## What's new in v0.18

<a name="upgrading-from-v017"></a>The same answers as v0.17, at the same speed or faster, and Basalt 0.11.0 underneath.

- **Mistral 5 Nano, on two V100s**: an eleventh model, 95 billion parameters of which about 7 are active, with image input. It writes a
  conversation at 142 tokens/s.
- **The Flash-Next and Tinfield-1 write faster on two V100s**: 98 to 110 tokens/s on a conversation for the first, 98 to 109 for the second.
- **DeepSeek-V4.1-Flash Coder answers sooner**: the first word of a message of 160 tokens after 0.6 s instead of 1.2, of 5,800 tokens after
  7.1 s instead of 9.7.
- **LoRA adapters on the output head** of Qwen4-35B-A3B, the Flash-Next and Tinfield-1, written by duan78.
- **The page can have a port of its own** (`--web-port`), pictures work with several models loaded, and a pause set by another program shows
  on the page.
- **83 defects repaired**, some of them in the engine.

**[Everything new in v0.18](docs/whats-new/v0.18.md)**, with how each figure was measured, and
**[how to upgrade from v0.17](docs/whats-new/v0.18.md#upgrading-from-v017)**.

Earlier versions: <a name="whats-new-in-v017"></a><a name="upgrading-from-v016"></a>[v0.17](docs/whats-new/v0.17.md) · <a name="whats-new-in-v016"></a><a name="upgrading-from-v014"></a>[v0.16](docs/whats-new/v0.16.md) · <a name="whats-new-in-v014"></a>[v0.14](docs/whats-new/v0.14.md) · <a name="whats-new-in-v013"></a>[v0.13](docs/whats-new/v0.13.md) · <a name="whats-new-in-v012"></a>[v0.12](docs/whats-new/v0.12.md) · <a name="whats-new-in-v011"></a>[v0.11](docs/whats-new/v0.11.md) · <a name="whats-new-in-v010"></a>[v0.10](docs/whats-new/v0.10.md) · <a name="whats-new-in-v09"></a>[v0.9](docs/whats-new/v0.9.md) · <a name="whats-new-in-v08"></a>[v0.8](docs/whats-new/v0.8.md) · <a name="whats-new-in-v07"></a>[v0.7](docs/whats-new/v0.7.md) · <a name="whats-new-in-v06"></a>[v0.6](docs/whats-new/v0.6.md)

## Images and video

The page's **Images** tab draws a picture from a prompt, edits your own pictures, and makes videos of up to five seconds,
with their sound for LTX-2.3. It runs stable-diffusion.cpp's `sd-server` on one card, as a second engine: by default the cards hold
one engine at a time, so a picture unloads the chat model and starts `sd-server`, and the next chat message stops it and loads
the chat model again. While it draws, the page shows a rough preview and the time left. A video comes back as an MP4 made by
`ffmpeg`, ready to play in the page.

<p align="center"><img src="docs/img/lapilli-images.png" alt="The Images tab: a picture made by Qwen Image 2.1 Turbo from a prompt" width="390">&nbsp;&nbsp;<img src="docs/img/lapilli-video.png" alt="The Images tab with LTX-2.3 Video: a video with its sound, ready to play" width="462"></p>

| In the page | What it does | On one V100 | License of the model |
|---|---|---|---|
| **Qwen Image 2.1 Turbo** | pictures in 8 steps, and edits from reference pictures | 11.4 s for 1024&nbsp;×&nbsp;1024 | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) |
| **Qwen Image 2.1** | slower and finer, with guidance and a negative prompt | 101 s for 1024&nbsp;×&nbsp;1024 | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) |
| **Qwen Image Edit 2511 Lightning** | edits your pictures in 8 steps | 55 s for 1024&nbsp;×&nbsp;1024 | Apache 2.0 |
| **Qwen Image Edit 2511** | edits your pictures and keeps faces, objects and text as they are | 229 s for 1024&nbsp;×&nbsp;1024 | Apache 2.0 |
| **Wan 2.2 Video** | a video from a prompt, or from a start picture | 276 s for 5 s at 832&nbsp;×&nbsp;480 | Apache 2.0 |
| **LTX-2.3 Video** | a video **with its sound**, from a prompt or a start picture | 59 s for 5 s at 768&nbsp;×&nbsp;512 | [LTX-2 Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2) |

Times from the click to the finished file in the page, the model already loaded (the second job in a row). The first job
after a chat message, or after a change of model, starts `sd-server` and reads the model's files first: 12 s more
for the Turbo, its files on an NVMe SSD.

**The tab installs its models itself.** The Windows archive includes `sd-server`, built for sm_70, and no image model:
choose a model in the tab, accept its licenses, click **Install**. The server downloads its files from Hugging Face, at the
revisions measured here, checks each one by its SHA-256 and puts it in place; a cut download goes on where it stopped. Each
model has its own license, and so do the text encoders some of them use: read them before you use what they make. Sizes,
licenses, the setup by hand (Linux, your own files) and the server's options: [docs/images.md](docs/images.md).

## The voice

Click the microphone in the chat, and talk. It hears when you have finished, answers aloud, and stops when you interrupt it.
What is said is written in the chat as a typed conversation is, and you can go on typing in it.

**[The voice, step by step](docs/voice-tutorial.md)**: from nothing to a conversation, then to your phone, in ten minutes.

<p align="center"><img src="docs/img/lapilli-voice.png" alt="A spoken conversation in the chat: three questions heard and answered, and the orb of the voice while it speaks" width="860"></p>

Everything runs on your machine, beside the chat model, which does not change. The answer starts 0.7 s after your last word, with
Qwen3.6-35B-A3B on one V100, the ear on the other and the voice on the processor. It speaks English and French, follows your voice rather
than the television, and works from a phone. **[All about the voice](docs/voice-overview.md)**: its parts, their licenses, and what each
one was measured at.

## Benchmarks

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench/qwen4-dark.svg"><img src="docs/assets/bench/qwen4-light.svg" alt="Qwen4-35B-A3B on one V100: writing and reading, its official pack and its GPTQ version" width="860"></picture></p>
<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench/a3b-writing-dark.svg"><img src="docs/assets/bench/a3b-writing-light.svg" alt="Qwen3.6-35B-A3B on one V100: writing speed on eight prompts, Lapilli v0.11 against llama.cpp at 250 W and against NInfer's published figures at 200 W" width="860"></picture></p>

Solid bars were measured here, on the same card, with the same client and the same prompts; hatched bars are another
project's own published figures. The comparison with other engines was measured with v0.11, the chart of the two packs of Qwen4-35B-A3B with v0.16; v0.16 against v0.14, model by
model: [against v0.14](docs/benchmarks.md#against-v014). **[All the charts, their tables, their data and
their conditions](docs/benchmarks.md)**, the prompts where another engine is ahead among them · **[How Lapilli runs on a
V100](docs/v100.md)**: what replaces what Blackwell has, what each part brought and what did not help.

## Tested by the community

**[Lapilli on Reddit](https://www.reddit.com/user/Fit-Blueberry-5390/)**: news of each version, your questions and your own figures.

People tested Lapilli on their own machines and shared everything. Their figures, as they reported them:

| | Machine | What they ran | Their results |
|---|---|---|---|
| **[nebod99](docs/community/one-v100-pcie-linux.md)** | 1&nbsp;×&nbsp;V100 PCIe 32 GB, Linux (CUDA 12.6.3 in Docker), i9-10940X, 96 GB | v0.4, Qwen3.8-Flash-Next `IQ3_S`, a 7,242-token prompt, thinking on | **100.9 tokens/s** at 128K context (Strata: 55.6), first token **8.7 s** (22.6); on 2,500+ questions, the same quality as Strata |
| **[ildargiv](docs/community/v100-16gb-linux.md)** | 1&nbsp;×&nbsp;V100-SXM2 **16 GB**, Ubuntu 22.04, Ryzen 5 5600G, 96 GB | v0.4, Qwen3.8-Flash-Next `IQ3_XXS`, the first 16 GB card | **67.8 / 76.0 / 70.4 tokens/s** writing after 1K / 8K / 32K prompts (Strata, another pack with its drafter, one run: 91.4 / 89.3 / 94.6); prompt reading 497 / 1,033 / 1,174 tokens/s; a stable 16 GB setup |
| **[Csavoldi](docs/community/inkling2-mini.md)** | 2&nbsp;×&nbsp;V100 PCIe 32 GB, one in use | **Inkling 2 Mini** ported onto Lapilli: upstream Basalt v0.5.5 merged with the Volta paths | **69 tokens/s** writing (60.5 at 42K, 44.4 at 165K); prompt reading 850 tokens/s on a short prompt (439 at 42K, 211 at 165K); 512K context; 5/5 top‑1 against llama.cpp |
| **[koldfrontier](docs/community/two-v100-pcie-linux.md)** | 2&nbsp;×&nbsp;V100 32 GB, both in use, Ubuntu 26.04, 2 × Xeon Gold 6138, 192 GB | v0.4 and v0.5, Qwen3.8-Flash-Next fine-tunes at Q5_K, two 262K slots | v0.4: two requests at once **69.8 tokens/s each** (Strata: 52.0), longest stall beside a 109K prompt **0.19 s** (7.0); one request 76 (Strata: 86); v0.5 the same speed as v0.4; peer access byte-exact on this board |
| **[nkhaooat](docs/community/three-engines-two-v100-pcie.md)** | 2&nbsp;×&nbsp;V100 PCIe 32 GB (Gen3 x8, peer access on), Ryzen 9 7945HX3D, 96 GB, Linux | v0.5, Qwen3.8-Flash-Next `UD-Q4_K_XL`, 262K context, two slots, against Strata and sFNX on 966 graded trials | the same quality as the two others (860 passes; Strata 864, sFNX 858); **146.2 tokens/s** on edits and **117.6** on code (sFNX 107.7 / 101.3, Strata 59.5 / 77.1); prompt reading 1,453 tokens/s at 35.8K (sFNX 2,060) |
| **[igorxp5](docs/community/one-v100-avx-only-v0.12.md)** | 1&nbsp;×&nbsp;V100 PCIe 32 GB, 2 × Xeon E5-2660 v2 (**no AVX2**, no FMA), 112 GB over 2 NUMA nodes (48 + 64 GB, 3 of 4 channels on one), Linux | v0.12, the AVX1 CPU expert kernels in the engine, Qwen3.8-Flash-Next `UD-IQ3_XXS`, int8 KV, 66K context | the CPU expert tier runs on a CPU without AVX2 from the engine itself: **132.6 tokens/s** writing (conv 90.8 / struct 158.7 / prose 81.4), prompt reading 1,050 / 1,081 tokens/s at 16K / 64K, one card at 250 W (v0.7: 135.7) |
| **[themactep](docs/community/v100-16gb-avx-only-v0.11.md)** | 4&nbsp;×&nbsp;V100-SXM2 **16 GB** (NVLink pairs), Xeon E5-2697 v2 (no AVX2), 121 GiB, Linux | v0.11 with their fork's 16 GB layout, Qwen3.8-Flash-Next `UD-IQ3_XXS`, on one to four cards | peer access byte-exact between all four cards, two pairs of them over NVLink; writing **39.0 tokens/s** on two cards and **57.2** on three (20.4 on one, 31.1 on four); prompt reading 833 and 882 tokens/s at 8K (307 on four) |
| **[rolsch](docs/community/one-v100-qwen4-debian.md)** | 1&nbsp;×&nbsp;V100 PCIe 32 GB at 250 W, Debian 13 (CUDA 12.9), 2 × Xeon E5-2673 v4, 512 GB | v0.14 (`5e0c7193e`), **Qwen4-35B-A3B** NVFP4-GPTQ, every expert on the card, the image server beside it | **110.5 to 175.5 tokens/s** writing, over eight workloads (structured JSON 175.5, code 140.7, conversation 127.8, prose 118.4, story 110.5); prompt reading **2,725 / 2,975 / 2,950 / 2,795 tokens/s** at 4K / 16K / 32K / 64K |
| **[BumBee-dev](docs/community/three-v100-sxm2-flash-next.md)** | 3&nbsp;×&nbsp;V100-SXM2 32 GB, 192 GB, Ubuntu 26.04 | v0.11 (`e684ba17`), a variant of Qwen3.8-Flash-Next at `IQ4_XS`, its layers split over the three cards, 1M context | every expert on a card; writing **135.4 tokens/s** (prose 84.6, Python 143.4, JSON 178.2); prompt reading 1,327 / 1,440 / **2,352 tokens/s** at 7K / 27K / 91K (another engine: 2,015 / 2,929 / 3,546), before v0.16 made cards in line read faster |
| **[SingingFrog7](docs/community/one-v100-pcie-qwen4-drives.md)** | 1&nbsp;×&nbsp;V100 PCIe 32 GB at 180 W, then 250 W, 2 × Xeon E5-2697A v4, 192 GB, Linux | v0.12 (`c9618b442`), **Qwen4-35B-A3B** NVFP4-GPTQ, 262K context, from two NVMe drives | the same 24K prompt read at 1,392 tokens/s from one drive and **2,862 tokens/s** from a faster one (3,044 at 250 W); writing **117.8 tokens/s**; on a V100 **16 GB**, 2,911 and 99.0 |
| **[SabaTech-dev](docs/community/two-v100-sxm2-qwen4-pool.md)** | 2&nbsp;×&nbsp;V100-SXM2 32 GB at 200 W and 1,275 MHz, no NVLink, 61 GB, Linux (CUDA 12.9) | v0.14 (`5e0c719`), **Qwen4-35B-A3B** NVFP4 on one card, then on two with one engine per card (`pool`), against 1Cat-vLLM 1.6.1 on both cards | one answer: **139.0 tokens/s** on one card (1Cat-vLLM: 113.6); six at once: **330.6** on two (266.8); prompt reading 3,292 tokens/s at 24K (4,510, on two cards); 39 right answers out of 40 (40) |
| **[nebod99](docs/community/one-v100-gemma4-lora.md)** | 1&nbsp;×&nbsp;V100 PCIe 32 GB, Linux (CUDA 12.6.3) | v0.16, **Gemma 4 26B A4B** with a **LoRA adapter**, which nebod99 had asked for, 128K context | 37 requests out of 37 answered as they should; writing **206 tokens/s** with the adapter loaded and not used (205 without it), **189** with it; 174 and 164 after a 7K prompt; the same answers with and without drafts |
| **[863944536](docs/community/two-v100-sxm2-x8-x16.md)** | 2&nbsp;×&nbsp;V100-SXM2 32 GB at 249 W, no NVLink, one on PCIe x8 and one on x16, Xeon E5-2696 v3, 123 GiB, Ubuntu 26.04 (CUDA 12.9) | v0.16 and v0.17, Qwen3.8-Flash-Next `UD-Q4_K_XL`, 262K context, each card in turn as the main one | 3 to 9% faster with the x16 card first: **151.6 / 142.8 / 106.9 tokens/s** (thinking, code, conversation), a 26K prompt read at **3,785 tokens/s**; about 145 tokens/s in an agent's two test sessions, 120 on average in their real tasks; `split` as fast as `peer` or slower |
| **[Factual6672](docs/community/two-v100-pcie-qwen4-q8.md)** | 4&nbsp;×&nbsp;V100 PCIe 32 GB at 250 W, two in use, i5-7600K, 64 GB, Linux Mint 22.3 (Docker) | v0.16 and v0.17, **Qwen4-35B-A3B** from their own Q8_0 GGUF, its layers split over two cards, 262K context, against Ollama 0.40.25 (three cards, 1M context) | v0.17: **137 tokens/s** on average over four kinds of prompts (Ollama: 83), prompt reading **6,219 / 6,641 tokens/s** at 13K / 28K (1,587 / 1,377), 21 known answers out of 21 (19; too few questions to compare); the same speed as v0.16 |
| **[huh-admin](docs/community/one-v100-qwen4-fine-tune.md)** | 1&nbsp;×&nbsp;V100-SXM2 32 GB (CUDA 12.8) | a fine-tune of **Qwen4-35B-A3B** (`CVLTAI/Eleutheria`), converted there from its BF16 weights, with the original model's DFlash 2 drafter, 16K context, four slots | writing **95 to 109 tokens/s** on prose and **138 to 146** on structured JSON (85 to 90 and 90 to 95 without the drafter); the conversion that a V100 reads |
| **[Factual6672](docs/community/two-v100-pcie-mistral5-nano.md)** | 2&nbsp;×&nbsp;V100 PCIe 32 GB at 250 W, i5-7600K, 64 GB, Linux Mint 22.3 (Docker) | v0.18, **Mistral 5 Nano**, the first report away from our machine, up to a prompt of 961,319 tokens | writing **144 tokens/s** on a conversation, 530 on structured output, and **318** with four requests at once; prompt reading **3,748 / 3,636 / 3,487 tokens/s** at 4K / 16K / 32K; the hidden codes found at 124K, 226K and 961K; one card with this 4-core CPU: 79 tokens/s |
| **[nebod99](docs/community/one-v100-deepseek-1214.md)** | 1&nbsp;×&nbsp;V100 PCIe 32 GB, Linux (Docker), i9-10940X, 192 GB | v0.18, the full **DeepSeek-V4.1-Flash 1214** (384 experts a layer, GSQ-RCO `IQ2_XXS`, 258.6 GB), its 123 GiB of experts in RAM, 128K context, one run; and **Mistral 5 Nano** on the same card | the first report of the full DeepSeek on one V100: writing **38.8 tokens/s** after a short prompt and **34.8** after a 7K one, read at 476 tokens/s; Mistral 5 Nano: **129 tokens/s** |
| **[penink-WH](docs/community/six-v100-power9.md)** | 6&nbsp;×&nbsp;V100-SXM2 **16 GB**, IBM AC922 (**POWER9**), CUDA 12.4 | v0.18 with their own port to ppc64le, the full **DeepSeek-V4.1-Flash 1214** `UD-IQ1_M` over six cards | the first Lapilli on a processor that is not x86: writing **60.8 tokens/s**, prompt reading **882 / 1,105 tokens/s** at 8K / 32K; `numactl` is essential there |

Thank you, nebod99, ildargiv, Csavoldi, koldfrontier, nkhaooat, igorxp5, themactep, rolsch, BumBee-dev, SingingFrog7, SabaTech-dev, 863944536, Factual6672, huh-admin and penink-WH. Lapilli had only ever run
on one machine; you took it to Linux, to a single card, to a 16 GB V100, to a new model, to PCIe pairs with peer access on,
to a CPU without AVX2 and to four cards with NVLink, measured it carefully against other engines and wrote down what others
need to do the same. Every V100 owner benefits from your work.

## Build

From an *x64 Native Tools Command Prompt for VS 2022*:

```bat
git clone https://github.com/chris83-dev/lapilli-v100 lapilli && cd lapilli
cmake -S . -B build70 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build70
```

The executables land in `bin\`, built for the eight model families of the eleven models in [The models](#the-models)
(DaisyRose-27B and Tinfield-1 are fine-tunes of the 27B and the Flash-Next). A list builds fewer:
`"-DBASALT_MODELS=qwen4exp;qwen35"` ([their names](docs/building.md#building-only-some-models)). Three of Basalt's models are left
out: ERNIE-5.5-Flash, which does not compile for a V100 (a Basalt bug, see
[issue 47](https://github.com/chris83-dev/lapilli-v100/issues/47)); GLM-5.3-Flash, never tried on one; Muse Glimmer 1.5,
whose kernels use instructions a V100 does not have. Their pages stay in `docs\`, as in Basalt's archives. A full
build of v0.18's eight model families, tests included, took 13 minutes on a 24-core i9-14900K with
14 parallel jobs. The build also makes the server's Python environment (`.venv`) with uv, taken from the `PATH` or
downloaded at configure time; `-DBASALT_PYTHON_ENV=OFF` leaves it to you (`uv sync`).
`-DBUILD_TESTING=ON` adds the parity tests (`ctest --test-dir build70 -L gpu`). On Linux, users built it with the same CMake
options (see their reports).

## Read more

- <a name="recommended-models"></a><a name="qwen4-35b-a3b-on-one-v100"></a><a name="qwen36-35b-a3b-on-one-v100"></a><a name="qwen38-27b-on-one-v100"></a><a name="inkling-2-mini-on-one-v100"></a><a name="daisyrose-27b-a-fine-tune-of-the-27b-on-one-v100"></a><a name="gemma-4-26b-a4b-on-one-v100"></a><a name="deepseek-v41-flash-coder-on-two-v100s"></a><a name="qwen38-flash-next-on-two-v100s"></a><a name="tinfield-1-a-fine-tune-of-the-flash-next-on-two-v100s"></a><a name="mistral-5-nano-on-two-v100s"></a><a name="hy4-flash-on-two-v100s"></a>[Recommended models](docs/recommended-models.md): for each model, the pack to download, the command that starts it and its settings.
- <a name="measured-details"></a>[Measured details](docs/measured-details.md): the memory, the long contexts and the accuracy behind the figures.
- [How Lapilli runs on a V100](docs/v100.md): what replaces what Blackwell has, and what each part brought.
- <a name="what-changed-from-basalt"></a>[What changed from Basalt](docs/changed-from-basalt.md): what this port adds, replaces and leaves out.
- [Every version](docs/whats-new/index.md): what is new and how to upgrade, version by version.
- [Running the server](docs/running.md), [its API](docs/api.md), [every setting](docs/configuration/index.md): the reference.

## Not tested

NVLink with peer access on (a user ran it on four 16 GB cards: see their report); the models other than the Flash-Next,
Qwen4-35B-A3B and Gemma 4, and the Images tab, on Linux; the voice on a V100 under Linux, and on an iPhone; packs other than those above (and `IQ3_S`, `IQ3_XXS` and fine-tunes of the Flash-Next, run
by users); ERNIE-5.5-Flash and upstream's other models not listed above; NVFP4 packs
of the Flash-Next family; the GDN mixer split between two cards that are not alike; a CPU without AVX2 (the AVX1 path,
Igorxp5's, who ran it on v0.12); a build with CUDA 12.8 (two users made one, on Linux).

## Support

This fork is shared as is, in the hope that it helps other V100 owners. There is no promise of support or updates. Issues
may be read, but may not get an answer.

## Credits and license

MIT, like Basalt ([LICENSE](LICENSE)). Lapilli stands on the work of others:

- [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (MIT): the engine, its model families and the expert map's
  console, and the fix of the two-card expert tier in v0.12 (`a8c99e072`); TrigrD3's upstream fix of an answer wrapped in
  quotes in v0.13 (`149d900ed`); in v0.16, its releases 0.7.0 to 0.7.3, with the work of the contributors their notes name,
  and 57 of its later commits (up to `aaec0942`), with the work of their authors; in v0.17, its releases 0.8.0 to 0.10.0,
  with the work of the contributors their notes name; in v0.18, its release 0.11.0, with the work of the contributors its
  notes name, and repairs from its later commits, with the work of their authors.
- Andrew Leech: Inkling 2's experts on the second card a whole number of weight blocks apart (pull request #4),
  `batch_identity`'s note on the experts' places (pull request #9), the INT8 prompt on the V100's tensor cores (pull
  request #11), the end of an engine whose driver lock is uncertain (pull request #6), every kernel loaded at start in
  peer mode (pull request #8), the identity of a batch slot's request (pull request #10) and the Qwen4's drafter attention
  on the tensor cores (pull request #15); Paul Philippov: the report on four 16 GB V100s with NVLink (pull request #5). b89703001: the priority of a request (pull request #17);
  duan78: LoRA adapters on the output head of the Qwen4 family (pull request #50).
- [Strata](https://github.com/Niko1221/Strata) by Niko1221 and the Strata contributors (MIT): Basalt's origin, and the V100
  prompt-attention kernel used here.
- [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (MIT): the dp4a prompt products; its page's compaction and
  **Continue**, which the Lapilli page follows.
- [ninfer-v100-fast](https://github.com/ddominet/ninfer-v100-fast) by ddominet (Apache 2.0, after geoffwatts' ninfer-v100 and
  Neroued's ninfer): the idea of the 27B's FP16 prompt products.
- [NInfer](https://github.com/ashalliants/ninfer-3090) by ashalliants (Apache 2.0, after Neroued's ninfer): that the
  Flash-Next pack's draft list leaves out tokens of the European languages, and that the DFlash 2 drafter pays on Inkling;
  its page of V100 figures, which [Benchmarks](docs/benchmarks.md) quotes.
- [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) by leejet (MIT): the `sd-server` of the Images tab.
- The voice: [speech.cpp](https://github.com/nyosegawa/speech.cpp) by nyosegawa (MIT), which runs the ears and Qwen3-TTS;
  [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) by Kyutai (MIT) and the people who recorded its voices;
  [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) by Cohere Labs and
  [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) by the Qwen team (Apache 2.0);
  [Silero VAD](https://github.com/snakers4/silero-vad) (MIT) and
  [Smart Turn](https://huggingface.co/pipecat-ai/smart-turn-v3) by Pipecat (BSD 2-Clause);
  [VoxLock](https://huggingface.co/arbazsiddiqui/voxlock) by Arbaz Siddiqui and
  [CAM++](https://github.com/modelscope/3D-Speaker) by 3D-Speaker (Apache 2.0), which tell your voice from the others.
  Measured on MInDS-14 (PolyAI), FLEURS (Google), MLS (Vineel Pratap and others) and MediaSpeech (Rostislav Kolobov and
  others), all CC BY 4.0, and ESC-50 (Karol J. Piczak, CC BY-NC 3.0): none of them is in the release.
- The models' authors (Qwen, Google, DeepSeek, Tencent, Mistral AI, Thinking Machines Lab, RadixArk, badtheorylabs, Wan-AI, Lightricks),
  and the packs and files: [ISTA-DASLab](https://huggingface.co/ISTA-DASLab) (the 192-expert Coder),
  [Unsloth](https://huggingface.co/unsloth) (the DSpark drafter, LTX-2.3 and other files in GGUF),
  [z-lab](https://huggingface.co/z-lab) (DFlash 2), [incoai](https://huggingface.co/incoai) (Inkling's DFlash 2), lightx2v
  (the Lightning LoRA), leejet, QuantStack, city96 and mradermacher (GGUF files), jesdga (the Basalt packs).
- [marked](https://github.com/markedjs/marked) (MIT): the chat page's text formatting;
  [highlight.js](https://github.com/highlightjs/highlight.js) (BSD 3-Clause): the colors of its code blocks. Geist font (SIL
  Open Font License).

Every notice is in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Basalt's own README, with its models and documentation, is at
[github.com/jesdga95/basalt](https://github.com/jesdga95/basalt); this repository's `docs/` is Basalt's documentation, written
for Blackwell, with notes on what a V100 does and Lapilli's own pages added (the recommended models, what each version brought, the benchmarks, how it runs on a V100, the Images tab, the voice, the LoRA adapters,
the community's reports).

French: [README.fr.md](README.fr.md).
