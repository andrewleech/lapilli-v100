# What changed from Basalt

[Lapilli](../README.md) · [Français](changed-from-basalt.fr.md)

- **Build**: compute capability 7.0 only, the default (any other is refused, with a pointer to Basalt), with CUDA 12.6
  to 12.9 (CUDA 13 dropped the V100).
- **A compatibility layer** (`include/basalt/kernels/volta_compat.cuh`): the newer PTX instructions the engine uses
  (`cp.async`, `ldmatrix`, the `mma` shapes of Turing and Ampere, tf32 and bf16 conversions, Ampere's warp reductions) get a
  correct sm_70 equivalent,
  and `griddepcontrol` and the L2 prefetch become no-ops, so the kernels compile and run right on a V100. The kernels that
  need thread-block clusters get V100 versions without them. A kernel written for a newer card, which a V100 cannot run,
  stops with a device error if it is ever launched there, instead of computing something wrong.
- **V100 paths for the hot kernels**: llama.cpp's dp4a path for the quantized prompt products, and their NVFP4 version on
  Volta's tensor cores with the same bits; FP16 tensor-core products for the 27B's long prompts; int8 prompt attention on
  the V100 tensor cores (`mma.m8n8k4`, from Strata); the prompt attention of the 27B, Inkling 2 Mini and Hy4-flash on WMMA;
  a prompt's routed experts, its short products and its matrices of few rows on kernels of their own; hyper-connection
  reads, the router, the decode experts and the GDN recurrence rewritten for Volta; Inkling's two drafters
  on V100; the DeepSeek indexer without clusters; the expert exchange between two cards tuned for V100. What replaces what,
  why and what each part brought: [How Lapilli runs on a V100](v100.md).
- **Cards**: every card is a V100, the main card and the others alike. A model whose other cards hold its experts (the
  Flash-Next, Qwen4-35B-A3B, Hy4-flash, the DeepSeek Coder and Mistral 5 Nano) runs `peer` on a `gpu` list without `gpu-mode`, as Lapilli v0.7
  did ([docs/configuration/gpus.md](configuration/gpus.md)).
- **What a V100 cannot run is refused at start**, with a sentence that says so: Basalt's Qwen4-35B-A3B packs that hold
  int8 dense rows, FP8 hyper-connections or an int8 head (its newest revision, and its 8-bit MXFP8 pack for its int8 head),
  Basalt's native DeepSeek V4.1 Flash pack (its projections in MXFP8), its Gemma 4 31B pack (its MLP in NVFP4), the `nvfp4` KV of
  the Flash-Next, the Qwen4 and Inkling 2 Mini, and `k8v5`.
- **Drafting**: the Qwen4-35B-A3B's MTP stays the default beside its DFlash 2 drafter, as in v0.16, and the DFlash 2 drafter
  does not run with a layer split (Lapilli's prefill does not keep the taps it reads there).
- **Qwen3.6-35B-A3B stays in the default build** and in the release: Basalt 0.12.0 deprecates it and leaves it out of both.
- **The converter keeps the DFlash 2 drafter in Q8_0**, as v0.16 wrote it: Basalt 0.10.0 stores its projections as NVFP4,
  which the drafter refuses on a V100.
- **Without the driver's virtual memory** (a V100 under Windows): each slot holds its whole context from the start, one
  request at a time unless `--max-running` asks for more, and Inkling 2 Mini runs there, where Basalt refuses to load it.
- **Gemma 4 26B-A4B keeps v0.16's batch windows without the driver's virtual memory**: Basalt 0.8.0 widens the windows that
  check the drafts of several requests on a pack with experts, from 16 rows to up to 64, and Gemma 4 26B-A4B then wrote
  eight answers at once 11.5% slower on one V100 under Windows (353 tokens/s against 399, all the answers together). Lapilli
  keeps the 16-row windows on a card without the driver's virtual memory: the same answers at v0.16's speed.
  `BASALT_GEMMA4_WIDE_WINDOWS=1` turns the wider ones on there too, and `=0` keeps the 16-row windows on any card.
- **A start on two cards keeps the prompt's lend region**, as v0.16 did: Basalt 0.8.0 drops this RAM copy of the experts a
  prompt read borrows when the experts run on more than one card, and each read then took them back from the pack file
  before the first word (the Flash-Next and Tinfield-1 read a prompt of about 4,200 tokens 10% slower through the server).
  With the region back, they read it at v0.16's speed (the Flash-Next 0.7% faster, Tinfield-1 0.7% slower). Basalt 0.9.0
  also leaves part of the region without a RAM copy, so that the adaptive swaps always have experts to move out (its victim
  quota): those came back from the file too, and `basalt-bench` still measured the Flash-Next 25.5% slower on a 4K prompt.
  Lapilli runs that quota only with `BASALT_VICTIM_QUOTA=1`. Under Windows the region stays within the same roof of 45% of
  the RAM: a machine without room for all of it keeps what fits, and the engine says how much at start.
- **A resumed conversation does not wait for freed memory to go back to the system**, as in v0.16: Basalt 0.9.0 gives the
  memory its parked conversations free back to the system each time it parks or resumes one, and a resume waits for it
  before reading the prompt (with that release, the Flash-Next resumed a conversation 13 ms later each time through the
  server). Lapilli does it only with `BASALT_PARK_HEAP_RELEASE=1`. Without it, as in v0.16, an idle server keeps that memory
  for its next conversations, until a segment pool is cleared or the RAM guard needs it.
- **Peer-to-peer access is off by default on Volta**: on the test machine, direct copies between the two V100s returned wrong
  data. The copies go through the host instead. `BASALT_PEER_NO_P2P=0` turns peer access back on, at your own risk. Two users
  run it on with PCIe pairs after a byte-exact test passed on their boards (see koldfrontier's and nkhaooat's reports): run
  such a test before you turn it on. For models split over two cards, Andrew Leech's branch passes the activations from
  one card to the other directly instead of through the host, when writing and when reading a prompt, if asked and with
  peer access on (pull requests #29 and #30): [the branch](https://github.com/andrewleech/lapilli-v100/tree/anl/pr-peer-prefill-handoff), not tried here.
- **Server**: the exact resume of a follow-up turn (`--exact-resume`); the adaptive expert tier's moves at fixed points, as
  up to v0.11 (`--adapt-fixed`, off by default); the page's conversations and its gallery kept by the server when asked
  (`/api/conversations/`, `/api/galerie/`); the expert map and the slots' figures on `/metrics` and `/slots`; a request's
  `fit_max_tokens: true` cuts its `max_tokens` to the room the context leaves, and its `calls_without_tools: true` returns a
  call the model writes on its own as a call when no tools are offered; a conversation that ends with an assistant
  message continues it; the page's engine settings (`/api/engine-settings`), with the default answers of the requests that
  set none, the drafts switch, the requests served at once and the LoRA adapters; LoRA adapters on Gemma 4, and on the output head of
  Qwen4-35B-A3B, the Flash-Next and Tinfield-1, with llama.cpp's options
  and request field and vLLM's routes ([docs/lora.md](lora.md)), beside Basalt's own adapters
  ([docs/configuration/adapters.md](configuration/adapters.md)): a request runs with one kind or the other; once a day, a look for a newer Lapilli release (`--no-update-check` turns it off); images
  and videos through `sd-server` (`/api/images`, and `POST /v1/images/generations`); the voice (`/api/voice`, and OpenAI's
  `/v1/audio/transcriptions` and `/v1/audio/speech`), and https at the same address (`--https`).
- **The Lapilli page** at `/`, with its Images tab; Basalt's dashboard at `/dashboard`.

The `BASALT_*` environment variables added by the port are the A/B switches used while measuring it; their defaults are the
best measured on V100, and they are not meant as settings. A few may help: `BASALT_MMQ_HMMA=0` and `BASALT_ATTN_PROMPT=i8`
put the prompt products and the prompt attention back on their v0.4 paths if a new path misbehaves on your card;
`BASALT_DENSE_HGEMM=0` puts the 27B's long prompts back on the v0.5 path, `BASALT_DENSE_DIRECT=0` its short ones on v0.14's; `BASALT_MULTI_V70=0` turns off the DeepSeek's faster
Q5_K layout (and `auto` turns it on for the other models).
