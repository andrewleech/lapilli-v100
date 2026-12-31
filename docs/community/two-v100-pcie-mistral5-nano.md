# Two V100 PCIe on Linux: Mistral 5 Nano, from short chats to 961,000 tokens

Reported by **Factual6672** in [issue #57](https://github.com/chris83-dev/lapilli-v100/issues/57), December 28 and 29, 2026, with
v0.18: the first report of Mistral 5 Nano away from the machine Lapilli is developed on, and the first under Linux. The figures below
are as reported.

## The machine

| | |
|---|---|
| GPU | 2 x Tesla V100 PCIe 32 GB (PG500-216), 250 W, PCIe 3.0 x8 |
| CPU | Intel Core i5-7600K, 4 cores |
| Memory | 64 GB, read at 26.7 GB/s |
| System | Linux Mint 22.3, NVIDIA driver 580.196.07, Lapilli in Docker, built from its `Dockerfile` in 43 minutes |
| Version | v0.18 (`v0.18.0-v100.1`) |
| Model | Mistral 5 Nano, the official pack (`jesdga/Mistral-5-Nano-Basalt`, revision `3a568342`) |

## The speed

`basalt-bench -r 3 --seed 7`, tokens/s:

| | two cards | two cards, no drafter | one card |
|---|--:|--:|--:|
| Conversation | 144 | 90 | 79 |
| Structured | 530 | not run | 336 |
| Prose | 138 | 90 | 79 |
| Reading 4,096 tokens | 3,748 | | 200 |
| Reading 16,384 tokens | 3,636 | | 319 |
| Reading 32,768 tokens | 3,487 | | not run |

On one card about half of the experts are in RAM and the processor computes them: a CPU with more cores and faster RAM writes faster (133
tokens/s on a conversation where Lapilli is developed, [129 on nebod99's machine](one-v100-deepseek-1214.md)). v0.18 read prompts 16 tokens at a
time there; later versions read them in large pieces.

Against Ollama 0.40.26 with its BF16 GGUF, its drafter off (faster for it on these cards), their own prompts, temperature 0, one request
at a time, the median of three. Ollama ran with thinking off and Lapilli at its low effort, so the texts are not the same:

| tokens/s | Ollama | Lapilli |
|---|--:|--:|
| Conversation | 43 | 173 |
| JSON | 43 | 201 |
| Prose | 43 | 125 |
| Code | 43 | 189 |
| Reading 10,600 tokens | 815 | 3,621 |
| Reading 23,200 tokens | 793 | 3,602 |

Both gave ten short facts out of ten, six hidden codes out of six, and the right tool call. The report says that these tests are too small to rank
accuracy.

## Several requests at once

`--max-running 4`, 64K of context:

| At once | Together, tokens/s | Each |
|--:|--:|--:|
| 1 | 172 | 172 |
| 2 | 243 | 123 |
| 4 | 318 | 87 |

The first text is the same alone and beside the others. A document of 17,183 tokens read beside a running answer paused that answer for 0.7 s at
most. Fifteen minutes with three requests at once: 389 requests, none failed, none wrong, no slowdown.

## Long documents

`--max-context 1048576`, codes hidden at 10, 50 and 90% of the text:

| Prompt, tokens | Read, tokens/s | First word | Writing after it, tokens/s | Codes found |
|--:|--:|--:|--:|--:|
| 123,890 | 2,989 | 41 s | 145 | 3 of 3 |
| 225,780 | 2,489 | 91 s | 128 | 3 of 3 |
| 961,319 | 1,213 | 793 s | 123 | 3 of 3 |

After the start the cards hold as much as with 64K of context: under Linux the K/V memory grows with the text.

## To know

- `POST /sleep` keeps the model in RAM, which takes 53.5 GiB here, and 8 GiB stay free: 64 GB of RAM are not enough, and the server says so
  (503, `no ram`). `POST /pause` with `{"unload": true}` empties the cards on any machine; the first answer after a wake then takes 41 s.
- With the same script, v0.18 writes code as fast as v0.17 on Qwen4-35B-A3B Q8_0 (+0.2% over eight prompts, the same texts), and serves 124, 174
  and 203 tokens/s at 1, 2 and 4 requests.

Thank you, Factual6672.

Back to the [README](../../README.md).
