# OvisOCR2 and OvisOCR3

(Lapilli, V100) 0.8B OCR and document models built on Qwen3.5-0.8B, one page image to text. They run on the `qwen35` architecture, the same [dense stack](qwen38-27b.md#architecture) as Qwen3.8-27B: 24 layers, 3 gated delta-net layers to 1 gated attention layer, width 1024, and the Qwen3-VL vision tower. Tested on a V100-SXM2-16GB.

## Pack

Build it from the BF16 checkpoint ([ATH-MaaS/OvisOCR3](https://huggingface.co/ATH-MaaS/OvisOCR3), [ATH-MaaS/OvisOCR2](https://huggingface.co/ATH-MaaS/OvisOCR2)); 1.45 GiB, no GPU needed:

```sh
hf download ATH-MaaS/OvisOCR3 --local-dir OvisOCR3
python3 tools/convert/convert.py --checkpoint OvisOCR3 --out OvisOCR3-Q8_0.basalt
```

The projections, FFN and output head become Q8_0; the vision tower is stored as in the checkpoint. The checkpoints ship no drafter, so there is no speculative decoding.

## Running

```sh
bin/basalt serve OvisOCR3-Q8_0.basalt --vision dynamic --max-context 32768 --max-running 16 --reasoning-effort none
```

The engine alone needs `-DBASALT_MODELS=qwen35` ([building](../building.md)).

| Flag | What it does |
| --- | --- |
| `--vision dynamic` | Required: `serve` starts with vision off. Of the other [vision modes](../running.md#vision---vision), a GPU number scales images to at most 4,096 tokens and `cpu` does not start with these models. |
| `--reasoning-effort none` | Turns thinking off for requests that do not say. Without it the server thinks first, which doubled the output tokens on a test page. A request can send `"reasoning_effort": "none"` or `"chat_template_kwargs": {"enable_thinking": false}` instead. |
| `--max-running N` | Pages read at once, 1 to 64, default 1 ([concurrent requests](../running.md#concurrent-requests)). |
| `--max-context N` | Per request, image tokens and output together. The default 8,192 is too small for large pages. |
| `--fp16-weights` | Off by default. Runs the Q8_0 matrices from FP16 copies on the tensor cores: [below](#fp16-weights). |
| `--kv` | `fp16` (default) is the one tested. |

With several cards, `--gpu 0,1 --gpu-mode pool` runs one engine per card ([request pooling](../configuration/gpus.md#request-pooling)). Image requests start with the same bytes, so the router fills one card's slots before using the next: set `--max-running` per card to about half the pages in flight.

The encoder stays on the card between images while requests run. If a KV allocation runs out of device memory, the server releases the cached encoder after any in-flight encode finishes and tries the allocation again.

## Requests

OpenAI chat, Responses and Anthropic requests with one image and the task prompt; the model card gives the prompts. [Image sources](../configuration/image-sources.md) says which URLs and paths a request may name. Use temperature 0 for OCR.

- **Image size:** one token per 32 x 32 pixels, up to 16,384 tokens (16.7 megapixels); larger images are scaled down, and those under 65,536 pixels up. `max_pixels`, `min_pixels` and `do_resize: false` set it per image or per request ([image size](../running.md#image-size)).
- **Several images:** OvisOCR3 reads each image of a request (tested with 2 and 3). OvisOCR2 returns the text of one of them only, on vLLM too: send it one page per request.

## Scaling

To lose nothing, render pages at the size you want read and send `do_resize: false`. Otherwise the server scales with antialiased bicubic, the filter of the model's own processor. Measured on 96 datasheet pages rendered at 300 DPI and scaled down, F1 of the words and numbers against the PDF's text layer:

| Filter | To 150 DPI | To 100 DPI | To 75 DPI |
| --- | ---: | ---: | ---: |
| Bicubic, antialiased (the server's) | 0.876 | 0.861 | 0.806 |
| Lanczos | 0.875 | 0.863 | 0.812 |
| Area average | 0.875 | 0.863 | 0.810 |
| Bilinear, antialiased | 0.867 | 0.863 | 0.790 |
| Bicubic in linear light | 0.875 | 0.862 | 0.813 |
| Bicubic, not antialiased (OpenCV's `INTER_CUBIC`) | 0.874 | 0.860 | 0.728 |

Only the last one at 75 DPI differs from the server's filter by more than the pages' spread (95% interval). A client that scales for itself should antialias; OpenCV's `INTER_CUBIC` and `INTER_LINEAR` do not. The resolution matters more than the filter.

## FP16 weights

A V100 has no int8 tensor cores. `--fp16-weights` keeps FP16 copies of the Q8_0 matrices (about 1.5 GiB) and runs every decode window on them with cuBLAS. With more than 16 running slots a batch window then holds 64 rows instead of 16. It needs a single card with room for the copies beside the context, else the start stops with the reason.

It is meant for many slots. Its output differs slightly from the default's, and can differ with the number of requests in flight.

## Speed and accuracy

OvisOCR3 Q8_0 on one V100-SXM2-16GB with `--kv fp16 --max-context 32768 --spec 0 --max-running 16`, against vLLM with the BF16 checkpoint. Ten pages one at a time and 32 datasheet pages at once. Recall and precision are the words and numbers of the output against the PDF's text layer, the same on both to 0.002; scans, handwriting and formulas are not measured.

| | 150 DPI | vLLM 150 DPI | 300 DPI | vLLM 300 DPI |
| --- | ---: | ---: | ---: | ---: |
| Median single page, s | 2.50 | 3.63 | 4.53 | 5.75 |
| Pages/s, 4 at once | 1.30 | 1.16 | 0.35 | 0.32 |
| Pages/s, 16 at once | 1.80 | 2.06 | 0.37 | 0.37 |
| Recall, 16 at once | 0.948 | 0.946 | 0.952 | 0.952 |
| Precision, 16 at once | 0.982 | 0.980 | 0.987 | 0.987 |
