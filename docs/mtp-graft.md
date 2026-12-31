# Updating the Qwen4 MTP drafter

Use a single-file base pack and a compatible donor from the same model.
The base can already contain GPTQ experts installed with `--experts-from`.

```sh
python3 tools/convert/convert.py --sections-from base.basalt --mtp-from donor.basalt --out updated.basalt
```

With `--experts-from` as well, the experts of one newer pack and the drafter
of another go into one copy, the same file as the two grafts one after the
other.

For a multipart donor, pass the first part. To avoid downloading the entire
donor, pass a directory containing these three files from one pinned revision.

| File | Contents |
| --- | --- |
| `header.bin` | First 65,536 bytes of the first file |
| `mtp-dense.bin` | Complete `mtp/dense` section |
| `mtp-experts.bin` | Complete `mtp/experts` section |

Use the section offsets within their respective parts. Verify the header
against a trusted source. The converter checks the two payloads against
the supplied header and compares the declared sizes and hashes for the
tokenizer, expert layout and MTP dense index. These checks cannot establish
the donor's training lineage.

Both replacement sections must match their respective base sizes. The
output keeps the base's target weights, tokenizer and `mtp/draft_vocab`.
It records the donor size, first header SHA-256 and copied section names
in `checkpoint.mtp_from`, preserving prior expert provenance. A base that
already records `checkpoint.mtp_from` is refused. Keep the original base
for subsequent updates.

(Lapilli) The pack's `hc8` section also holds matrices of the drafter: the
8-bit copies of its hyper-connections, which the engine reads in place of
those of `mtp/dense`. The converter computes them again from the new
`mtp/dense` and notes it in `checkpoint.mtp_from.recomputed`. A base that
keeps these matrices in `hc_fp8` or `dense_i8` (Basalt's newest packs, which
a V100 does not read) is refused: `--splice PACK --mtp` converts the drafter
of such a pack from a checkpoint.

Allow space for a complete output pack. Use a fresh output name: without
`--force`, a file of that name is never written over, even one that comes
while the pack is written.

## The drafter of 7 December 2026

(Lapilli) About > Models builds Qwen4-35B-A3B, GPTQ 1207 with it. Take that one
on a V100 ([Recommended models](recommended-models.md#qwen4-35b-a3b-on-one-v100)).
By hand, its three files are 0.3 GB of a published pack:

```sh
URL=https://huggingface.co/ezboarderz/Qwen4-35B-A3B-NVFP4-Basalt/resolve/7dc76952e351fffafeb586392cbef14e0c8afa17/NVIDIA-Qwen4-35B-A3B-NVFP4-mtp1207.basalt
mkdir -p checkpoints/mtp1207 && cd checkpoints/mtp1207
curl -L -r 0-65535 -o header.bin $URL
curl -L -r 44103106560-44172213247 -o mtp-dense.bin $URL
curl -L -r 44174409728-44400902143 -o mtp-experts.bin $URL
```

| File | Bytes | SHA-256 |
| --- | --- | --- |
| `header.bin` | 65,536 | `1eac856920d66eb6d7aba13d832d10d8c4e4030546dcb762b4f977f63cf2fce7` |
| `mtp-dense.bin` | 69,106,688 | `5c081e3d658b60df8e83ace9aefa2c83dda746a35bb485d2d1b881edfe662e7e` |
| `mtp-experts.bin` | 226,492,416 | `6b8dae3e347b57abb63917562ae4262d826c4974b9879c8612ea9075f3728c8b` |
