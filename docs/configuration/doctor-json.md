# `basalt doctor --json`

`basalt doctor --json` runs the same checks as `basalt doctor`, with the same verdicts, and writes one JSON object to standard output instead of lines to
standard error. A script or tool can read the machine and the checks from it. The exit code is the same as without `--json`: 0
when no check failed, 1 when one did. Nothing else is written to standard output.

```sh
bin/basalt doctor --json [--config FILE | MODEL.basalt] [--models-dir DIR] [--python PY] [server args...]
```

`--models-dir DIR` names the folder the models are (or will be) kept in, so the free disk space can be reported before a model
exists. With a model file in the settings, its own folder is the one reported; `--models-dir` takes its place when both are given.

## The object

```json
{
  "schema": 1,
  "ok": true,
  "python": {"version": "3.12.16", "executable": "C:\\lapilli\\.venv\\Scripts\\python.exe"},
  "driver": {"name": "561.17", "cuda": "12.6"},
  "gpus": [{"index": 0, "name": "Tesla V100-SXM2-32GB", "arch": "7.0", "vram_mib": 32768},
           {"index": 1, "name": "Tesla V100-SXM2-32GB", "arch": "7.0", "vram_mib": 32768}],
  "cuda": {"cublas": {"found": true, "path": "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.6\\bin\\cublas64_12.dll",
                      "version": "12.6.4"}},
  "ram": {"total_mib": 97998, "available_mib": 64743},
  "disk": {"path": "C:\\lapilli\\models", "free_bytes": 210792882176, "total_bytes": 1000186310656},
  "checks": [{"id": "driver", "status": "ok", "message": "the NVIDIA driver 561.17 (CUDA 12.6)"}]
}
```

- `schema` is the version of this format. `ok` is true when no check has the status `fail`.
- A value the machine does not give is `null`: `vram_mib` of a card the driver library does not describe, `driver` and
  `gpus` when the checks skip the machine (`--mock-engine`), `disk` when no folder is known.
- `gpus` lists the cards the process sees (`CUDA_VISIBLE_DEVICES` applies); `index` is the `nvidia-smi` number and `arch` the
  compute capability.
- `ram.available_mib` is the RAM the process can get, capped by a container's limit on Linux.
- `checks` has one entry per check, in order. `status` is `ok`, `warn` or `fail`, and `message` is the line `basalt doctor`
  prints (a `warn` as a `warning:` line), with its fix when the status is `fail`.

## Checks

| id | What it looks at | `warn` |
| --- | --- | --- |
| `driver` | the NVIDIA driver is present and supports CUDA 12 or newer (its fix names CUDA 12.6 or newer; tested: 561.17) | never |
| `gpu` | a V100 (compute capability 7.0, this build's) is visible | never |
| `cublas` | the cuBLAS library loads | never |
| `video` | FFmpeg 6, 7, 8 or 9 loads for video input | when FFmpeg is not found or fails to load |
| `ram` | the RAM the process can get | less than 8 GiB available |
| `commit` | free commit charge (Windows only; omitted elsewhere) | less than 16 GiB or 1.25x the largest GPU's VRAM free |
| `wsl` | running under WSL2 | always on WSL2 (omitted elsewhere) |
| `python` | the interpreter and the packages `uv.lock` pins | never |
| `config`, `model`, `port` | the config file reads, the model files exist, the server's port is free or held by a running Basalt server | never |
| `web_port` | the separate web listener is configured correctly, its port is free or held by the same running Basalt server | never |
| `disk` | free space where the models are | less than 10 GiB free |
| `arguments` | the command line could be read | never |

Only `fail` stops `basalt serve`. A check that cannot run because an earlier one failed (the settings, when Python is not set up)
is left out.
