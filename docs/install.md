# Install Lapilli from a release

This walkthrough uses one V100 of 32 GB and Windows x64. There is no Linux archive: under Linux, build from source
([README](../README.md#build)) or use the [container image](platforms.md#container-image), then go on at step 3.
For a Blackwell card or an Arm64 computer, take [Basalt](https://github.com/jesdga95/basalt).
Use PowerShell on Windows. Run one command at a time and stop at the first error.

## 1. Check your computer

Run `nvidia-smi`. If it cannot see your card, install or update the NVIDIA driver first: it must support CUDA 12.6
(tested: 561.17). Check the GPU, the driver, cuBLAS 12 and the operating system against the
[platform requirements](platforms.md). The CUDA version in the driver report alone does not tell you whether cuBLAS is
installed: the CUDA Toolkit 12.6 to 12.9 installs it. Do not take CUDA 13: it dropped the V100.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), reopen the terminal and run `uv --version`.
The release contains a compiled engine. You can skip the compiler and CMake steps.

## 2. Extract the engine

Open [Releases](https://github.com/chris83-dev/lapilli-v100/releases) and expand **Assets** under the newest one. Choose
the archive `lapilli-v100-vX.Y.Z-v100.N-windows-x64.zip`. Skip the source code downloads.
Use **Extract All**. Open a terminal in the extracted folder where you see `bin`, `serve`, `pyproject.toml` and `uv.lock`
together.

Run `uv sync` there. This creates a private Python environment in `.venv`. Leave it in place.
Check the installation before downloading a model.

| System | Command |
| --- | --- |
| Windows | `.\bin\basalt.exe doctor` |
| Linux (your own build) | `./bin/basalt doctor` |

Resolve any failed check first. If Windows reports a missing cuBLAS DLL (`cublas64_12.dll`), check that the `bin` folder of
the CUDA 12 toolkit is on PATH and reopen PowerShell after changing it.

## 3. Load one model

The pack takes 45.4 GB on the disk. Its n-gram table stays there and is read at every token: use an NVMe drive.
In the same folder, run the download command below. It creates the `models` folder. Keep `--revision`: without it you get
Basalt's newest pack of this model, whose int8 and FP8 weights a V100 refuses at start.

```sh
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --revision 48ac27498ea36dbcc56db55fe96eba6b4b05626a --local-dir models
```

Create a plain text file named `basalt_config.json` next to `pyproject.toml`. On Windows, show file extensions
and check that the name does not end in `.txt`. Paste the following into the file and save it.

```json
{
  "version": 2,
  "models": [{"model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4", "gpu": 0, "kv": "int8", "max-context": 8192}],
  "server": {"port": 8080}
}
```

Run the [configuration check](configuration/config-check.md) first. Fix any reported settings before starting the server.

| System | Check the file | Start the server |
| --- | --- | --- |
| Windows | `.\bin\basalt.exe config check basalt_config.json` | `.\bin\basalt.exe serve --config basalt_config.json` |
| Linux | `./bin/basalt config check basalt_config.json` | `./bin/basalt serve --config basalt_config.json` |

`max-context` is the longest conversation, in tokens. Without it Lapilli's server starts at 65,536, or at the model's own
length when that is shorter.

## 4. Check that it works

Leave the terminal open. Visit <http://127.0.0.1:8080/health> in a browser. The server can answer before the
weights are ready. Refresh until `loaded` is true. If the server exits, look for the first error in the terminal.
For a missing pack, check the filename inside `models` against the path in the JSON file.

Then open <http://127.0.0.1:8080/>: Lapilli's page, where you can talk to the model. For another program, set the base URL
of its OpenAI-compatible client to `http://127.0.0.1:8080/v1` and its model to `qwen4`. Stop the server with Ctrl+C
in the first terminal. Next time, reopen the same folder and run only the start command in step 3.

Other models, each with its pack and its command: [Recommended models](recommended-models.md#recommended-models).
