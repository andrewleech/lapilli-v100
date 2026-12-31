# Platforms

Lapilli is Basalt for NVIDIA V100 cards (compute capability 7.0, sm_70), on Windows x64 and Linux x64. Windows is where it is
built, tested and measured: every figure of the [benchmarks](benchmarks.md) and every quality gate comes from there. Under Linux
its users build it, or run the [container image](#container-image); their reports are in the README's
[Tested by the community](../README.md#tested-by-the-community).

The engine's code for other cards stays in the sources as Basalt wrote it and is not built: the CMakeLists refuses any other
compute capability. For a Blackwell card, or the Arm64 machines of [arm64](arm64.md), take
[Basalt](https://github.com/jesdga95/basalt).

| | Windows | Linux |
| --- | --- | --- |
| OS | Windows 10 (1903 or newer) or 11, x64 | x86-64 |
| CPU | AVX2 (AVX-512 used when present); the experts' CPU tier also runs on a CPU with AVX alone | the same |
| Cards, driver | V100, a driver that supports CUDA 12.6 (tested: 561.17) | V100, a driver that supports CUDA 12.6 |
| CUDA | 12.6 to 12.9 (CUDA 13 dropped the V100) | 12.6 to 12.9 |
| Compiler, build | MSVC 19.44 (VS 2022), CMake 3.24+, Ninja | GCC 13 (the newest CUDA 12.6 takes), CMake 3.24+ |
| Python | 3.12-3.14 (uv installs it) | 3.12-3.14 (uv installs it) |

CMake 3.30 is what `CMakePresets.json` needs; a configure by hand takes 3.24. The configure checks the CUDA version, the
compiler and the generator before anything compiles ([building](building.md#what-a-build-needs)). uv makes the Python
environment and installs a Python 3.12-3.14 where there is none.

## Release archives

Each release carries one archive, `lapilli-v100-vX.Y.Z-v100.N-windows-x64.zip`: `bin\` (`basalt`, `basalt-bench`, `basalt-device` and
`basalt-vision`; `sd-server` and `sd-cli` for the [Images tab](images.md); `speech` for [the voice](voice.md)), `serve\`, `tools\`
(what the server and the converter import), `data\`, `docs\`, `pyproject.toml` and `uv.lock`, and the licences. It is built for the eight model
families of the [README](../README.md#build), and holds no CUDA libraries and no Python environment. Needs:

- An NVIDIA driver that supports CUDA 12.6.
- cuBLAS 12 on the `PATH` (`cublas64_12.dll`, `cublasLt64_12.dll`): the CUDA Toolkit 12.6 to 12.9 installs it. The CUDA runtime is
  linked into the programs. Without cuBLAS the programs still start; `bin\basalt doctor` and `bin\basalt serve` say that it is
  missing and how to install it.
- The Microsoft Visual C++ 2015-2022 Redistributable (x64), for `sd-server`, `sd-cli` and `speech`: the engine's programs and
  cuBLAS 12 do not import it.
- The server's Python environment in a `.venv` at the archive's top directory, which `bin\basalt serve` uses when it is there.
  [uv](https://docs.astral.sh/uv/getting-started/installation/) makes it with the versions `uv.lock` pins, and installs a
  Python 3.12-3.14 when the machine has none:

```bat
uv sync
bin\basalt doctor
```

`bin\basalt doctor` checks the driver, the cards, cuBLAS and the Python packages, one line per problem.

Then follow the README's quick start from the model download on. `bin\basalt-bench` starts the `basalt` beside it and reads the
archive's `data\bench`.

There is no Linux archive: build from source ([README](../README.md#build)) or use the container image. Ubuntu 22.04 ships GCC 11.4
and CMake 3.22, so a source build there needs a newer toolchain first.

## Container image

Build from a clean checkout with Docker. The image includes the engine, server, Python environment, cuBLAS and the FFmpeg
libraries of video input, on a CUDA 12.6 base for the V100 (sm_70; CUDA 13 no longer builds for Volta). Building needs no GPU. To
run it, install the NVIDIA container runtime and a compatible host driver.

```sh
docker build -t basalt .
mkdir -p appdata/basalt models
```

To build only two [architectures](building.md#building-only-some-models), for example, add `--build-arg 'BASALT_MODELS=qwen4exp;deepseek41'`
before the final dot. The default `all` skips deprecated architectures ((Lapilli) none for a V100: it keeps Qwen3.6-35B-A3B).

Put the pack in `models/` and the [configuration](configuration/index.md) in `appdata/basalt/basalt_config.json`.
Use `/models/` paths in the file and give UID 1000 write access to `appdata/basalt` before starting.

```sh
docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all \
    -v "$PWD/appdata/basalt:/data" -v "$PWD/models:/models:ro" -p 127.0.0.1:8080:8080 basalt
```

`/data` holds `basalt_config.json` (v2; `tools/migrations/config_v1_to_v2.py` converts an older file) and takes the server's
folder per model under `~/.cache/basalt`, where `HOME` points: its engine log and, when the conversation disk tier is on, that
tier. A pack is read where it lies, so the packs go on `/models` and the config names them by their mount path
(`/models/<pack>.basalt`); paths in the config are relative to the config file. The entrypoint is
`basalt serve --config /data/basalt_config.json --host 0.0.0.0 --voice-dir /data/voice` and arguments after the image name follow it
(`--api-key KEY`).
In `-p 127.0.0.1:8080:8080`, the first port is local to the host and the second must match `server.port` (default 8080).
GPU indices refer to the cards visible inside the container.

The image also holds [speech.cpp](https://github.com/nyosegawa/speech.cpp), built for sm_70, for [the voice](voice.md): its large ear and
Qwen3-TTS's voices run on a card the chat model does not use. `--build-arg SPEECH_CPP=` leaves it out. The files the page's Voice section
downloads go to `/data/voice`, so they outlive the container.

The server runs as `basalt` (uid and gid 1000), which owns `/data` and nothing else, and writes only to `/data` and `/tmp`, so the
image runs with a read-only root. `/data` has to be writable by uid 1000 in the container, a folder Docker created or an older
image wrote included: `sudo chown -R 1000:1000 appdata/basalt` once. A daemon with `userns-remap` runs uid 1000 as the remap
range's start plus 1000 on the host (`grep dockremap /etc/subuid`), so chown to that uid instead. With rootless Docker or Podman,
run the chown in the container:
`docker run --rm --user 0 --entrypoint chown -v "$PWD/appdata/basalt:/data" basalt -R 1000:1000 /data`. With Podman,
`--userns=keep-id:uid=1000,gid=1000` instead keeps a folder its user owns writable.

### Hardened deployment

This example uses one GPU, a read-only root and an API key file. It drops all capabilities and limits the process count.

```sh
docker run -d --name basalt --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=0 \
    --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges --pids-limit 2048 \
    -v "$PWD/appdata/basalt:/data" -v "$PWD/models:/models:ro" -v "$PWD/secrets:/run/secrets:ro" \
    -p 127.0.0.1:8080:8080 basalt --api-key-file /run/secrets/api_key
```

The key is in `secrets/api_key`, readable by uid 1000. The folder is mounted rather than the file, since a runtime may not
create a file's mount point in a read-only root. `--pids-limit` counts threads, and the CPU expert pool scales with core/thread
count: raise it on a machine with very many cores.

Benchmark and quality numbers describe native runs, not the container.

## Platform code

OS code lives only behind the platform layer: [platform code](architecture/platform-code.md).

## FFmpeg for video

Video input loads FFmpeg's shared libraries at run time (libavformat, libavcodec, libavutil and libswscale of release 6, 7, 8 or 9;
the release archives do not include them). Linux: the distribution's runtime packages (`libavformat62` and its siblings on Ubuntu 26.04, `libavformat60`
on 24.04), found by the system loader. Windows: a shared FFmpeg build (`avformat-62.dll` for 8, `avformat-63.dll` for 9, and the rest, from gyan.dev or BtbN) beside
`basalt.exe` or in a `PATH` directory; the current directory is never searched. Without them video is off and the server says why.
`basalt doctor` prints `video input: <release> from <path>` when they load, or a warning with the reason when they do not.
GPU decoding (`--vision` with a GPU number only) needs an FFmpeg build with NVDEC (the distribution packages and the gyan.dev and BtbN
builds have it); without it frames decode on the CPU.

## WSL2

(Lapilli) There is no Linux archive: under WSL2, as under Linux, build from source or use the container image. The engine runs
there on the Windows driver's CUDA libraries (`/usr/lib/wsl/lib`, which forwards to the driver store under
`/usr/lib/wsl/drivers/`).

- A Linux NVIDIA driver package inside the distribution (Ubuntu's `libnvidia-compute-*`, which a CUDA meta-package or unattended
  upgrades can pull in) puts its own `libnvidia-ptxjitcompiler.so.1` in `/usr/lib/x86_64-linux-gnu`. `/usr/lib/wsl/lib` has none,
  so the Windows driver's `libcuda` loads that copy, whose version does not match it, and the engine dies at start with `SIGSEGV`
  inside `cudaGetDeviceCount` (`__cuda_CallJitEntryPoint` in the stack). Remove the package (NVIDIA's WSL guide says not to install
  a Linux driver inside WSL), or put the driver store folder, which holds the matching library, first on the library path:

```sh
export LD_LIBRARY_PATH="$(dirname "$(ls /usr/lib/wsl/drivers/nv_dispi.inf_amd64_*/libnvidia-ptxjitcompiler.so.1 | head -1)"):$LD_LIBRARY_PATH"
```

- If startup spends most of its time on `placed   ram`, check where the `.basalt` file lives. A pack under `/mnt/c`
  is read through the Windows mount even when the executable is on Linux. Try the same pack on the
  [distribution's Linux filesystem](https://learn.microsoft.com/en-us/windows/wsl/filesystems), for example under
  `~/models`. Check free space both inside the distribution and on the Windows drive holding its virtual disk before
  copying. Keep the build and flags fixed and compare cold starts. A warm file cache can hide the difference.
- WSL2 reports every disk as rotational (`lsblk -d -o NAME,ROTA` shows 1 for SSDs too), so the start-up warning that the n-gram
  table is on a rotational disk appears there whatever the drive is.
- WSL2 [limits page-locked host memory](https://docs.nvidia.com/cuda/wsl-user-guide/index.html#known-limitations-for-linux-cuda-applications)
  (`cudaHostAlloc` and `cudaHostRegister` refusals, with `hv_vmbus: Failed to establish GPADL` in the kernel log), far below
  the guest's RAM. Basalt falls back to pageable host memory for resident experts and the image encoder's weights; if the GPU
  sidecar or the default pools hit mapped or pinned allocation errors (such as `verify: mapped staging allocation failed`
  after a failed `cudaHostRegister`), lower `--conversation-cache-mib` / `--checkpoint-pool-mib` (keeping room for at least
  two checkpoints) or try `--vision cpu` (slower, no weight pinning). Under systemd, make sure `/usr/lib/wsl/lib` is on
  `PATH` so `nvidia-smi` is found.

## Windows limitations

- Portable host registrations stay within the visible adapters' DXGI non-local allowances, leaving driver headroom.
  Whole-expert slices retain their own device aliases; the unregistered tail is locked in the working set.
  Qwen and DeepSeek's resident RAM tiers share CUDA host VMM when supported, with ordinary registration as the fallback.
  Host VMM mappings and their pin budget stay scoped to the model's cards, not an extra card visible for an offloaded
  encoder or drafter.
  For host VMM mapped to one adapter, Basalt leaves 2% of the DXGI non-local budget (at least 1 GiB) plus 512 MiB
  for delayed usage updates. Once the tier is in, the buffers of Mistral 5's routed reads may use those 512 MiB, never the
  rest of the reserve. The local VRAM limit can still leave some layers pageable.
  Allocation-backed pins stay in RAM across SLEEP/WAKE; the expert caches can still return their VRAM.
- The driver charges every GPU allocation and all page-locked RAM to the commit charge (RAM plus page file), so a model
  with experts in RAM can need more commit than it uses RAM. A load that cannot pin its memory says how much commit was
  free; when that is near zero, a larger page file lets it load. RAM and commit are judged apart: what the engine puts in
  RAM is sized to fit both (the experts and the host buffers within the free commit charge; those, the reserve and the
  OS file cache's share within the free RAM, since the cache takes no commit charge). The start log says `commit charge`
  when that bounds the plan. A low commit charge alone stops neither a load nor a request, since the GPU's memory may be
  what filled it. Below the RAM reserve the engine parks no conversations in RAM and says `commit charge low`. It stops with
  `commit charge used up` only when under 64 MiB are left and Windows refuses to commit more (a system-managed page file
  grows first).
- A layer split's stage or a tier with peer cards whose RAM tier is sized automatically refills file experts around the
  file cache, so the cache does not grow into the RAM reserve between requests (NTFS runs those reads one at a time,
  since the pack is also mapped). A failed direct read falls back to the file cache. With `--resident-budget-gib` the
  refills stay cached and concurrent: leave room for the file cache when choosing the budget.
- Large pages need "Lock pages in memory" (Administrators). Without it the engine uses 4 KiB pages and says so at start.
- No shared arena files and no cgroup limits. `--ple-io direct` reads through the file cache.
- `basalt serve` runs the Python server as a child.
- The driver gives a V100 no virtual memory (CUDA VMM) under Windows, so the KV pool stays off there (each slot holds its
  whole context, one request at a time unless `--max-running` asks for more), and DeepSeek 4.1 lends a prompt the end of its expert arena
  instead of unmapping it; under Linux it has it.

## Building on Windows

From an *x64 Native Tools Command Prompt for VS 2022* (Ninja needs its environment), with Visual Studio 2022's "Desktop
development with C++" workload and the CUDA Toolkit 12.6 to 12.9 installed after it:

```bat
cmake -S . -B build70 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 -DBUILD_TESTING=ON
cmake --build build70
ctest --test-dir build70 -L cpu -j 8 --output-on-failure
```

Run configure and build with the same console code page and compiler language. If a previous build printed
`/showIncludes` lines and `ninja -C build -t deps` shows zero dependencies for C++ objects, reconfigure and run
`cmake --build build --clean-first` once to replace those objects and their missing header records.

Lapilli is built on x86-64 only. An Arm64 machine takes [Basalt](https://github.com/jesdga95/basalt), whose build there
defaults to compute capability 12.1 and needs CUDA 13.4 or newer ([arm64](arm64.md)).

The executables land in `bin/` whatever the generator is (a Visual Studio generator would otherwise put them in `bin/Release`, away from `data/`).

`-DBASALT_MODELS` builds some models only, as everywhere ([building](building.md#building-only-some-models)).

If tests fail to create fixtures, point `TEMP` and `TMP` into the build tree.

### Checking incremental builds with Ninja

If MSVC's `/showIncludes` prefix differs from the one CMake recorded for Ninja, a header edit can leave objects built
against different layouts. With `-DBUILD_TESTING=ON`, check that Ninja recorded a known C++ header before a full build:

```bat
cmake --build build --target platform_compiler_test
ctest --test-dir build -R "^ninja_header_deps$" --no-tests=error --output-on-failure
```

For Ninja Multi-Config, add `--config Release` to the build and `-C Release` to CTest. A `STALE` entry means the dependency
log no longer matches the object. Rebuild the test target first.

If Ninja reports `#deps 0` or omits `basalt/platform/compiler.hpp`, configure in a fresh build folder and build from the
same Developer command prompt, keeping the compiler language and code page unchanged. With the English MSVC language
pack installed, you can run `set VSLANG=1033` before both steps. If using a compiler cache, retry without it. Repeat
the check in the new folder, then rebuild all targets there. Until the check passes, use `cmake --build build --clean-first`
after each header change.

## Numerics across the two builds

The CPU expert kernels are compiled by MSVC on Windows and GCC on Linux, AVX2 and AVX-512 on x86-64 and NEON on Arm64. On one
commit, `expert_parity` and `pool_test` give 0 failures on both, and the pool output matches the serial run bit for bit.

Greedy tokens can differ across the builds. One build matches itself run to run, so the difference is the host compiler's CPU expert code.
