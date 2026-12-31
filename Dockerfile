# syntax=docker/dockerfile:1
#
# Container image for Lapilli (Basalt on V100): the engine, the Python server and
# its venv on an NVIDIA CUDA 12.6 runtime.
#
# Build from the repository root:
#   docker build -t basalt .
#
# The host needs NVIDIA V100 GPUs (compute capability 7.0) and a driver that
# supports CUDA 12.6. The GPUs reach the container through the NVIDIA container
# runtime. Building needs no GPU: the engine is compiled for sm_70 with no
# device present, and nothing runs CUDA during the build.
#
# The tree inside the image is a release archive's, with the venv already
# installed: bin/, serve/, tools/, data/, docs/ and .venv/ under one top directory. A
# binary finds its install root as the directory above itself, and reads the
# expert profiles from <install root>/data/profiles, execs the python of
# <install root>/.venv for `basalt serve` and looks for the basalt-vision
# sidecar beside itself. The top directory is the same fixed path in both stages
# because the venv's own scripts name it absolutely.
#
# The server runs as the unprivileged user basalt (uid and gid 1000) and writes
# only to /data and /tmp, so the image runs with a read-only root
# (--read-only --tmpfs /tmp). See docs/platforms.md#container-image.
#
# Mounts:
#   /data    basalt_config.json (v2; tools/migrations/config_v1_to_v2.py converts
#            an older file), its totals file beside it and, since HOME is pinned
#            there, the server's folder per model under ~/.cache/basalt: its
#            engine log and, when the conversation disk tier is on, that tier;
#            and the files the page's Voice card downloads (/data/voice).
#            Writable by uid 1000.
#   /models  the .basalt model files, read-only

ARG CUDA_TAG=12.6.3

# ------------------------------------------------------------------ build stage
FROM nvcr.io/nvidia/cuda:${CUDA_TAG}-devel-ubuntu24.04 AS builder

# Models built into the image (cmake -DBASALT_MODELS): by default the eight model families of the eleven models
# Lapilli serves, the release's list (DaisyRose-27B and Tinfield-1 are fine-tunes of the 27B and the Flash-Next),
# which is also what "all" builds for a V100. A semicolon list of architecture ids from BASALT_BUILTIN_MODELS
# (see cmake/models.cmake) builds only those.
ARG BASALT_MODELS="qwen4exp;deepseek41;qwen35;qwen35moe;hy4flash;inkling2;gemma4;mistral5"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates cmake git ninja-build python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/basalt
COPY . /opt/basalt/

# The build makes .venv with uv (cmake/python_env.cmake) on the image's /usr/bin/python3, which the final stage has at the
# same path: never on a Python uv would download into the builder's home, which the final stage does not copy.
# COPY preserves checkout modes. Keep the shipped sources readable by the runtime user even with umask 077.
# The web-only docs are removed after the build, which stamps a checkout with missing tracked files as modified.
RUN chmod -R a+rX,go-w serve tools data docs pyproject.toml uv.lock LICENSE THIRD_PARTY_LICENSES \
    && cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS="${BASALT_MODELS}" \
       -DCMAKE_CUDA_ARCHITECTURES=70 \
    && UV_PYTHON=/usr/bin/python3 UV_PYTHON_PREFERENCE=only-system UV_PYTHON_DOWNLOADS=never \
       cmake --build build -j"$(nproc)" \
    && rm -rf docs/img docs/community docs/assets

# ------------------------------------------------------------ speech.cpp's stage
# (Lapilli, v0.14) speech.cpp (MIT), as its author publishes the source, built for sm_70: the voice's large ear and
# Qwen3-TTS's voices, on a card the chat model does not use (docs/voice.md). --build-arg SPEECH_CPP= leaves it out: the
# voice then listens and speaks on the processor.
FROM nvcr.io/nvidia/cuda:${CUDA_TAG}-devel-ubuntu24.04 AS speech

ARG SPEECH_CPP=v0.17.0
ARG SPEECH_CPP_COMMIT=f33ceceeea6c265e4cc820356c179bc43746be5c

RUN mkdir -p /out && if [ -n "${SPEECH_CPP}" ]; then \
        apt-get update \
        && apt-get install -y --no-install-recommends ca-certificates cmake git \
        && rm -rf /var/lib/apt/lists/* \
        && git clone --depth 1 --recurse-submodules --shallow-submodules --branch "${SPEECH_CPP}" \
            https://github.com/nyosegawa/speech.cpp /speech.cpp \
        && test "$(git -C /speech.cpp rev-parse HEAD)" = "${SPEECH_CPP_COMMIT}" \
        && cmake -S /speech.cpp -B /speech.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
            -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_CUDA_NO_PEER_COPY=ON -DGGML_CUDA_FA=OFF -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF \
        && cmake --build /speech.cpp/build --target speech-cli -j"$(nproc)" \
        && cp /speech.cpp/build/speech /out/; \
    fi

# ----------------------------------------------------------------- final stage
FROM nvcr.io/nvidia/cuda:${CUDA_TAG}-runtime-ubuntu24.04

# The base already carries cuBLAS, the one CUDA library the engine loads (the
# CUDA runtime is linked into it). python3 is what the venv's python points at;
# the FFmpeg libraries are loaded at run time for video input.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates libavcodec60 libavformat60 libavutil58 libgomp1 libswscale7 python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/basalt

# The runtime tree: the binaries, the server and the tools it imports, the data/
# the engine reads, the docs, the venv, and the licences.
COPY --from=builder /opt/basalt/.venv            /opt/basalt/.venv
COPY --from=builder /opt/basalt/bin              /opt/basalt/bin
COPY --from=speech  /out/                        /opt/basalt/bin/
COPY --from=builder /opt/basalt/serve            /opt/basalt/serve
COPY --from=builder /opt/basalt/tools            /opt/basalt/tools
COPY --from=builder /opt/basalt/data             /opt/basalt/data
COPY --from=builder /opt/basalt/docs             /opt/basalt/docs
COPY --from=builder /opt/basalt/pyproject.toml \
                  /opt/basalt/uv.lock \
                  /opt/basalt/
COPY --from=builder /opt/basalt/LICENSE \
                  /opt/basalt/THIRD_PARTY_LICENSES \
                  /opt/basalt/

# The bytecode is compiled here, as the read-only tree cannot take it at run
# time; unchecked-hash keeps it valid whatever the files' times.
RUN python3 -m compileall -q -j 0 --invalidation-mode unchecked-hash \
        /opt/basalt/serve /opt/basalt/tools /opt/basalt/.venv/lib

# The ubuntu base's own uid 1000 user gives way to basalt, which owns /data and
# nothing else: the tree under /opt/basalt stays root's.
RUN if getent passwd ubuntu >/dev/null; then userdel ubuntu && rm -rf /home/ubuntu; fi \
    && if getent group ubuntu >/dev/null; then groupdel ubuntu; fi \
    && groupadd --gid 1000 basalt \
    && useradd --uid 1000 --gid basalt --home-dir /data --no-create-home --shell /usr/sbin/nologin basalt \
    && mkdir -p /data /models \
    && chown basalt:basalt /data

ENV HOME=/data \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/basalt/bin:$PATH

USER 1000:1000

# Check the same import the server needs before it starts.
RUN .venv/bin/python -c "import serve.doctor"

# Serve the config from the /data mount, bound to 0.0.0.0 so a mapped port
# reaches the server (loopback is the built-in default). Arguments given after
# the image name follow the entrypoint, e.g. --api-key KEY. The served port is
# server.port (8080) and the host mapping has to match it. The voice's files go to the /data mount, so that they
# outlive the container.
EXPOSE 8080

ENTRYPOINT ["basalt", "serve", "--config", "/data/basalt_config.json", "--host", "0.0.0.0", "--voice-dir", "/data/voice"]
