# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Non-RTX Datacenter (A100/A800/H100/H800/H20) & RTX Workstation Container for SpatialRT
# Usage:
#   docker build -t spatialrt:latest -f docker/Dockerfile .
#   docker run --gpus all --ipc=host -it spatialrt:latest spatialrt smoke-test

FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0" \
    SPATIALRT_CACHE_DIR="/root/.cache/spatialrt"

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-dev git cmake ninja-build build-essential \
    libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/spatialrt

RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel && \
    python3 -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu124 && \
    python3 -m pip install --no-cache-dir numpy scipy Pillow opencv-python-headless mujoco pytest

COPY . /workspace/spatialrt

# Pre-compile multi-arch libspatialrt_cuda.so (sm_80, sm_86, sm_89, sm_90) + ahead-of-time PyTorch extension
RUN cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="80;86;89;90" && \
    cmake --build build -j && \
    cmake --install build --prefix . && \
    SPATIALRT_BUILD_CUDA_EXT=1 python3 -m pip install --no-build-isolation -e .

CMD ["spatialrt", "info"]
