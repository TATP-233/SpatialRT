# Installation Guide

SpatialRT is a pure-CUDA embodied visual & physical interaction engine (`csrc/splitspace_kernels.cu`). Unlike traditional graphics simulators (Vulkan, OpenGL/EGL), **SpatialRT requires zero graphics drivers, zero X11/Wayland/EGL display servers, and zero hardware RT Cores**.

---

## 1. Supported Hardware & Software Matrix

| Component | Supported Configurations | Notes |
| :--- | :--- | :--- |
| **Datacenter GPUs (Non-RTX)** | NVIDIA **A100**, **A800** (`sm_80`), **H100**, **H800**, **H20** (`sm_90`), **L40S** (`sm_89`) | Primary target; zero RT-Core dependency |
| **Workstation GPUs (RTX)** | NVIDIA **RTX 3090 / A6000** (`sm_86`), **RTX 4090 / 6000 Ada** (`sm_89`), **RTX 5090** (`sm_120`) | Full compatibility on Linux & Windows |
| **Operating System** | Linux (`x86_64` / `aarch64`, Ubuntu 20.04/22.04/24.04, CentOS/Rocky 8+), Windows 10/11 (`x64`) |  |
| **Python** | `3.10`, `3.11`, `3.12` | Matches modern PyTorch |
| **CUDA Toolkit** | CUDA `11.8` or `12.1` – `12.8` (`nvcc` in `PATH` or `$CUDA_HOME`) | Required once per GPU architecture for kernel compilation |
| **PyTorch** | `torch >= 2.1` (CUDA build matching your driver) | Zero-copy tensor pointers passed directly to `SplitSpace` |

---

## 2. Install from Source (Recommended — Instant JIT Mode)

Like modern GPU kernel libraries, SpatialRT's default editable installation completes in **< 3 seconds** and automatically compiles an architecture-exact binary (`-O3 --use_fast_math -arch=sm_XX`) on first GPU launch, caching it in `$SPATIALRT_CACHE_DIR`:

```bash
git clone https://github.com/xkqin/SpatialRT.git
cd SpatialRT

# Core installation (PyTorch + NumPy + Pure-CUDA SplitSpace JIT)
pip install -e .

# Optional extras: MuJoCo demo, image/video tools, and test suite
pip install -e ".[mujoco,media,dev]"
```

Verify your installation and compile the `SplitSpace` CUDA shared library for your active GPU:

```bash
# 1. Inspect detected GPUs, SM versions, and nvcc path
spatialrt info

# 2. Ahead-of-time compile & cache libspatialrt_cuda for cuda:0
spatialrt compile

# 3. Bake a 16-probe 3D-ESDF arena capsule and run a 1,024-env throughput smoke test
spatialrt smoke-test --num-envs 1024
```

---

## 3. Ahead-of-Time Multi-Arch Build (Air-Gapped HPC / SLURM / Kubernetes Nodes)

If your training compute nodes do **not** have `nvcc` mounted at runtime, pre-compile a multi-architecture binary (`sm_80;sm_86;sm_89;90`) on a build node or inside your container image using either **CMake** or **PyTorch `CUDAExtension`**:

### Option A: Standalone CMake Shared Library (`spatialrt/_bin/libspatialrt_cuda.so`)
```bash
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="80;86;89;90"
cmake --build build -j
cmake --install build --prefix .

pip install --no-build-isolation -e .
```
When `spatialrt/_bin/libspatialrt_cuda.so` (Linux) or `spatialrt_cuda.dll` (Windows) is present, `spatialrt.ops.compiler` loads it directly and never invokes `nvcc` at runtime.

### Option B: Ahead-of-Time PyTorch C++ Extension (`spatialrt._C`)
```bash
export TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"
export SPATIALRT_BUILD_CUDA_EXT=1
pip install --no-build-isolation -e .
```

---

## 4. Docker Container

Build a ready-to-run CUDA 12.4 container pre-compiled for `sm_80`, `sm_86`, `sm_89`, and `sm_90`:

```bash
docker build -t spatialrt:latest -f docker/Dockerfile .
docker run --gpus all --ipc=host -it spatialrt:latest spatialrt smoke-test --num-envs 2048
```

---

## 5. Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `SPATIALRT_CACHE_DIR` | `/tmp/spatialrt_cuda_cache` | Directory caching JIT-compiled `libspatialrt_cuda_<sm>_<hash>.so/.dll` |
| `CUDA_HOME` / `CUDA_PATH` | Auto-detected | Path to CUDA Toolkit root containing `bin/nvcc` |
| `SPATIALRT_BUILD_CUDA_EXT` | `0` | Set to `1` during `pip install` to compile `csrc/torch_bindings.cpp` (`spatialrt._C`) |
| `TORCH_CUDA_ARCH_LIST` | `"8.0;8.6;8.9;9.0"` | Target SM list when `SPATIALRT_BUILD_CUDA_EXT=1` |

---

## 6. Troubleshooting

- **`RuntimeError: Could not find nvcc to compile SpatialRT SplitSpace kernels`**:
  Export `CUDA_HOME=/usr/local/cuda` (or load your cluster's CUDA module via `module load cuda/12.4`) and re-run `spatialrt compile`, or pre-build via CMake on a login node (`Section 3`).
- **NFS File-Lock Contention Across Multi-Node Distributed Jobs**:
  `spatialrt.ops.compiler` automatically stages compiled `.so`/`.dll` binaries into node-local `/tmp/libspatialrt_cuda_*_<pid>.so` before calling `dlopen`, eliminating NFS lock stalls on 64-GPU distributed SLURM runs.
