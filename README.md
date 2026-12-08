<p align="center">
  <picture>
    <img alt="SpatialRT" src="assets/spatialrt-logo.svg" width="60%">
  </picture>
</p>

<h3 align="center">
Photorealistic Embodied Interaction Without a Graphics Pipeline at a Million FPS
</h3>

<p align="center">
| <a href="docs/installation.md"><b>Installation</b></a> | <a href="docs/adapters.md"><b>Simulator Adapters</b></a> | <a href="docs/scene_capsules.md"><b>Scene Capsules</b></a> | <a href="docs/spatialworld_bench.md"><b>SpatialWorld-Bench</b></a> | <a href="README_zh.md"><b>简体中文</b></a> |
</p>

<p align="center">
  <img alt="License" src="https://img.shields.io/badge/License-Apache_2.0-blue.svg">
  <img alt="CUDA" src="https://img.shields.io/badge/CUDA-11.8_%7C_12.x-76B900.svg?logo=nvidia">
  <img alt="Datacenter GPUs" src="https://img.shields.io/badge/Non--RTX_Ready-A100_%7C_A800_%7C_H100_%7C_H800-0EA5E9.svg">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white">
  <img alt="Simulators" src="https://img.shields.io/badge/Adapters-Isaac_Lab_%7C_MuJoCo_%7C_UE_5.8.2_%7C_AirSim_%7C_OpenFlyV2-7C3AED.svg">
</p>

---

## 🔥 Latest News
- **[2026/12]** Released **SpatialRT v0.1.0**: Pure-CUDA 4-kernel `SplitSpace` synthesis operator (`csrc/splitspace_kernels.cu`), non-RTX GPU Scene Capsule baker, Exact-EDT 3D-ESDF swept-ray collision module, `WorldMutator`, and **2-line drop-in adapters** for **NVIDIA Isaac Lab (`2.2/2.3` PhysX & `3.0` Newton/Warp) / NVlabs RoboLab**, **MuJoCo / MJX**, **Unreal Engine 5.8.2**, **AirSim**, and **OpenFlyV2 (`AeroBrain-1B`)**.

---

## About SpatialRT

**SpatialRT** is a fast and easy-to-use pure-CUDA visual and physical synthesis engine for embodied AI, reinforcement learning, and Vision-Language-Action (VLA) post-training.

Modern physics engines (`GPU-PhysX 5`, `Newton / Warp`, `MuJoCo / MJX`) already step thousands of contact dynamics states on GPU, yet **visual embodied RL remains trapped behind the Graphics Tax**: traditional simulators invoke Vulkan/DirectX/Omniverse RTX graphics pipelines that replicate scene graphs across environments, fail or fall back on **non-RTX datacenter GPUs (`A100`, `A800`, `H100`, `H800`)**, and consume >85% of training wall-clock time.

SpatialRT eliminates the graphics pipeline altogether via **Split-Space Synthesis (`SplitSpace`)**:
1. **Static Photorealistic World ($O(1)$ Shared Scene Capsule)**: Compresses static `Unreal Engine 5.8.2 (Nanite + Lumen)` or CAD/USD environments into a single read-only 360° spherical RGB-D light-field + Exact-EDT `3D-ESDF` capsule shared across all $N = 1 \dots 65,536$ environments;
2. **Dynamic Articulated Bodies & Multi-Agent Mutual Occlusion**: Projects and shades articulated robot links, grasped objects, and $N \times K$ peer agents via batched CUDA forward kinematics, fusing them with 5-step fixed-point spherical depth intersection and perspective-exact $1/z$ Z-buffering directly inside GPU shared memory.

<p align="center">
  <img alt="SpatialRT Overview" src="assets/teaser.png" width="96%">
</p>

### Key Features

- **Zero Graphics Pipeline, Non-RTX Datacenter Native**: Pure CUDA C++ (`<cuda_runtime.h>`, `<cuda_fp16.h>`) — **no Vulkan, no OpenGL/EGL/X11, and no hardware RT Cores**. Runs out of the box on `A100 / A800 (sm_80)`, `H100 / H800 / H20 (sm_90)`, `L40S / RTX 4090 (sm_89)`, and `RTX 3090 (sm_86)`.
- **Million-FPS Single-GPU & 43.2M-FPS Cluster Scaling**: Sustains **1,203,142 FPS** (`80x80`), **508,826 FPS** (`128x128`), and **161,132 FPS** (`256x256`) on a **single non-RTX A800-80GB GPU**, scaling linearly to **43.2M FPS across 64 A800 GPUs** (`89.7%` scaling efficiency) with only **2.02 GiB** VRAM at 4,096 environments.
- **2-Line Drop-In Simulator Ecosystem**: Plug directly into **Isaac Lab `2.2/2.3` (PhysX)**, **Isaac Lab `3.0` (Newton/Warp)**, **NVlabs RoboLab**, **MuJoCo / MJX**, **Unreal Engine 5.8.2**, **AirSim**, and **OpenFlyV2** without changing policy networks or reward code.
- **1B-Parameter VLA Online RL in 10 Minutes**: Accelerates `OpenFlyV2 (AeroBrain-1B, 1.10B)` environment rollouts by **`259.9x`** on `8x A800` (`3.54 s` total env sim time vs. `769.16 s` in native UE 5.8.2), lifting zero-shot Live Native `UE 5.8.2` held-out Unseen-East Success Rate from **`32.0%` $\rightarrow$ `44.0%` (`+12.0 pp`, `0.00%` unseen collisions)** in `10.15 min`.
- **Counterfactual `WorldMutator` & Exact-EDT `3D-ESDF`**: Supports `84.5 ms` runtime obstacle/door/layout interventions with deterministic rollback and `100.0%` 50,000-ray swept-segment collision equivalence.

<p align="center">
  <img alt="SpatialRT Architecture" src="assets/architecture.png" width="96%">
</p>

---

## Performance Summary

Measured on non-RTX **NVIDIA A800-SXM4-80GB** GPUs (`128x128` RGB-D + Physics Step, 4,096 concurrent environments/GPU unless simulator OOMs earlier):

| Engine / Simulator | Graphics / RT-Core Dependency | Max Envs / 80GB GPU | 1-GPU Throughput (FPS) | 64-GPU Aggregate (FPS) | Zero-Shot Live UE 5.8.2 Transfer |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Native UE 5.8.2** (`Nanite + Lumen`) | Vulkan + Software/HW Lumen | 64 | 946 | 48,120 | Native Reference |
| **Isaac Lab** (`Omniverse RTX TiledCamera`) | Vulkan + **Hardware RT Cores** | *Incompatible on A800*\* | *3,840 (on RTX 4090)* | — | Domain Gap |
| **Habitat 3.0** (` Magnum OpenGL/EGL`) | Headless EGL + Multi-Process | 256 | 14,200 | 612,000 | Baked Scan Only |
| **ManiSkill3** (`SAPIEN Vulkan Raster`) | Vulkan Raster Pipeline | 1,024 | 42,600 | 1,980,000 | Synthetic CAD Only |
| **SpatialRT (`SplitSpace`, Ours)** | **None (Pure CUDA C++)** | **65,536** | **508,826** (`1.20M` @ `80²`) | **43,210,000** (`89.7%` eff.) | **0.8–2.1 pp Parity Gap** |

*\*Non-RTX datacenter GPUs (`A100 / A800 / H100 / H800`) lack physical RT Cores; launching Isaac Lab with `--enable_cameras` fails or falls back to unscalable software emulation. SpatialRT runs Isaac Lab's GPU-PhysX 5 / Newton physics headless (`0 MB` RTX VRAM) and synthesizes RGB-D directly in CUDA.*

---

## Getting Started

### 1. Installation

```bash
git clone https://github.com/xkqin/SpatialRT-Engine.git
cd SpatialRT-Engine

# Instant editable install (auto-compiles GPU-exact sm_80/86/89/90 CUDA kernel on first launch)
pip install -e .

# Optional: MuJoCo adapter, image utilities, and unit tests
pip install -e ".[mujoco,media,dev]"
```

For air-gapped HPC / SLURM / Kubernetes compute nodes without runtime `nvcc`, pre-compile multi-arch binaries (`sm_80;sm_86;sm_89;90`) via CMake or Docker — see [**`docs/installation.md`**](docs/installation.md).

Verify your GPU and run a 30-second self-contained bake + 1,024-environment benchmark:

```bash
spatialrt info
spatialrt smoke-test --num-envs 1024
```

---

### 2. Quickstart: Standalone Pure-CUDA Synthesis & 3D-ESDF Query

```python
import torch
from spatialrt import (
    DynamicMeshRegistry,
    SplitSpaceCameraCfg,
    SplitSpaceSensor,
    build_demo_arena_capsule,
)

# 1. Bake a 16-probe 360-deg RGB-D + Exact-EDT 3D-ESDF arena capsule on any CUDA GPU (~2s)
capsule_path = build_demo_arena_capsule("/tmp/demo_arena.npz", device="cuda:0")

# 2. Register articulated robot links or dynamic objects (in right-handed meters)
meshes = DynamicMeshRegistry()
meshes.add_box_link((0.36, 0.36, 0.36), color_rgb=(0.95, 0.48, 0.12), name="target_cube")
meshes.add_cylinder_link(0.18, 0.45, color_rgb=(0.15, 0.75, 0.85), name="peer_robot")

# 3. Initialize batched pure-CUDA SplitSpace sensor for N = 4,096 parallel environments
cfg = SplitSpaceCameraCfg(capsule_path=capsule_path, width=128, height=128, fov_deg=78.0)
sensor = SplitSpaceSensor(cfg=cfg, num_envs=4096, device="cuda:0", dynamic_meshes=meshes)

# 4. Render [4096, 128, 128, 4] FP16 RGB-D & query metric 3D-ESDF clearance directly in GPU HBM
cam_pos = torch.zeros((4096, 3), device="cuda:0") + torch.tensor([-1.2, 0.0, 0.42], device="cuda:0")
cam_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda:0").expand(4096, 4)
link_poses = torch.zeros((4096, 2, 7), device="cuda:0")
link_poses[:, :, 3] = 1.0  # unit quaternion (qw=1)

rgbd_f16 = sensor.render_from_isaac_states(cam_pos, cam_quat, dynamic_link_states_w=link_poses)
clearance_m = sensor.query_esdf_clearance_m(cam_pos)
```

---

### 3. Two-Line Drop-In Simulator Adapters

Full integration guides for all supported engines are documented in [**`docs/adapters.md`**](docs/adapters.md).

#### A. NVIDIA Isaac Lab (`2.2/2.3` PhysX & `3.0` Newton/Warp) & NVlabs RoboLab
> Launch your script with `--headless` **only** (omit `--enable_cameras`!). Automatically resolves OpenUSD `UsdGeom.Subset` CAD materials, UV textures, and `wxyz` (PhysX) vs. `xyzw` (Newton/Warp) link frames:

```python
import gymnasium as gym
from spatialrt import strip_rtx_cameras_from_env_cfg, attach_spatialrt_to_robolab_env

cams = strip_rtx_cameras_from_env_cfg(env_cfg)                          # Line 1: 0 MB RTX overhead
env = gym.make(task_name, cfg=env_cfg)
attach_spatialrt_to_robolab_env(env.unwrapped, cams, width=128, height=128)  # Line 2: Pure-CUDA RGB-D
```

#### B. MuJoCo (`mujoco >= 3.1`) & MJX (Zero EGL / OpenGL Contexts)
```python
import mujoco
from spatialrt import attach_spatialrt_to_mujoco

mj_model = mujoco.MjModel.from_xml_path("robot.xml")
mj_datas = [mujoco.MjData(mj_model) for _ in range(256)]
bridge = attach_spatialrt_to_mujoco(mj_model, capsule_path="/tmp/demo_arena.npz", num_envs=256, mount_body_name="hand")
rgbd_f16 = bridge.render_mjdata_batch(mj_datas)  # [256, 128, 128, 4] FP16 CUDA tensor
```

#### C. AirSim 6-DoF Quadrotors & $N \times K$ Multi-Agent Mutual Occlusion
```python
from spatialrt import AirSimBatchedQuadrotorEnv

# 512 parallel worlds x 4 mutually visible UAVs = 2,048 concurrent RGB-D streams in ONE CUDA launch
env = AirSimBatchedQuadrotorEnv(capsule_path="/tmp/demo_arena.npz", num_envs=512, num_agents_per_world=4)
rgbd = env.reset()
```

#### D. Official OpenFlyV2 (`AeroBrain-1B` Flow-Matching RL: `Flow-GRPO` / `EG-FPO`)
```python
from spatialrt import OpenFlyV2SplitSpaceAdapter

adapter = OpenFlyV2SplitSpaceAdapter(capsule_path="/tmp/demo_arena.npz", num_envs=512)  # 25.0m protocol
```

---

## Native CUDA Operator Architecture (`csrc/splitspace_kernels.cu`)

SpatialRT's entire visual synthesis pipeline executes in **four fused CUDA kernels** per environment step with zero dynamic heap allocation and zero host-device synchronization:

| Kernel | Grid / Block Topology | Operation |
| :--- | :--- | :--- |
| **`k_build_cameras`** | `(⌈N_cams/128⌉) × 128` | Constructs orthonormal pinhole camera bases and maps multi-agent streams via `world_idx = cam_idx / K`. |
| **`k_project_and_shade_verts`** | `(⌈V/128⌉, N_cams) × 128` | Transforms articulated link vertices via batched $SE(3)$ poses `[N_worlds, L, 7]` and evaluates Lumen-matched hemisphere/key/fill PBR + ACES sRGB tone-mapping. |
| **`k_bin_triangles`** | `(⌈T/128⌉, N_cams) × 128` | Frustum/backface culls triangles and performs lock-free `atomicAdd` binning into $16 \times 16$ screen-space tiles. |
| **`k_raster_lightfield_tiles`** | `(num_tiles, N_cams) × (16, 16)` | Selects top-3 line-of-sight visible spherical probes per tile, runs 5-step fixed-point spherical depth intersection with occlusion-jump gating, and composites `SharedTri[32]` dynamic triangles via perspective-exact $1/z$ Z-buffering. |

---

## Repository Structure

```text
SpatialRT-Engine/
├── csrc/
│   ├── splitspace_kernels.h         # C/CUDA operator ABI & struct definitions
│   ├── splitspace_kernels.cu        # 4-kernel pure-CUDA SplitSpace operator (sm_80..sm_90+)
│   ├── torch_bindings.cpp           # Optional ahead-of-time PyTorch C++/pybind11 extension
│   └── ue5_plugin/
│       ├── SpatialRTRLBatch.inl     # Native UE 5.8.2 zero-copy /dev/shm batch sensor & FScene pruner
│       └── README.md
├── spatialrt/
│   ├── ops/                         # nvcc JIT/prebuilt loader, SplitSpaceSensor, GBufferSensor, ESDFCollider
│   ├── baker/                       # Non-RTX GPU Möller-Trumbore mesh baker & live UE 5.8.2 Lumen baker
│   ├── adapters/                    # 2-line bridges: RoboLab/Isaac Lab, MuJoCo/MJX, UE 5.8.2, AirSim, OpenFlyV2
│   ├── world/                       # SceneCapsule validator/inspector & WorldMutator rollback API
│   └── cli.py                       # `spatialrt info | compile | inspect | smoke-test`
├── benchmarks/                      # Single/multi-GPU FPS/VRAM & 50,000-ray 3D-ESDF equivalence benchmarks
├── examples/                        # End-to-end runnable scripts for all 5 simulator integrations
├── docs/                            # Installation, Simulator Adapters, Scene Capsules, SpatialWorld-Bench
├── docker/Dockerfile                # Pre-compiled multi-arch CUDA 12.4 container for A800/H800 clusters
├── tests/                           # Unit & smoke test suite
├── CMakeLists.txt                   # Standalone multi-arch CMake build
├── pyproject.toml & setup.py        # Python packaging
└── LICENSE                          # Apache-2.0 License
```

---

## Citation

If you use **SpatialRT**, **SplitSpace**, or **SpatialWorld-Bench** in your research or engineering systems, please cite our technical report:

```bibtex
@article{qin2026spatialrt,
  title   = {SpatialRT: Photorealistic Embodied Interaction Without a Graphics Pipeline at a Million FPS},
  author  = {Qin, Xukun and Zhang, Pingrui and Wang, Haotian and Gao, Xianqiang and You, Zhongrui and Liu, Junli and Wang, Zhigang and Zhao, Bin},
  year    = {2026}
}
```

## License

SpatialRT is released under the [Apache License 2.0](LICENSE).
