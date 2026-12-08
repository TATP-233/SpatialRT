<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logos/spatialrt-logo-dark.svg">
    <img alt="SpatialRT" src="docs/assets/logos/spatialrt-logo-light.svg" width="45%">
  </picture>
</p>

<h3 align="center">
Photorealistic embodied interaction at a million FPS, without a graphics pipeline
</h3>

<p align="center">
| <a href="docs/README.md"><b>Documentation</b></a> | <a href="docs/quickstart.md"><b>Quickstart</b></a> | <a href="docs/adapters.md"><b>Simulator Adapters</b></a> | <a href="examples/README.md"><b>Examples</b></a> | <a href="README_zh.md"><b>简体中文</b></a> |
</p>

🔥 **[2026/12]** SpatialRT v0.1.0 is out: the pure-CUDA SplitSpace operator, Scene Capsule bakers, 3D-ESDF collision, `WorldMutator`, and two-line adapters for Isaac Lab, RoboLab, MuJoCo, Unreal Engine 5, AirSim and OpenFlyV2.

---

## About

SpatialRT is a fast and easy-to-use rendering engine for embodied AI and reinforcement learning.

Physics engines already step thousands of worlds on one GPU; the cameras are what hold training back. Graphics pipelines copy the scene for every environment, and they do not start at all on datacenter GPUs without RT cores (A100, A800, H100, H800). SpatialRT has no graphics pipeline. Its operator, **SplitSpace**, bakes the static world once into a Scene Capsule that every environment shares, and draws the robots, objects and other agents on top of it in the same CUDA kernels.

SpatialRT is fast with:

- Pure CUDA C++: no Vulkan, OpenGL / EGL, X11 or RT cores
- One read-only Scene Capsule per scene, shared by every environment on the GPU and baked in 2 to 6 seconds
- Four CUDA kernels that render every camera of every world in each step
- 65,535 concurrent dynamic worlds on one A800, and more than 1M FPS on one RTX 4090
- 893K FPS across 48 A800 GPUs at 97.4% weak scaling

SpatialRT is flexible and easy to use with:

- Two lines of Python to swap the RTX cameras of an existing Isaac Lab or RoboLab task
- Batched FP16 RGB-D that stays in GPU memory, ready for the policy
- Multi-agent rendering: K agents per world that see one another, across N worlds in one batch
- Exact-EDT 3D-ESDF clearance and swept-ray collision queries
- `WorldMutator`: add obstacles, close doors, move furniture, then roll back deterministically
- Scene Capsules baked from meshes on any CUDA GPU, or from Unreal Engine 5.8.2 with Nanite and Lumen
- NVIDIA GPUs from `sm_80` up: A100 / A800, H100 / H800 / H20, L40S, RTX 3090 / 4090

SpatialRT plugs into the simulators you already use:

- Manipulation and locomotion: NVIDIA Isaac Lab 2.2 / 2.3 (PhysX) and 3.0 (Newton / Warp), NVlabs RoboLab, MuJoCo / MJX
- Aerial: AirSim quadrotors and OpenFlyV2 (AeroBrain-1B)
- Unreal Engine 5.8.2: capsule baking and zero-shot evaluation in the live engine
- Any other physics engine that hands out link poses as a tensor

Find every adapter and its options [here](docs/adapters.md).

## Getting Started

Install SpatialRT from source:

```bash
git clone https://github.com/xkqin/SpatialRT-Engine.git
cd SpatialRT-Engine
pip install -e .
```

The CUDA kernels compile for your GPU on first use. Check the setup and run a 1,024-world benchmark:

```bash
spatialrt info
spatialrt smoke-test --num-envs 1024
```

Already have an Isaac Lab or RoboLab task? Launch it with `--headless` (no `--enable_cameras`) and add two lines:

```python
from spatialrt import strip_rtx_cameras_from_env_cfg, attach_spatialrt_to_robolab_env

cams = strip_rtx_cameras_from_env_cfg(env_cfg)                               # 1. take the RTX cameras out
env = gym.make(task_name, cfg=env_cfg)
attach_spatialrt_to_robolab_env(env.unwrapped, cams, width=128, height=128)  # 2. render with SplitSpace
```

Visit our [documentation](docs/README.md) to learn more.

- [Installation](docs/installation.md)
- [Quickstart](docs/quickstart.md)
- [Simulator Adapters](docs/adapters.md)
- [Scene Capsules](docs/scene_capsules.md)
- [SpatialWorld-Bench](docs/spatialworld_bench.md)
- [Architecture](docs/architecture.md)

## Contributing

We welcome and value any contributions: new simulator adapters, scene bakers, benchmarks and fixes.
Ports of SplitSpace to other GPUs (AMD, Intel, Apple silicon, China-made accelerators) are especially welcome.
Please check out [Contributing to SpatialRT](.github/CONTRIBUTING.md) for how to get involved.

## Citation

If you use SpatialRT for your research, please cite our technical report:

```bibtex
@article{qin2026spatialrt,
  title   = {SpatialRT: Memory-Efficient Rendering for Massively Parallel Embodied Tasks Across Simulators},
  author  = {Qin, Xukun and Zhang, Pingrui and Wang, Haotian and Gao, Xianqiang and You, Zhongrui and Liu, Junli and Wang, Zhigang and Zhao, Bin},
  year    = {2026}
}
```

## Contact Us

- For bug reports, questions and feature requests, please use GitHub [Issues](https://github.com/xkqin/SpatialRT-Engine/issues)

## License

SpatialRT is released under the [Apache License 2.0](LICENSE).
