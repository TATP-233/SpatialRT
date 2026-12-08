<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logos/spatialrt-logo-dark.svg">
    <img alt="SpatialRT" src="docs/assets/logos/spatialrt-logo-light.svg" width="45%">
  </picture>
</p>

<h3 align="center">
无需图形管线、百万帧级的逼真具身交互引擎
</h3>

<p align="center">
| <a href="docs/README.md"><b>文档</b></a> | <a href="docs/quickstart.md"><b>快速上手</b></a> | <a href="docs/adapters.md"><b>仿真器适配</b></a> | <a href="examples/README.md"><b>示例</b></a> | <a href="README.md"><b>English</b></a> |
</p>

🔥 **[2026/12]** SpatialRT v0.1.0 发布：纯 CUDA 的 SplitSpace 算子、场景胶囊烘焙器、3D-ESDF 碰撞查询、`WorldMutator`，以及 Isaac Lab、RoboLab、MuJoCo、Unreal Engine 5、AirSim、OpenFlyV2 的两行适配器。

---

## 关于

SpatialRT 是一个快速、易用的具身智能与强化学习渲染引擎。

物理引擎早已能在一张 GPU 上同时推进成千上万个世界，拖慢训练的是相机。图形管线要给每个环境复制一份场景，而且在没有 RT Core 的数据中心卡（A100、A800、H100、H800）上根本起不来。SpatialRT 不用图形管线：它的算子 **SplitSpace** 把静态世界一次烘焙成所有环境共享的场景胶囊，再在同一组 CUDA kernel 里把机器人、物体和其他智能体画上去。

SpatialRT 快在：

- 纯 CUDA C++：不需要 Vulkan、OpenGL / EGL、X11，也不需要 RT Core
- 每个场景一份只读的场景胶囊，整张卡上所有环境共享，烘焙只要 2 到 6 秒
- 每一步由四个 CUDA kernel 渲染所有世界的所有相机
- 一张 A800 上同时跑 65,535 个动态世界；一张 RTX 4090 上超过 100 万 FPS
- 48 张 A800 合计 89.3 万 FPS，弱扩展效率 97.4%

SpatialRT 好用在：

- 两行 Python 换掉现有 Isaac Lab 或 RoboLab 任务里的 RTX 相机
- 批量 FP16 RGB-D 直接留在显存里，策略网络拿来就用
- 多智能体渲染：每个世界 K 个智能体互相可见，N 个世界一批算完
- Exact-EDT 3D-ESDF 净空查询与扫掠射线碰撞检测
- `WorldMutator`：加障碍、关门、挪家具，再确定性地回滚
- 场景胶囊可以在任意 CUDA GPU 上从网格烘焙，也可以从 Unreal Engine 5.8.2（Nanite + Lumen）烘焙
- 支持 `sm_80` 及以上的 NVIDIA GPU：A100 / A800、H100 / H800 / H20、L40S、RTX 3090 / 4090

SpatialRT 接入你已经在用的仿真器：

- 操作与行走：NVIDIA Isaac Lab 2.2 / 2.3（PhysX）和 3.0（Newton / Warp）、NVlabs RoboLab、MuJoCo / MJX
- 空中：AirSim 四旋翼、OpenFlyV2（AeroBrain-1B）
- Unreal Engine 5.8.2：烘焙场景胶囊，并在实时引擎里做零样本评测
- 其他任何能以张量给出连杆位姿的物理引擎

全部适配器和参数见[这里](docs/adapters.md)。

## 快速上手

从源码安装：

```bash
git clone https://github.com/xkqin/SpatialRT-Engine.git
cd SpatialRT-Engine
pip install -e .
```

CUDA kernel 在第一次调用时按你的 GPU 自动编译。检查环境并跑一个 1,024 个世界的测速：

```bash
spatialrt info
spatialrt smoke-test --num-envs 1024
```

已经有 Isaac Lab 或 RoboLab 任务？只加 `--headless` 启动（不要加 `--enable_cameras`），再加两行：

```python
from spatialrt import strip_rtx_cameras_from_env_cfg, attach_spatialrt_to_robolab_env

cams = strip_rtx_cameras_from_env_cfg(env_cfg)                               # 1. 拿掉 RTX 相机
env = gym.make(task_name, cfg=env_cfg)
attach_spatialrt_to_robolab_env(env.unwrapped, cams, width=128, height=128)  # 2. 改用 SplitSpace 渲染
```

更多内容见[文档](docs/README.md)：

- [安装](docs/installation.md)
- [快速上手](docs/quickstart.md)
- [仿真器适配](docs/adapters.md)
- [场景胶囊](docs/scene_capsules.md)
- [SpatialWorld-Bench](docs/spatialworld_bench.md)
- [架构](docs/architecture.md)

## 参与贡献

欢迎任何形式的贡献：新的仿真器适配器、场景烘焙器、测速脚本和修复。
特别欢迎把 SplitSpace 移植到其他 GPU（AMD、Intel、Apple 芯片、国产加速卡）。
参与方式见 [Contributing to SpatialRT](.github/CONTRIBUTING.md)。

## 引用

如果 SpatialRT 对你的研究有帮助，请引用我们的技术报告：

```bibtex
@article{qin2026spatialrt,
  title   = {SpatialRT: Memory-Efficient Rendering for Massively Parallel Embodied Tasks Across Simulators},
  author  = {Qin, Xukun and Zhang, Pingrui and Wang, Haotian and Gao, Xianqiang and You, Zhongrui and Liu, Junli and Wang, Zhigang and Zhao, Bin},
  year    = {2026}
}
```

## 联系我们

- 问题反馈、使用疑问和功能建议，请提 GitHub [Issues](https://github.com/xkqin/SpatialRT-Engine/issues)

## 许可证

SpatialRT 以 [Apache License 2.0](LICENSE) 开源。
