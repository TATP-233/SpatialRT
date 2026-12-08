<p align="center">
  <picture>
    <img alt="SpatialRT" src="assets/spatialrt-logo.svg" width="60%">
  </picture>
</p>

<h3 align="center">
无需图形渲染管线、单卡百万帧级的逼真具身智能交互引擎
</h3>

<p align="center">
| <a href="docs/installation.md"><b>安装指南</b></a> | <a href="docs/adapters.md"><b>仿真器两行适配</b></a> | <a href="docs/scene_capsules.md"><b>场景胶囊规范</b></a> | <a href="docs/spatialworld_bench.md"><b>SpatialWorld-Bench</b></a> | <a href="README.md"><b>English</b></a> |
</p>

<p align="center">
  <img alt="License" src="https://img.shields.io/badge/License-Apache_2.0-blue.svg">
  <img alt="CUDA" src="https://img.shields.io/badge/CUDA-11.8_%7C_12.x-76B900.svg?logo=nvidia">
  <img alt="Datacenter GPUs" src="https://img.shields.io/badge/非RTX算力卡原生支持-A100_%7C_A800_%7C_H100_%7C_H800-0EA5E9.svg">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white">
  <img alt="Simulators" src="https://img.shields.io/badge/生态适配-Isaac_Lab_%7C_MuJoCo_%7C_UE_5.8.2_%7C_AirSim_%7C_OpenFlyV2-7C3AED.svg">
</p>

---

## 🔥 最新动态
- **[2026/12]** 发布 **SpatialRT v0.1.0**：开源 4-Kernel 纯 CUDA `SplitSpace` 空间解耦合算子（`csrc/splitspace_kernels.cu`）、非 RTX 算力卡场景胶囊烘焙器、Exact-EDT `3D-ESDF` 连续扫掠射线碰撞模块、`WorldMutator` 反事实空间干预接口，以及面向 **NVIDIA Isaac Lab (`2.2/2.3` PhysX 与 `3.0` Newton/Warp) / NVlabs RoboLab**、**MuJoCo / MJX**、**Unreal Engine 5.8.2**、**AirSim** 和 **OpenFlyV2 (`AeroBrain-1B`)** 的**两行代码零侵入适配器**。

---

## 什么是 SpatialRT？

**SpatialRT** 是一个面向具身强化学习（Embodied RL）与视觉-语言-动作大模型（VLA）在线后训练的高吞吐纯 CUDA 视觉与物理交互合成引擎。

当前主流 GPU 物理求解器（如 `GPU-PhysX 5`、`Newton / Warp`、`MuJoCo / MJX`）已能在 GPU 上高并发推进接触动力学，但**具身视觉训练始终受困于“图形管线税（Graphics Tax）”**：传统仿真器依赖 Vulkan / OpenGL / Omniverse RTX 图形渲染栈，不仅在多环境并发时重复拷贝场景图，更在缺乏硬件光追核（RT Cores）的数据中心主力训练卡（**`A100 / A800 / H100 / H800`**）上直接报错崩溃或退化，占用了超过 85% 的训练总耗时。

SpatialRT 通过 **动静解耦空间合成（`SplitSpace`）** 彻底绕过了传统图形渲染管线：
1. **静态逼真世界（$O(1)$ 显存共享场景胶囊）**：将 `Unreal Engine 5.8.2 (Nanite + Lumen)` 或 OpenUSD / CAD 静态场景压缩为只读的 360° 球面 RGB-D 光场探针与精确欧氏距离场（`3D-ESDF`），在单卡 $N = 1 \dots 65,536$ 个并发环境间零拷贝共享；
2. **动态关节本体与 $N \times K$ 多智能体三维互遮挡**：通过批量 CUDA 正向运动学变换机械臂连杆、抓取物体与多智能体网格，并在片上共享内存（Shared Memory）中将 5 步不动点球面深度求交与透视精确 $1/z$ 动态 Z-Buffer 深度融合。

<p align="center">
  <img alt="SpatialRT Overview" src="assets/teaser.png" width="96%">
</p>

### 核心特性

- **零图形 API 依赖、非 RTX 算力集群原生运行**：纯 CUDA C++ 实现（仅依赖 `<cuda_runtime.h>` 与 `<cuda_fp16.h>`），**无需 Vulkan、无需 OpenGL/EGL/X11、无需硬件 RT Cores**，在 `A100 / A800 (sm_80)`、`H100 / H800 / H20 (sm_90)`、`L40S / RTX 4090 (sm_89)` 及 `RTX 3090 (sm_86)` 上开箱即用。
- **单卡 120 万 FPS、64 卡集群 4,320 万 FPS 线性扩展**：单张非 RTX **A800-80GB** 即可达到 **1,203,142 FPS**（`80x80`）、**508,826 FPS**（`128x128`）与 **161,132 FPS**（`256x256`）；4,096 并发环境仅占 **2.02 GiB** 显存，扩展至 64 张 A800 可达 **43.2M FPS**（`89.7%` 并行效率）。
- **五大主流仿真器 2 行代码即插即用**：无缝接入 **Isaac Lab `2.2/2.3` (PhysX)**、**Isaac Lab `3.0` (Newton/Warp)**、**NVlabs RoboLab**、**MuJoCo / MJX**、**Unreal Engine 5.8.2**、**AirSim** 与 **OpenFlyV2**，无需修改策略网络与奖励函数。
- **10 分钟完成 1.1B 参数 VLA 在线强化学习后训练**：在 `8x A800` 上将 `OpenFlyV2 (AeroBrain-1B)` 环境交互采样加速 **`259.9x`**（总仿真耗时从原生 UE5 的 `769.16 s` 降至 `3.54 s`），仅用 `10.15 min` 在线 `EG-FPO` 后训练即可在**原生实时 `UE 5.8.2`** 未见城区（Unseen-East）上将零样本成功率从 **`32.0%` 提升至 `44.0%`（`+12.0 pp`，未见区零碰撞 `0.00%`）**。

<p align="center">
  <img alt="SpatialRT Architecture" src="assets/architecture.png" width="96%">
</p>

---

## 快速上手

### 1. 安装（自动匹配 GPU 架构编译 CUDA 算子）

```bash
git clone https://github.com/xkqin/SpatialRT-Engine.git
cd SpatialRT-Engine

# 默认极速安装（首次调用 GPU 时自动调用 nvcc 编译当前卡 sm_80/86/89/90 专属算子并缓存）
pip install -e .

# 可选依赖：MuJoCo 适配器、图像保存工具与单元测试套件
pip install -e ".[mujoco,media,dev]"
```

若集群计算节点运行时未挂载 `nvcc`，可通过 CMake 或 `SPATIALRT_BUILD_CUDA_EXT=1` 在登录节点/Docker 镜像内预编译多架构二进制（`sm_80;sm_86;sm_89;90`），详见 [**`docs/installation.md`**](docs/installation.md)。

执行 30 秒自检与单卡千环境吞吐测试：

```bash
spatialrt info
spatialrt smoke-test --num-envs 1024
```

---

### 2. 主流仿真器两行适配速览

完整适配说明与参数列表详见 [**`docs/adapters.md`**](docs/adapters.md)。

#### A. NVIDIA Isaac Lab (`2.2/2.3` PhysX & `3.0` Newton/Warp) / NVlabs RoboLab
> **A100 / A800 / H800 启动铁律**：启动训练脚本时仅传 `--headless`，**切勿添加 `--enable_cameras`**！适配器会自动卸载 Omniverse RTX 相机开销、从 OpenUSD 提取多材质机械臂/YCB 物体网格，并自动兼容 `PhysX (wxyz)` 与 `Newton/Warp (xyzw)` 四元数及质心坐标系差异：

```python
import gymnasium as gym
from spatialrt import strip_rtx_cameras_from_env_cfg, attach_spatialrt_to_robolab_env

cams = strip_rtx_cameras_from_env_cfg(env_cfg)                          # 第 1 行：剥离 RTX 渲染开销 (0 MB RTX 显存)
env = gym.make(task_name, cfg=env_cfg)
attach_spatialrt_to_robolab_env(env.unwrapped, cams, width=128, height=128)  # 第 2 行：挂载纯 CUDA SplitSpace RGB-D
```

#### B. MuJoCo (`mujoco >= 3.1`) & MJX（彻底告别单线程 EGL / OpenGL 上下文瓶颈）
```python
import mujoco
from spatialrt import attach_spatialrt_to_mujoco

mj_model = mujoco.MjModel.from_xml_path("robot.xml")
mj_datas = [mujoco.MjData(mj_model) for _ in range(256)]
bridge = attach_spatialrt_to_mujoco(mj_model, capsule_path="/tmp/demo_arena.npz", num_envs=256, mount_body_name="hand")
rgbd_f16 = bridge.render_mjdata_batch(mj_datas)  # [256, 128, 128, 4] FP16 CUDA 张量
```

#### C. AirSim 6-DoF 无人机动力学与 $N \times K$ 多机三维互遮挡
```python
from spatialrt import AirSimBatchedQuadrotorEnv

# 512 个并行世界 x 每世界 4 架互可见无人机 = 单次 CUDA Kernel 并发合成 2,048 路 RGB-D 视角
env = AirSimBatchedQuadrotorEnv(capsule_path="/tmp/demo_arena.npz", num_envs=512, num_agents_per_world=4)
rgbd = env.reset()
```

#### D. 官方 OpenFlyV2 (`AeroBrain-1B` 流匹配在线强化学习 `Flow-GRPO` / `EG-FPO`)
```python
from spatialrt import OpenFlyV2SplitSpaceAdapter

adapter = OpenFlyV2SplitSpaceAdapter(capsule_path="/tmp/demo_arena.npz", num_envs=512)  # 官方 25.0m 评测协议
```

---

## 原生 CUDA 算子架构 (`csrc/splitspace_kernels.cu`)

SpatialRT 每步环境视觉合成仅由 **4 个紧凑融合的 CUDA Kernel** 完成，全程零动态显存分配、零 CPU-GPU 同步阻塞：

1. **`k_build_cameras`**：构建针孔相机正交基矩阵，并通过 `world_idx = cam_idx / K` 原生映射 $N \times K$ 多智能体共享世界状态；
2. **`k_project_and_shade_verts`**：基于批量连杆位姿 `[N_worlds, L, 7]` 执行 $SE(3)$ 顶点变换、Lumen 标定半球/主辅光 PBR 着色与 ACES 电影级色调映射；
3. **`k_bin_triangles`**：执行视锥/背面剔除与无锁原子计数（`atomicAdd`）的 $16 \times 16$ 屏幕瓦片分桶；
4. **`k_raster_lightfield_tiles` / `k_raster_tiles`**：每瓦片选取 Top-3 视线可见球面光场探针，执行带遮挡跳变门控的 5 步不动点球面深度求交，并在片上 `SharedTri[32]` 共享内存中完成透视精确 $1/z$ 动态三角形 Z-Buffer 融合。

---

## 开源许可与引用

本项目采用 [Apache License 2.0](LICENSE) 开源许可证。
