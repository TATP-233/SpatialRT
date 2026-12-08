#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""2-Line Drop-In Adapter Template for NVIDIA Isaac Lab (2.x PhysX & 3.0 Newton/Warp) & NVlabs RoboLab.

IMPORTANT NON-RTX LAUNCH RULE (A100 / A800 / H100 / H800):
  Launch with `--headless` ONLY — DO NOT pass `--enable_cameras`!
  `strip_rtx_cameras_from_env_cfg` removes Omniverse RTX camera spawners before `gym.make()`,
  allowing pure GPU-PhysX 5 / Newton contact dynamics to run at full speed while SpatialRT
  synthesizes photorealistic RGB-D directly in CUDA HBM.
"""

from __future__ import annotations

import torch

from spatialrt import (
    SplitSpaceCameraCfg,
    SplitSpaceSensor,
    attach_spatialrt_to_robolab_env,
    strip_rtx_cameras_from_env_cfg,
)


def attach_to_existing_isaaclab_task(task_name: str, env_cfg, width: int = 128, height: int = 128):
    """Exact 2-line drop-in upgrade for any Isaac Lab / RoboLab visual manipulation or locomotion task."""
    import gymnasium as gym

    # Line 1: Strip Omniverse RTX CameraCfg / TiledCameraCfg BEFORE gym.make()
    extracted_cams = strip_rtx_cameras_from_env_cfg(env_cfg)
    env = gym.make(task_name, cfg=env_cfg)

    # Line 2: Auto-scan OpenUSD robot/object meshes, auto-bake backdrop capsule, and hook env.step()
    attach_spatialrt_to_robolab_env(env.unwrapped, extracted_cams, width=width, height=height)
    return env


def spatialrt_obs_term(
    env,
    capsule_path: str,
    robot_name: str = "robot",
    width: int = 64,
    height: int = 64,
    offset_pos: tuple[float, float, float] = (0.28, 0.0, 0.12),
) -> torch.Tensor:
    """Drop-in `ObservationTermCfg(func=spatialrt_obs_term, ...)` for `ManagerBasedRLEnv`."""
    if not hasattr(env, "_spatialrt_cam"):
        cfg = SplitSpaceCameraCfg(capsule_path=capsule_path, width=width, height=height, offset_pos=offset_pos)
        env._spatialrt_cam = SplitSpaceSensor(cfg=cfg, num_envs=env.num_envs, device=env.device)

    robot = env.scene[robot_name]
    rgbd = env._spatialrt_cam.render_from_isaac_states(
        base_pos_w=robot.data.root_state_w[:, 0:3],
        base_quat_wxyz=robot.data.root_state_w[:, 3:7],
        env_origins=env.scene.env_origins,
    )
    return rgbd.float().permute(0, 3, 1, 2).contiguous()
