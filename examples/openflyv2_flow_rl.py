#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Official OpenFlyV2 (25.0m Protocol) Batched Group Rollout Example for Flow-GRPO / EG-FPO."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import torch

from spatialrt import OpenFlyV2SplitSpaceAdapter, build_demo_arena_capsule


def main() -> None:
    cap_path = Path(tempfile.gettempdir()) / "spatialrt_openflyv2_demo.npz"
    build_demo_arena_capsule(cap_path, device="cuda:0", face_res=160)

    num_prompts = 64
    group_size = 8  # G=8 parallel candidate trajectories per prompt for Flow-GRPO / EG-FPO
    num_envs = num_prompts * group_size

    adapter = OpenFlyV2SplitSpaceAdapter(capsule_path=cap_path, num_envs=num_envs, device="cuda:0")

    starts = torch.tensor([[-2.5, 0.0, 1.2]], device="cuda:0").expand(num_envs, 3).clone()
    yaws = torch.zeros((num_envs,), device="cuda:0")
    goals = torch.tensor([[3.5, 0.5, 1.2]], device="cuda:0").expand(num_envs, 3).clone()

    obs = adapter.reset(starts, yaws, goals)
    total_rewards = torch.zeros((num_envs,), device="cuda:0")

    t0 = time.perf_counter()
    horizon = 16
    for _ in range(horizon):
        # Simulated exploratory flow-matching waypoint proposals [N, 4]: (dx, dy, dz, dyaw)
        noisy_action = torch.randn((num_envs, 4), device="cuda:0") * torch.tensor([0.08, 0.08, 0.03, 0.05], device="cuda:0")
        noisy_action[:, 0] += 0.35
        obs, rew, done, metrics = adapter.step(noisy_action)
        total_rewards += rew
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    # Group-relative advantage normalization across G=8 rollouts per prompt
    grouped_R = total_rewards.view(num_prompts, group_size)
    advantages = (grouped_R - grouped_R.mean(dim=1, keepdim=True)) / grouped_R.std(dim=1, keepdim=True).clamp_min(1e-5)

    print(
        f"[SpatialRT x OpenFlyV2] Collected {num_envs * horizon:,} 224x224 RGB-D steps in {dt * 1000:.1f} ms "
        f"({(num_envs * horizon) / dt:,.1f} FPS) | Mean Group Advantage Std={float(advantages.std()):.3f} "
        f"| OSR={float(metrics['osr'].float().mean()) * 100:.1f}%"
    )


if __name__ == "__main__":
    main()
