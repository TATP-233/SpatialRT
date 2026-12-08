#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""N x K Multi-Agent 3D Mutual Occlusion Demo (Air-Ground & Multi-UAV Swarm in One CUDA Launch)."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import torch

from spatialrt import AirSimBatchedQuadrotorEnv, build_demo_arena_capsule


def main() -> None:
    cap_path = Path(tempfile.gettempdir()) / "spatialrt_nxk_canyon.npz"
    build_demo_arena_capsule(cap_path, device="cuda:0", face_res=160)

    num_worlds = 512
    agents_per_world = 4  # 512 worlds x 4 mutually visible UAVs = 2,048 concurrent camera streams!
    env = AirSimBatchedQuadrotorEnv(
        capsule_path=cap_path,
        num_envs=num_worlds,
        num_agents_per_world=agents_per_world,
        width=128,
        height=128,
    )

    init_pos = torch.zeros((num_worlds, agents_per_world, 3), device="cuda:0")
    for k in range(agents_per_world):
        init_pos[:, k, 0] = -1.5 + 0.8 * k
        init_pos[:, k, 1] = (-1.0 if k % 2 == 0 else 1.0) * 0.4
        init_pos[:, k, 2] = 0.8 + 0.15 * k
    rgbd = env.reset(init_pos_m=init_pos)

    cmd = torch.zeros((num_worlds, agents_per_world, 4), device="cuda:0")
    cmd[..., 0] = 1.6  # Forward flight m/s
    cmd[..., 3] = 0.15  # Coordinated turn rad/s

    for _ in range(5):
        rgbd, collided, info = env.step(cmd)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    steps = 40
    for _ in range(steps):
        rgbd, collided, info = env.step(cmd)
    torch.cuda.synchronize()
    cam_fps = (num_worlds * agents_per_world * steps) / (time.perf_counter() - t0)
    print(
        f"[SpatialRT NxK Swarm] {num_worlds} worlds x {agents_per_world} UAVs -> "
        f"obs={tuple(rgbd.shape)} | {cam_fps:,.1f} physics+visual FPS | collisions={int(collided.sum())}"
    )


if __name__ == "__main__":
    main()
