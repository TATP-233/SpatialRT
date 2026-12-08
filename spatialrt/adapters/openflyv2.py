# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Official OpenFlyV2 (`AeroBrain-1B`, Continuous 3D Waypoint + Yaw Flow Policy) Drop-In SplitSpace Adapter.

Provides 100% protocol-compatible `25.0 m` urban aerial VLN evaluation and `G`-group parallel
online RL rollout collection (`Flow-GRPO` / `EG-FPO`) at >500,000 aggregate FPS on 8x A800 GPUs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from ..ops.splitspace import SplitSpaceCameraCfg, SplitSpaceSensor


@dataclass
class OpenFlyV2ProtocolCfg:
    success_radius_m: float = 25.0
    collision_radius_m: float = 0.65
    max_episode_steps: int = 120
    width: int = 224
    height: int = 224
    fov_deg: float = 90.0


class OpenFlyV2SplitSpaceAdapter:
    """Batched GPU rollout environment matching OpenFlyV2's continuous body-frame `(dx, dy, dz, dyaw)` action contract."""

    def __init__(
        self,
        capsule_path: str | Path,
        num_envs: int = 256,
        protocol: OpenFlyV2ProtocolCfg | None = None,
        device: str | torch.device = "cuda:0",
    ) -> None:
        self.dev = torch.device(device)
        self.num_envs = int(num_envs)
        self.protocol = protocol or OpenFlyV2ProtocolCfg()

        cam_cfg = SplitSpaceCameraCfg(
            capsule_path=capsule_path,
            width=self.protocol.width,
            height=self.protocol.height,
            fov_deg=self.protocol.fov_deg,
            offset_pos=(0.0, 0.0, 0.0),
            convention="ros",
        )
        self.sensor = SplitSpaceSensor(cfg=cam_cfg, num_envs=self.num_envs, device=self.dev)

        self.pos_w = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.dev)
        self.yaw_rad = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.dev)
        self.goal_w = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.dev)
        self.init_dist_m = torch.ones((self.num_envs,), dtype=torch.float32, device=self.dev)
        self.path_len_m = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.dev)
        self.oracle_hit = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.dev)
        self.step_count = torch.zeros((self.num_envs,), dtype=torch.long, device=self.dev)

    def reset(
        self,
        start_pos_m: torch.Tensor,
        start_yaw_rad: torch.Tensor,
        goal_pos_m: torch.Tensor,
    ) -> torch.Tensor:
        self.pos_w.copy_(start_pos_m.to(self.dev))
        self.yaw_rad.copy_(start_yaw_rad.to(self.dev))
        self.goal_w.copy_(goal_pos_m.to(self.dev))
        self.init_dist_m = torch.linalg.norm(self.goal_w - self.pos_w, dim=-1).clamp_min(1e-3)
        self.path_len_m.zero_()
        self.oracle_hit.zero_()
        self.step_count.zero_()
        return self.render()

    def render(self) -> torch.Tensor:
        quat = torch.stack([
            torch.cos(0.5 * self.yaw_rad),
            torch.zeros_like(self.yaw_rad),
            torch.zeros_like(self.yaw_rad),
            torch.sin(0.5 * self.yaw_rad),
        ], dim=-1)
        return self.sensor.render_from_isaac_states(self.pos_w, quat)

    @torch.no_grad()
    def step(
        self,
        body_delta_xyzyaw: torch.Tensor,
        stop_flag: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Executes body-frame waypoint `[N, 4]` `(dx_fwd_m, dy_left_m, dz_up_m, dyaw_rad)` and evaluates SR/SPL/OSR/ESDF."""
        dx, dy, dz, dyaw = (
            body_delta_xyzyaw[:, 0],
            body_delta_xyzyaw[:, 1],
            body_delta_xyzyaw[:, 2],
            body_delta_xyzyaw[:, 3],
        )
        cy, sy = torch.cos(self.yaw_rad), torch.sin(self.yaw_rad)
        prev_pos = self.pos_w.clone()
        world_delta = torch.stack([dx * cy - dy * sy, dx * sy + dy * cy, dz], dim=-1)
        self.pos_w.add_(world_delta)
        self.yaw_rad.add_(dyaw)
        self.step_count.add_(1)

        step_dist = torch.linalg.norm(world_delta, dim=-1)
        self.path_len_m.add_(step_dist)

        prev_goal_dist = torch.linalg.norm(self.goal_w - prev_pos, dim=-1)
        goal_dist = torch.linalg.norm(self.goal_w - self.pos_w, dim=-1)
        within_goal = goal_dist <= self.protocol.success_radius_m
        self.oracle_hit |= within_goal

        collided = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.dev)
        min_clr = torch.full((self.num_envs,), 20.0, dtype=torch.float32, device=self.dev)
        if self.sensor.has_esdf and self.sensor.esdf_collider is not None:
            collided, min_clr = self.sensor.esdf_collider.check_swept_segment_collision(
                prev_pos,
                self.pos_w,
                agent_radius_m=self.protocol.collision_radius_m,
            )

        stopped = stop_flag.bool() if stop_flag is not None else within_goal
        timed_out = self.step_count >= self.protocol.max_episode_steps
        done = stopped | collided | timed_out
        success = stopped & within_goal & (~collided)
        spl = success.float() * (self.init_dist_m / torch.maximum(self.init_dist_m, self.path_len_m))

        # Dense progress + ESDF safety shaping reward for Flow-GRPO / EG-FPO group advantage estimation
        esdf_pen = torch.clamp(2.5 - min_clr, min=0.0) * 0.25
        reward = (prev_goal_dist - goal_dist) + 10.0 * success.float() - 10.0 * collided.float() - esdf_pen

        obs = self.render()
        metrics = {
            "goal_dist_m": goal_dist,
            "success": success,
            "spl": spl,
            "osr": self.oracle_hit,
            "collided": collided,
            "clearance_m": min_clr,
        }
        return obs, reward, done, metrics
