#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Zero-Shot Closed-Loop Sim-to-Engine Evaluation Against Live Headless Unreal Engine 5.8.2.

Requires a packaged Linux UE 5.8.2 project built with `csrc/ue5_plugin/SpatialRTRLBatch.inl`.
Set `SPATIALRT_UE5_BINARY`, `SPATIALRT_UE5_PROJECT`, and `SPATIALRT_UE5_MAP` before launching.
"""

from __future__ import annotations

import os
import numpy as np

from spatialrt import RLBatchShmClient, SpatialRTUEDaemon


def main() -> None:
    if "SPATIALRT_UE5_BINARY" not in os.environ:
        print(
            "Set SPATIALRT_UE5_BINARY=/path/to/PackagedUE5Binary to run live UE 5.8.2 closed-loop verification.\n"
            "See csrc/ue5_plugin/README.md and docs/adapters.md for setup instructions."
        )
        return

    daemon = SpatialRTUEDaemon(worker_id=0, gpu_slot=0)
    try:
        daemon.launch_process()
        ready = daemon.wait_ready()
        print(f"[SpatialRT -> Live UE 5.8.2] Connected to map={ready.get('map')} in {daemon.cold_start_s:.2f}s")

        init_rep = daemon.call(
            "rl_batch_init",
            num_envs=8,
            width=224,
            height=224,
            fov=90.0,
            rgbd=False,
            use_lumen=True,
            shadows=True,
            has_robot=False,
            bubble_show_only=False,
        )
        shm = RLBatchShmClient(daemon, init_rep)
        shm.cams[:] = np.array([[0.0, 0.0, 180.0, 0.0, i * 45.0, 0.0] for i in range(8)], dtype=np.float32)
        shm.start_loop()
        frames_bgra = shm.step_capture(tick_world=False)
        rgb = frames_bgra[:, :, :, [2, 1, 0]].copy()
        print(f"[SpatialRT -> Live UE 5.8.2] Captured zero-copy /dev/shm batch: shape={rgb.shape}, step_ms={shm.timing_ms[3]:.2f}")
        shm.close()
    finally:
        daemon.close()


if __name__ == "__main__":
    main()
