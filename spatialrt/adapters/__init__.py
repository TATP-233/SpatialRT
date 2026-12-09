# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""2-Line Drop-In Adapters for Isaac Lab / RoboLab, MuJoCo / MJX, Unreal Engine 5.8.2, AirSim, and OpenFlyV2."""

from .airsim import AirSimBatchedQuadrotorEnv, AirSimQuadrotorCfg
from .mujoco import MuJoCoSplitSpaceBridge, attach_spatialrt_to_mujoco, extract_mujoco_dynamic_meshes
from .openflyv2 import OpenFlyV2ProtocolCfg, OpenFlyV2SplitSpaceAdapter
from .robolab import (
    SpatialRTRoboLabRig,
    attach_spatialrt_to_robolab_env,
    strip_hydra_cameras_from_env_cfg,
    strip_rtx_cameras_from_env_cfg,
)
from .ue5_daemon import RLBatchShmClient, SpatialRTUEDaemon

__all__ = [
    "strip_rtx_cameras_from_env_cfg",
    "strip_hydra_cameras_from_env_cfg",
    "attach_spatialrt_to_robolab_env",
    "SpatialRTRoboLabRig",
    "extract_mujoco_dynamic_meshes",
    "attach_spatialrt_to_mujoco",
    "MuJoCoSplitSpaceBridge",
    "SpatialRTUEDaemon",
    "RLBatchShmClient",
    "AirSimQuadrotorCfg",
    "AirSimBatchedQuadrotorEnv",
    "OpenFlyV2ProtocolCfg",
    "OpenFlyV2SplitSpaceAdapter",
]
