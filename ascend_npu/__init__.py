# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone Huawei Ascend 910B / 910C (DaVinci c220 AIV) SplitSpace Backend."""

from .spatialrt_ascend import (
    AscendRuntime,
    NpuBuffer,
    SplitSpaceAscendCameraCfg,
    SplitSpaceAscendSensor,
)

__all__ = [
    "AscendRuntime",
    "NpuBuffer",
    "SplitSpaceAscendCameraCfg",
    "SplitSpaceAscendSensor",
]
