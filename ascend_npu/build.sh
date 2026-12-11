#!/usr/bin/env bash
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# One-command clean build for SpatialRT Huawei Ascend 910B / 910C NPU backend (CANN 8.x).
# Usage:
#   bash build.sh                    # defaults to SOC_VERSION=Ascend910B2
#   SOC_VERSION=Ascend910B3 bash build.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

SOC="${SOC_VERSION:-Ascend910B2}"
echo "[SpatialRT-Ascend] Building libspatialrt_ascend910b.so for SOC_VERSION=${SOC} ..."

rm -rf build
cmake -B build -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION="${SOC}"
# Note: Build with -j1 because CANN 8.x ascendc_library invokes in-place ld.lld merges across targets.
cmake --build build -j1

echo "[SpatialRT-Ascend] Build succeeded:"
ls -lh "${SCRIPT_DIR}/build/libspatialrt_ascend910b.so" "${SCRIPT_DIR}/build/lib/"*.so
echo ""
echo "Export before running Python scripts:"
echo "  export LD_LIBRARY_PATH=${SCRIPT_DIR}/build:${SCRIPT_DIR}/build/lib:\${LD_LIBRARY_PATH:-}"
