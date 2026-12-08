# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Live Unreal Engine 5.8.2 Nanite + Lumen 360-Degree Cubemap Probe & Metric Radial Depth Baker."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..adapters.ue5_daemon import RLBatchShmClient

# Canonical 6-face 90-deg FOV cubemap rotations (Pitch, Yaw, Roll) matching dir_to_cubemap_uv in splitspace_kernels.cu:
# 0:+X (0,0,0), 1:-X (0,180,0), 2:+Y (0,90,0), 3:-Y (0,-90,0), 4:+Z (+90,0,0), 5:-Z (-90,0,0)
CUBEMAP_FACE_ROTS_DEG = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, 180.0, 0.0],
        [0.0, 90.0, 0.0],
        [0.0, -90.0, 0.0],
        [90.0, 0.0, 0.0],
        [-90.0, 0.0, 0.0],
    ],
    dtype=np.float32,
)


def planar_to_radial_cubemap_cm(planar_depth_cm: np.ndarray, sky_dist_cm: float = 45000.0) -> np.ndarray:
    """Converts `[P, 6, S, S]` planar Z-depth (cm) into Euclidean radial distance from probe center (cm)."""
    _, n_f, s_h, s_w = planar_depth_cm.shape
    assert n_f == 6 and s_h == s_w
    hs = 0.5 * float(s_w)
    xs = (np.arange(s_w, dtype=np.float32) + 0.5) / hs - 1.0
    ys = 1.0 - (np.arange(s_h, dtype=np.float32) + 0.5) / hs
    gx, gy = np.meshgrid(xs, ys)
    norm_fac = np.sqrt(1.0 + gx * gx + gy * gy).astype(np.float32)[None, None, :, :]

    d = planar_depth_cm.astype(np.float32)
    valid = np.isfinite(d) & (d > 8.0) & (d < 58000.0)
    d_clean = np.where(valid, d, float(sky_dist_cm))
    return (d_clean * norm_fac).astype(np.float32)


def capture_ue5_cubemap_probes(
    ue_daemon: Any,
    probe_positions_cm: np.ndarray,
    exposure_biases: float | list[float] | np.ndarray = -2.25,
    face_res: int = 256,
    max_view_dist_cm: float = 35000.0,
    batch_views: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Captures watertight 6-face 90-deg Full-Lumen RGB + Euclidean radial depth probes from live UE 5.8.2."""
    pts = np.asarray(probe_positions_cm, dtype=np.float32).reshape(-1, 3)
    p_cnt = len(pts)
    if np.ndim(exposure_biases) == 0:
        exp_arr = np.full((p_cnt,), float(exposure_biases), dtype=np.float32)
    else:
        exp_arr = np.asarray(exposure_biases, dtype=np.float32).reshape(p_cnt)

    probes_rgb = np.zeros((p_cnt, 6, face_res, face_res, 3), dtype=np.uint8)
    probes_planar = np.zeros((p_cnt, 6, face_res, face_res), dtype=np.float32)

    uniq_exps = sorted(set(round(float(x), 3) for x in exp_arr))
    for ev in uniq_exps:
        p_indices = [i for i in range(p_cnt) if abs(float(exp_arr[i]) - ev) < 1e-2]
        cams_list = []
        map_pf = []
        for pi in p_indices:
            px, py, pz = float(pts[pi, 0]), float(pts[pi, 1]), float(pts[pi, 2])
            for fi in range(6):
                pt_d, yw_d, rl_d = CUBEMAP_FACE_ROTS_DEG[fi]
                cams_list.append([px, py, pz, float(pt_d), float(yw_d), float(rl_d)])
                map_pf.append((pi, fi))

        total_v = len(cams_list)
        for s0 in range(0, total_v, batch_views):
            s1 = min(total_v, s0 + batch_views)
            m_cur = s1 - s0
            sub_cams = np.asarray(cams_list[s0:s1], dtype=np.float32)

            rep_r = ue_daemon.call(
                "rl_batch_init",
                num_envs=m_cur,
                width=face_res,
                height=face_res,
                fov=90.0,
                rgbd=False,
                use_lumen=True,
                shadows=True,
                lod_factor=1.0,
                max_view_dist_cm=float(max_view_dist_cm),
                has_robot=False,
                exposure_bias=float(ev),
                bubble_show_only=False,
            )
            cli_r = RLBatchShmClient(ue_daemon, rep_r)
            cli_r.cams[:] = sub_cams
            cli_r.start_loop()
            # Warm Lumen surface cache & temporal history across 4 steps
            for _ in range(4):
                cli_r.step_capture(tick_world=False, timeout_s=60.0)
            rgb_batch = cli_r.frames[:, :, :, [2, 1, 0]].copy()
            cli_r.close()
            ue_daemon.call("rl_batch_cleanup")

            for k_local in range(m_cur):
                pi, fi = map_pf[s0 + k_local]
                probes_rgb[pi, fi] = rgb_batch[k_local]

    all_cams = []
    all_pf = []
    for pi in range(p_cnt):
        px, py, pz = float(pts[pi, 0]), float(pts[pi, 1]), float(pts[pi, 2])
        for fi in range(6):
            pt_d, yw_d, rl_d = CUBEMAP_FACE_ROTS_DEG[fi]
            all_cams.append([px, py, pz, float(pt_d), float(yw_d), float(rl_d)])
            all_pf.append((pi, fi))

    for s0 in range(0, len(all_cams), batch_views):
        s1 = min(len(all_cams), s0 + batch_views)
        m_cur = s1 - s0
        sub_cams = np.asarray(all_cams[s0:s1], dtype=np.float32)
        rep_d = ue_daemon.call(
            "rl_batch_init",
            num_envs=m_cur,
            width=face_res,
            height=face_res,
            fov=90.0,
            rgbd=True,
            use_lumen=False,
            shadows=False,
            lod_factor=1.0,
            max_view_dist_cm=float(max_view_dist_cm),
            has_robot=False,
            bubble_show_only=False,
        )
        cli_d = RLBatchShmClient(ue_daemon, rep_d)
        cli_d.cams[:] = sub_cams
        cli_d.start_loop()
        cli_d.step_capture(tick_world=False, timeout_s=60.0)
        cli_d.step_capture(tick_world=False, timeout_s=60.0)
        dep_batch = cli_d.frames[:, :, :, 3].astype(np.float32).copy()
        cli_d.close()
        ue_daemon.call("rl_batch_cleanup")

        for k_local in range(m_cur):
            pi, fi = all_pf[s0 + k_local]
            probes_planar[pi, fi] = dep_batch[k_local]

    probes_rad_cm = planar_to_radial_cubemap_cm(probes_planar)
    return probes_rgb, probes_rad_cm


def bake_capsule_from_ue5(
    ue_daemon: Any,
    probe_positions_m: np.ndarray,
    out_capsule_path: str | Path,
    face_res: int = 256,
    exposure_bias: float = -2.25,
    esdf_m: np.ndarray | None = None,
    esdf_bounds_m: np.ndarray | None = None,
) -> Path:
    """High-level wrapper that bakes a `.npz` Scene Capsule directly from a live UE 5.8.2 daemon."""
    pm = np.asarray(probe_positions_m, dtype=np.float32).reshape(-1, 3)
    p_cm = np.stack([pm[:, 0] * 100.0, -pm[:, 1] * 100.0, pm[:, 2] * 100.0], axis=-1)
    rgb_u8, rad_cm = capture_ue5_cubemap_probes(
        ue_daemon,
        p_cm,
        exposure_biases=exposure_bias,
        face_res=face_res,
    )
    out_p = Path(out_capsule_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "probes_pos_m": pm,
        "probes_pos_cm": p_cm,
        "probes_rgb_u8": rgb_u8,
        "probes_rad_cm": rad_cm,
    }
    if esdf_m is not None and esdf_bounds_m is not None:
        payload["esdf_m"] = np.asarray(esdf_m, dtype=np.float32)
        payload["esdf_bounds_m"] = np.asarray(esdf_bounds_m, dtype=np.float32)
    np.savez_compressed(out_p, **payload)
    return out_p
