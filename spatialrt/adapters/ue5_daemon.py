# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Headless Vulkan Unreal Engine 5.8.2 Daemon Manager & Zero-Copy POSIX `/dev/shm` Batch Client."""

from __future__ import annotations

import ctypes
import json
import mmap
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    tmp.replace(path)


class SpatialRTUEDaemon:
    """Manages a headless Vulkan UE 5.8.2 instance with zero-copy `/dev/shm` IPC for baking & Sim-to-Engine eval.

    Paths can be passed explicitly or configured via environment variables:
      - `SPATIALRT_UE5_BINARY` : Path to packaged Linux UE 5.8.2 executable
      - `SPATIALRT_UE5_PROJECT`: Project short name (e.g. `SpatialWorld`)
      - `SPATIALRT_UE5_MAP`    : UE map asset path (e.g. `/Game/Maps/MainWorld`)
      - `SPATIALRT_SHM_ROOT`   : Shared-memory working directory (default `/dev/shm/spatialrt_ue5`)
    """

    def __init__(
        self,
        worker_id: int = 0,
        gpu_slot: int = 0,
        ue_binary: str | Path | None = None,
        project_name: str | None = None,
        map_asset: str | None = None,
        shm_root: str | Path | None = None,
        res_x: int = 768,
        res_y: int = 512,
        max_fps: int = 120,
        pool_mb: int = 2200,
        core_limit: int = 6,
        disable_vsm: bool = False,
        extra_exec_cmds: str = "",
        extra_cli_args: list[str] | None = None,
    ) -> None:
        self.worker_id = int(worker_id)
        self.gpu_slot = int(gpu_slot)
        self.ue_binary = Path(ue_binary or os.environ.get("SPATIALRT_UE5_BINARY", "UnrealServer"))
        self.project_name = project_name or os.environ.get("SPATIALRT_UE5_PROJECT", "SpatialWorld")
        self.map_asset = map_asset or os.environ.get(
            "SPATIALRT_UE5_MAP", "/Game/Maps/MainWorld?game=/Script/Engine.GameModeBase"
        )
        self.shm_root = Path(shm_root or os.environ.get("SPATIALRT_SHM_ROOT", "/dev/shm/spatialrt_ue5"))
        self.res_x = int(res_x)
        self.res_y = int(res_y)
        self.max_fps = int(max_fps)
        self.pool_mb = int(pool_mb)
        self.core_limit = int(core_limit)
        self.disable_vsm = bool(disable_vsm)
        self.extra_exec_cmds = str(extra_exec_cmds)
        self.extra_cli_args = list(extra_cli_args or [])

        self.root = self.shm_root / f"worker_{self.worker_id:02d}"
        self.ipc = self.root / "ipc"
        self.user_dir = self.root / "user"
        self.temp_dir = self.root / "temp"

        self.proc: subprocess.Popen[bytes] | None = None
        self.pid: int | None = None
        self.seq: int = 1
        self.cold_start_s: float | None = None
        self.map_name: str | None = None
        self.t_launch: float = 0.0

    def launch_process(self) -> None:
        if not self.ue_binary.exists():
            raise FileNotFoundError(
                f"UE 5.8.2 binary not found at {self.ue_binary}. "
                "Set `SPATIALRT_UE5_BINARY` or pass `ue_binary=...`."
            )
        if self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)
        for d in (self.ipc, self.user_dir, self.temp_dir):
            d.mkdir(parents=True, exist_ok=True)

        atomic_json(self.ipc / "request.json", {"op": "ping", "seq": 1})
        icd = self.root / "headless_icd.json"
        icd.write_text(
            json.dumps({
                "file_format_version": "1.0.0",
                "ICD": {"library_path": "libEGL_nvidia.so.0", "api_version": "1.3.0"},
            }),
            encoding="utf-8",
        )

        env = dict(
            os.environ,
            HOME=str(self.user_dir),
            XDG_RUNTIME_DIR=str(self.user_dir),
            TMPDIR=str(self.temp_dir),
            VK_ICD_FILENAMES=str(icd),
            SDL_VIDEO_DRIVER="offscreen",
            SDL_VIDEO_OFFSCREEN_SAVE_FRAMES="0",
        )
        env.pop("DISPLAY", None)

        vsm_cmd = "r.Shadow.Virtual.Enable 0,r.VolumetricCloud 0," if self.disable_vsm else ""
        extra_c = (self.extra_exec_cmds.strip(",") + ",") if self.extra_exec_cmds.strip(",") else ""
        exec_cmds = (
            f"g.TimeoutForBlockOnRenderFence 360000,"
            f"r.ScreenPercentage 100,"
            f"r.DynamicRes.OperationMode 0,"
            f"t.MaxFPS {self.max_fps},"
            f"r.RayTracing.ForceAllRayTracingEffects 0,"
            f"r.Lumen.HardwareRayTracing 0,"
            f"{vsm_cmd}{extra_c}"
            f"r.Streaming.PoolSize {self.pool_mb},"
            f"r.MotionBlurQuality 0,r.DepthOfFieldQuality 0,r.FilmGrain 0,"
            f"DisableAllScreenMessages"
        )

        args = [
            str(self.ue_binary),
            self.project_name,
            self.map_asset,
            "-vulkan",
            "-noraytracing",
            "-RenderOffscreen",
            "-windowed",
            "-ForceRes",
            f"-ResX={self.res_x}",
            f"-ResY={self.res_y}",
            "-nosound",
            "-unattended",
            "-NoVSync",
            "-nop4",
            "-NoAutoSave",
            f"-graphicsadapter={self.gpu_slot}",
            f"-corelimit={self.core_limit}",
            *self.extra_cli_args,
            "-SaveToUserDir",
            f"-UserDir={self.user_dir}",
            f"-SpatialRTIPC={self.ipc}",
            f"-ExecCmds={exec_cmds}",
            f"-abslog={self.user_dir / 'engine.log'}",
        ]

        self.t_launch = time.monotonic()
        with (self.root / "stdout.log").open("wb") as out:
            self.proc = subprocess.Popen(
                args,
                cwd=str(self.ue_binary.parent),
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self.pid = self.proc.pid

    def wait_ready(self, timeout_s: float = 360.0) -> dict[str, Any]:
        assert self.proc is not None
        reply_path = self.ipc / "reply.json"
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            rc = self.proc.poll()
            if rc is not None:
                raise RuntimeError(f"UE worker {self.worker_id} exited with rc={rc}")
            if reply_path.exists():
                try:
                    obj = json.loads(reply_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    time.sleep(0.05)
                    continue
                if obj.get("seq") == 1:
                    if obj.get("error"):
                        raise RuntimeError(f"UE initial ping error: {obj}")
                    self.cold_start_s = time.monotonic() - self.t_launch
                    self.map_name = obj.get("map", "")
                    return obj
            time.sleep(0.15)
        raise TimeoutError(f"UE worker {self.worker_id} timed out waiting for ready handshake")

    def call(self, op: str, timeout_s: float = 180.0, **fields: Any) -> dict[str, Any]:
        assert self.proc is not None
        self.seq += 1
        seq = self.seq
        req_path = self.ipc / "request.json"
        reply_path = self.ipc / "reply.json"
        atomic_json(req_path, {"seq": seq, "op": op, **fields})
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout_s:
            rc = self.proc.poll()
            if rc is not None:
                raise RuntimeError(f"UE worker {self.worker_id} died during {op}: rc={rc}")
            if reply_path.exists():
                try:
                    obj = json.loads(reply_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    time.sleep(0.002)
                    continue
                if obj.get("seq") == seq:
                    if obj.get("error"):
                        raise RuntimeError(f"UE {op} error on worker {self.worker_id}: {obj}")
                    obj["wall_seconds"] = time.perf_counter() - t0
                    return obj
            time.sleep(0.002)
        raise TimeoutError(f"UE worker {self.worker_id} timed out on {op} seq={seq}")

    def close(self, cleanup_shm: bool = True) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                self.call("quit", timeout_s=5.0)
            except Exception:
                pass
            try:
                self.proc.wait(timeout=6.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if cleanup_shm and self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)


class RLBatchShmClient:
    """Zero-copy `/dev/shm` POSIX `mmap` client for `csrc/ue5_plugin/SpatialRTRLBatch.inl`."""

    def __init__(self, daemon: SpatialRTUEDaemon, init_reply: dict[str, Any]) -> None:
        self.daemon = daemon
        self.shm_path = Path(init_reply["shm_path"])
        self.shm_bytes = int(init_reply["shm_bytes"])
        self.poses_offset = int(init_reply["poses_offset"])
        self.cams_offset = int(init_reply["cams_offset"])
        self.frames_offset = int(init_reply["frames_offset"])
        self.num_envs = int(init_reply["num_envs"])
        self.num_links = int(init_reply["num_links"])
        self.bpp = int(init_reply["bytes_per_pixel"])

        self._fd = os.open(str(self.shm_path), os.O_RDWR)
        self._mm = mmap.mmap(self._fd, self.shm_bytes)

        self.req_seq = ctypes.c_uint32.from_buffer(self._mm, 0)
        self.ack_seq = ctypes.c_uint32.from_buffer(self._mm, 4)
        self.cmd = ctypes.c_uint32.from_buffer(self._mm, 8)
        self.width = int(ctypes.c_uint32.from_buffer(self._mm, 20).value)
        self.height = int(ctypes.c_uint32.from_buffer(self._mm, 24).value)
        self.timing_ms = np.ndarray((4,), dtype=np.float64, buffer=self._mm, offset=32)

        if self.num_links > 0:
            self.poses = np.ndarray(
                (self.num_envs, self.num_links, 7),
                dtype=np.float32,
                buffer=self._mm,
                offset=self.poses_offset,
            )
        else:
            self.poses = np.zeros((self.num_envs, 0, 7), dtype=np.float32)

        self.cams = np.ndarray(
            (self.num_envs, 6),
            dtype=np.float32,
            buffer=self._mm,
            offset=self.cams_offset,
        )

        frame_dtype = np.uint8 if self.bpp == 4 else np.float16
        self.frames = np.ndarray(
            (self.num_envs, self.height, self.width, 4),
            dtype=frame_dtype,
            buffer=self._mm,
            offset=self.frames_offset,
        )
        self._seq = int(self.ack_seq.value)
        self._loop_active = False

    def start_loop(self) -> None:
        if self._loop_active:
            return
        self.daemon.seq += 1
        atomic_json(self.daemon.ipc / "request.json", {"seq": self.daemon.seq, "op": "rl_batch_loop"})
        self._loop_active = True

    def step_capture(self, tick_world: bool = False, timeout_s: float = 30.0) -> np.ndarray:
        if not self._loop_active:
            self.start_loop()
        self.cmd.value = 2 if tick_world else 1
        self._seq += 1
        target = self._seq
        self.req_seq.value = target
        t0 = time.perf_counter()
        while int(self.ack_seq.value) != target:
            if time.perf_counter() - t0 > timeout_s:
                raise TimeoutError(f"RLBatchShmClient step_capture timed out waiting for ack={target}")
            time.sleep(0.0001)
        if tick_world:
            self._loop_active = False
        return self.frames

    def close(self) -> None:
        if self._loop_active:
            try:
                self.cmd.value = 3
                self._seq += 1
                self.req_seq.value = self._seq
                t0 = time.perf_counter()
                while int(self.ack_seq.value) != self._seq and time.perf_counter() - t0 < 3.0:
                    time.sleep(0.001)
            except Exception:
                pass
            self._loop_active = False
        try:
            del self.poses, self.cams, self.frames, self.timing_ms, self.req_seq, self.ack_seq, self.cmd
        except Exception:
            pass
        if hasattr(self, "_mm") and self._mm is not None:
            self._mm.close()
            self._mm = None  # type: ignore[assignment]
        if hasattr(self, "_fd") and self._fd >= 0:
            os.close(self._fd)
            self._fd = -1
