"""Python interface for the headless KartSim physics engine (scalar & parallel vectorized)."""

from __future__ import annotations

import os
import struct
import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as np

OBS_DIM = 88
INFO_DIM = 16

FLAG_WALL_HIT = 1
FLAG_DRIFTING = 2
FLAG_BOOSTING = 4
FLAG_INSTANT_BOOST_READY = 8
FLAG_RESCUED = 16
FLAG_STUCK = 32
FLAG_FELL = 64
FLAG_FINISHED = 128
FLAG_MINI_BOOST = 256

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKER_SCRIPT = REPO_ROOT / "headless" / "node" / "dist" / "worker.mjs"


def action_mask_from_keys(action: int | Sequence[int | bool] | np.ndarray) -> int:
    """Convert an integer bitmask or binary key vector [Up, Down, Left, Right, Shift, Ctrl(, Space)] to uint8 mask."""
    if isinstance(action, (int, np.integer)):
        return int(action) & 0x7F
    arr = np.asarray(action)
    if arr.ndim == 0:
        return int(arr.item()) & 0x7F
    mask = 0
    for bit_idx, val in enumerate(arr.tolist()):
        if bit_idx >= 7:
            break
        if val:
            mask |= 1 << bit_idx
    return mask


def _read_exact(pipe, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = pipe.read(n - got)
        if not chunk:
            raise EOFError(f"Headless worker pipe closed after {got}/{n} bytes.")
        end = got + len(chunk)
        view[got:end] = chunk
        got = end
    return bytes(buf)


def unpack_info_row(row: np.ndarray) -> dict[str, Any]:
    """Decode one float64[16] telemetry row into a structured Python dictionary."""
    flags = int(row[14])
    return {
        "x": float(row[0]),
        "y": float(row[1]),
        "z": float(row[2]),
        "vx": float(row[3]),
        "vy": float(row[4]),
        "vz": float(row[5]),
        "kmh": float(row[6]),
        "boost_gauge": float(row[7]),
        "nitro": int(round(row[8])),
        "boost_time": float(row[9]),
        "progress_m": float(row[10]),
        "lap": int(round(row[11])),
        "section": int(round(row[12])),
        "race_ms": float(row[13]),
        "lap_length_m": float(row[15]),
        "flags": flags,
        "wall_hit": bool(flags & FLAG_WALL_HIT),
        "drifting": bool(flags & FLAG_DRIFTING),
        "boosting": bool(flags & FLAG_BOOSTING),
        "instant_boost_ready": bool(flags & FLAG_INSTANT_BOOST_READY),
        "rescued": bool(flags & FLAG_RESCUED),
        "stuck": bool(flags & FLAG_STUCK),
        "fell": bool(flags & FLAG_FELL),
        "finished": bool(flags & FLAG_FINISHED),
    }


class _NodeWorker:
    """Single Node.js worker process hosting B headless instances over binary stdin/stdout."""

    def __init__(
        self,
        track_id: str,
        num_envs: int,
        laps: int = 2,
        kart_id: int = 0,
        dual_boost: str = "keys",
    ) -> None:
        if not WORKER_SCRIPT.exists():
            raise FileNotFoundError(
                f"Worker bundle not found at {WORKER_SCRIPT}. Run `node headless/node/build.mjs`."
            )
        self.track_id = track_id
        self.num_envs = num_envs
        self.laps = laps
        self.kart_id = kart_id
        self.dual_boost = dual_boost

        self.proc = subprocess.Popen(
            [
                "node",
                str(WORKER_SCRIPT),
                track_id,
                str(num_envs),
                str(laps),
                str(kart_id),
                dual_boost,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(REPO_ROOT),
            bufsize=0,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self._stdin = self.proc.stdin
        self._stdout = self.proc.stdout

        header = _read_exact(self._stdout, 24)
        magic = header[:4]
        if magic != b"KHS1":
            err = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
            raise RuntimeError(f"Invalid worker header {magic!r}. stderr:\n{err}")
        n_envs, obs_dim, info_dim, lap_len, num_sections = struct.unpack("<iiifi", header[4:])
        if n_envs != num_envs or obs_dim != OBS_DIM or info_dim != INFO_DIM:
            raise RuntimeError(
                f"Worker layout mismatch: got ({n_envs}, {obs_dim}, {info_dim}), "
                f"expected ({num_envs}, {OBS_DIM}, {INFO_DIM})"
            )
        self.lap_length = float(lap_len)
        self.num_sections = int(num_sections)

        self._obs_nbytes = num_envs * OBS_DIM * 4
        self._info_nbytes = num_envs * INFO_DIM * 8
        self._reset_resp_nbytes = self._obs_nbytes + self._info_nbytes
        self._step_resp_nbytes = self._obs_nbytes + self._info_nbytes + num_envs

    def send_reset(
        self,
        seeds: np.ndarray,
        start_modes: np.ndarray,
        section_ids: np.ndarray,
        reset_mask: np.ndarray,
        dt_ms: int = 16,
    ) -> None:
        payload = (
            b"R"
            + np.ascontiguousarray(seeds, dtype="<u4").tobytes()
            + np.ascontiguousarray(start_modes, dtype="<u1").tobytes()
            + np.ascontiguousarray(section_ids, dtype="<i4").tobytes()
            + np.ascontiguousarray(reset_mask, dtype="<u1").tobytes()
            + struct.pack("<H", dt_ms)
        )
        self._stdin.write(payload)

    def recv_reset(self) -> tuple[np.ndarray, np.ndarray]:
        raw = _read_exact(self._stdout, self._reset_resp_nbytes)
        obs = np.frombuffer(raw, dtype="<f4", count=self.num_envs * OBS_DIM, offset=0).reshape(
            self.num_envs, OBS_DIM
        ).copy()
        info = np.frombuffer(
            raw, dtype="<f8", count=self.num_envs * INFO_DIM, offset=self._obs_nbytes
        ).reshape(self.num_envs, INFO_DIM).copy()
        return obs, info

    def send_step(self, action_masks: np.ndarray, dt_ms: int = 16, repeat: int = 1) -> None:
        payload = (
            b"S"
            + np.ascontiguousarray(action_masks, dtype="<u1").tobytes()
            + struct.pack("<HB", dt_ms, repeat)
        )
        self._stdin.write(payload)

    def recv_step(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raw = _read_exact(self._stdout, self._step_resp_nbytes)
        obs = np.frombuffer(raw, dtype="<f4", count=self.num_envs * OBS_DIM, offset=0).reshape(
            self.num_envs, OBS_DIM
        ).copy()
        info = np.frombuffer(
            raw, dtype="<f8", count=self.num_envs * INFO_DIM, offset=self._obs_nbytes
        ).reshape(self.num_envs, INFO_DIM).copy()
        done = np.frombuffer(
            raw, dtype="<u1", count=self.num_envs, offset=self._obs_nbytes + self._info_nbytes
        ).copy()
        return obs, info, done

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self._stdin.write(b"Q")
                self._stdin.flush()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        for pipe in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass


class HeadlessKartSim:
    """Single-instance headless KartSim simulator.

    Core API:
        obs = sim.reset(track_id="village_R01", seed=0)
        obs, info, done = sim.step(action_mask, dt=0.016)
    """

    def __init__(
        self,
        track_id: str = "village_R01",
        laps: int = 2,
        kart_id: int = 0,
        dual_boost: str = "keys",
    ) -> None:
        self.track_id = track_id
        self.laps = laps
        self.kart_id = kart_id
        self.dual_boost = dual_boost
        self._worker: _NodeWorker | None = None
        self.last_info: dict[str, Any] = {}
        self._ensure_worker(track_id)

    def _ensure_worker(self, track_id: str) -> None:
        if self._worker is not None and self._worker.track_id == track_id:
            return
        if self._worker is not None:
            self._worker.close()
        self.track_id = track_id
        self._worker = _NodeWorker(
            track_id=track_id,
            num_envs=1,
            laps=self.laps,
            kart_id=self.kart_id,
            dual_boost=self.dual_boost,
        )

    @property
    def lap_length(self) -> float:
        assert self._worker is not None
        return self._worker.lap_length

    @property
    def num_sections(self) -> int:
        assert self._worker is not None
        return self._worker.num_sections

    def reset(
        self,
        track_id: str | None = None,
        seed: int = 0,
        start_mode: int = 0,
        section_id: int = 0,
        dt: float = 0.016,
    ) -> np.ndarray:
        """Reset simulation on `track_id` with deterministic `seed` and return normalized 1D obs."""
        if track_id is not None and track_id != self.track_id:
            self._ensure_worker(track_id)
        assert self._worker is not None
        dt_ms = max(1, int(round(dt * 1000.0)))
        self._worker.send_reset(
            seeds=np.array([int(seed) & 0xFFFFFFFF], dtype=np.uint32),
            start_modes=np.array([start_mode], dtype=np.uint8),
            section_ids=np.array([section_id], dtype=np.int32),
            reset_mask=np.array([1], dtype=np.uint8),
            dt_ms=dt_ms,
        )
        obs, info_arr = self._worker.recv_reset()
        self.last_info = unpack_info_row(info_arr[0])
        return obs[0]

    def step(
        self,
        action_mask: int | Sequence[int | bool] | np.ndarray,
        dt: float = 0.016,
        repeat: int = 1,
    ) -> tuple[np.ndarray, dict[str, Any], bool]:
        """Advance simulation by `repeat` ticks of fixed `dt` seconds."""
        assert self._worker is not None
        mask = action_mask_from_keys(action_mask)
        dt_ms = max(1, int(round(dt * 1000.0)))
        self._worker.send_step(
            action_masks=np.array([mask], dtype=np.uint8),
            dt_ms=dt_ms,
            repeat=repeat,
        )
        obs, info_arr, done_arr = self._worker.recv_step()
        info = unpack_info_row(info_arr[0])
        self.last_info = info
        return obs[0], info, bool(done_arr[0])

    def close(self) -> None:
        if self._worker is not None:
            self._worker.close()
            self._worker = None

    def __enter__(self) -> HeadlessKartSim:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class VectorHeadlessKartSim:
    """Multi-process vectorized headless simulator executing W Node.js workers in parallel."""

    def __init__(
        self,
        track_id: str = "village_R01",
        num_workers: int | None = None,
        envs_per_worker: int = 4,
        laps: int = 2,
        kart_id: int = 0,
        dual_boost: str = "keys",
    ) -> None:
        if num_workers is None:
            cpu_cnt = os.cpu_count() or 4
            num_workers = max(1, min(12, cpu_cnt - 4))
        self.track_id = track_id
        self.num_workers = int(num_workers)
        self.envs_per_worker = int(envs_per_worker)
        self.num_envs = self.num_workers * self.envs_per_worker
        self.laps = laps
        self.kart_id = kart_id
        self.dual_boost = dual_boost

        self._workers = [
            _NodeWorker(
                track_id=track_id,
                num_envs=self.envs_per_worker,
                laps=laps,
                kart_id=kart_id,
                dual_boost=dual_boost,
            )
            for _ in range(self.num_workers)
        ]
        self.lap_length = self._workers[0].lap_length
        self.num_sections = self._workers[0].num_sections

        self._obs_buf = np.empty((self.num_envs, OBS_DIM), dtype=np.float32)
        self._info_buf = np.empty((self.num_envs, INFO_DIM), dtype=np.float64)
        self._done_buf = np.empty((self.num_envs,), dtype=np.bool_)

    def reset(
        self,
        seeds: np.ndarray | Sequence[int] | None = None,
        start_modes: np.ndarray | Sequence[int] | None = None,
        section_ids: np.ndarray | Sequence[int] | None = None,
        reset_mask: np.ndarray | Sequence[int | bool] | None = None,
        dt: float = 0.016,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = self.num_envs
        dt_ms = max(1, int(round(dt * 1000.0)))
        seeds_arr = (
            np.arange(n, dtype=np.uint32)
            if seeds is None
            else np.asarray(seeds, dtype=np.uint32)
        )
        modes_arr = (
            np.zeros(n, dtype=np.uint8)
            if start_modes is None
            else np.asarray(start_modes, dtype=np.uint8)
        )
        secs_arr = (
            np.zeros(n, dtype=np.int32)
            if section_ids is None
            else np.asarray(section_ids, dtype=np.int32)
        )
        mask_arr = (
            np.ones(n, dtype=np.uint8)
            if reset_mask is None
            else np.asarray(reset_mask, dtype=np.uint8)
        )

        epw = self.envs_per_worker
        active_workers: list[int] = []
        for w_idx, w in enumerate(self._workers):
            s = w_idx * epw
            e = s + epw
            if np.any(mask_arr[s:e]):
                w.send_reset(seeds_arr[s:e], modes_arr[s:e], secs_arr[s:e], mask_arr[s:e], dt_ms)
                active_workers.append(w_idx)

        for w_idx in active_workers:
            s = w_idx * epw
            e = s + epw
            obs, info = self._workers[w_idx].recv_reset()
            self._obs_buf[s:e] = obs
            self._info_buf[s:e] = info

        return self._obs_buf.copy(), self._info_buf.copy()

    def step(
        self,
        action_masks: np.ndarray | Sequence[int],
        dt: float = 0.016,
        repeat: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        masks = np.asarray(action_masks, dtype=np.uint8)
        if masks.shape != (self.num_envs,):
            raise ValueError(f"Expected action_masks shape {(self.num_envs,)}, got {masks.shape}")
        dt_ms = max(1, int(round(dt * 1000.0)))
        epw = self.envs_per_worker

        # Dispatch to all workers concurrently first
        for w_idx, w in enumerate(self._workers):
            s = w_idx * epw
            w.send_step(masks[s : s + epw], dt_ms=dt_ms, repeat=repeat)

        # Collect results in parallel
        for w_idx, w in enumerate(self._workers):
            s = w_idx * epw
            e = s + epw
            obs, info, done = w.recv_step()
            self._obs_buf[s:e] = obs
            self._info_buf[s:e] = info
            self._done_buf[s:e] = done.astype(np.bool_)

        return self._obs_buf.copy(), self._info_buf.copy(), self._done_buf.copy()

    def close(self) -> None:
        for w in self._workers:
            w.close()
        self._workers.clear()

    def __enter__(self) -> VectorHeadlessKartSim:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
