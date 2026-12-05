"""Determinism, API, and sanity tests for the headless KartSim simulator."""

from __future__ import annotations

import struct

import numpy as np
import pytest

from headless.sim import (
    INFO_DIM,
    OBS_DIM,
    HeadlessKartSim,
    VectorHeadlessKartSim,
    action_mask_from_keys,
)


def _generate_input_sequence(num_steps: int = 1000) -> list[int]:
    """Deterministic scripted sequence exercising throttle, steering, short drift, mini-boost, and boost."""
    seq: list[int] = []
    for t in range(num_steps):
        up = 1
        down = 0
        left = 0
        right = 0
        drift = 0
        boost = 0

        # Accelerate straight first, then alternate short balanced drifts & steering
        if t >= 100:
            phase = (t - 100) % 120
            if 0 <= phase < 12:
                left = 1
                if 2 <= phase < 8:
                    drift = 1
            elif phase == 14:
                up = 0  # release forward briefly so next tick triggers mini-boost
            elif 40 <= phase < 52:
                right = 1
                if 42 <= phase < 48:
                    drift = 1
            elif phase == 54:
                up = 0
            elif phase == 80:
                boost = 1

        seq.append(action_mask_from_keys([up, down, left, right, drift, boost]))
    return seq


def _f64_bits(val: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(val)))[0]


def test_determinism_1000_steps_bit_exact() -> None:
    """Running the exact same 1,000-step key sequence twice must match bit-for-bit."""
    seq = _generate_input_sequence(1000)

    def run_once() -> tuple[np.ndarray, dict, int]:
        with HeadlessKartSim(track_id="village_R01", laps=2, kart_id=0) as sim:
            obs = sim.reset(track_id="village_R01", seed=2026)
            assert obs.shape == (OBS_DIM,)
            assert obs.dtype == np.float32
            assert np.all(np.isfinite(obs))
            info = sim.last_info
            steps_done = 0
            for mask in seq:
                obs, info, done = sim.step(mask, dt=0.016)
                steps_done += 1
                if done:
                    # Reset deterministically if a scripted input hits a reset zone
                    obs = sim.reset(track_id="village_R01", seed=2026 + steps_done)
                    info = sim.last_info
            return obs, info, steps_done

    obs1, info1, steps1 = run_once()
    obs2, info2, steps2 = run_once()

    assert steps1 == 1000 and steps2 == 1000
    assert info1["progress_m"] > 50.0, f"Expected meaningful forward progress, got {info1['progress_m']}"
    assert info1["boost_gauge"] > 0.0 or info1["nitro"] > 0, "Expected drift gauge accumulation"

    # Bit-level IEEE-754 identity on final coordinates, velocity, speed, and gauge
    for key in ("x", "y", "z", "vx", "vy", "vz", "kmh", "boost_gauge", "progress_m", "race_ms"):
        assert _f64_bits(info1[key]) == _f64_bits(info2[key]), (
            f"Bit mismatch on {key}: {info1[key]!r} vs {info2[key]!r}"
        )

    # Bit-level identity on full float32 observation vector
    assert np.array_equal(obs1.view(np.uint32), obs2.view(np.uint32))


def test_vector_matches_scalar_determinism() -> None:
    """Vectorized worker must produce bit-identical state to the scalar simulator."""
    seq = _generate_input_sequence(250)

    with HeadlessKartSim(track_id="village_R01", laps=2, kart_id=0) as scalar, VectorHeadlessKartSim(
        track_id="village_R01", num_workers=2, envs_per_worker=2, laps=2, kart_id=0
    ) as vec:
        s_obs = scalar.reset(track_id="village_R01", seed=7)
        v_obs, v_info = vec.reset(seeds=[7, 7, 7, 7])
        assert v_obs.shape == (4, OBS_DIM)
        assert v_info.shape == (4, INFO_DIM)
        assert np.array_equal(s_obs.view(np.uint32), v_obs[0].view(np.uint32))

        for mask in seq:
            s_obs, s_info, s_done = scalar.step(mask, dt=0.016)
            v_obs, v_info, v_done = vec.step([mask, mask, mask, mask], dt=0.016)
            if s_done:
                break

        for env_i in range(4):
            assert np.array_equal(s_obs.view(np.uint32), v_obs[env_i].view(np.uint32))
            assert _f64_bits(s_info["x"]) == _f64_bits(v_info[env_i, 0])
            assert _f64_bits(s_info["y"]) == _f64_bits(v_info[env_i, 1])
            assert _f64_bits(s_info["z"]) == _f64_bits(v_info[env_i, 2])
            assert _f64_bits(s_info["kmh"]) == _f64_bits(v_info[env_i, 6])
            assert _f64_bits(s_info["boost_gauge"]) == _f64_bits(v_info[env_i, 7])


def test_observation_ranges_and_raycasts() -> None:
    """Raycast distances should stay in [0, 1] and detect track walls without NaNs."""
    with HeadlessKartSim(track_id="village_R01", laps=2, kart_id=0) as sim:
        obs = sim.reset(track_id="village_R01", seed=1)
        rays = obs[16:35]
        assert rays.shape == (19,)
        assert np.all(rays >= 0.0) and np.all(rays <= 1.0)
        # Side rays (-90/+90 deg) on a bounded track should hit walls well within 80 m
        assert np.min(rays) < 0.9, f"Expected side wall hit within 80 m, got min ray={np.min(rays)}"

        for _ in range(120):
            obs, info, done = sim.step([1, 0, 0, 0, 0, 0], dt=0.016)
            assert np.all(np.isfinite(obs))
            assert not done
        assert info["kmh"] > 100.0
