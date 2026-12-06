"""Phase 3 verification tests: Gymnasium check_env, curriculum configs, and 10,000-step stability."""

from __future__ import annotations

import gc
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from env.kart_env import KartEnv, load_reward_config
from env.vec_kart_env import VecKartEnv
from headless.sim import OBS_DIM

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("action_mode", ["discrete", "multibinary"])
def test_gymnasium_check_env(action_mode: str) -> None:
    """KartEnv must pass gymnasium.utils.env_checker.check_env for both action modes."""
    env = KartEnv(
        track_id="village_R01",
        laps=1,
        kart_id=0,
        action_mode=action_mode,
        action_repeat=2,
        reward_config=REPO_ROOT / "configs" / "reward.yaml",
    )
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()


def test_curriculum_configs_load() -> None:
    """All three curriculum stage configs must load with expected progression."""
    s1 = load_reward_config(REPO_ROOT / "configs" / "curriculum_stage1_finish.yaml")
    s2 = load_reward_config(REPO_ROOT / "configs" / "curriculum_stage2_speed.yaml")
    s3 = load_reward_config(REPO_ROOT / "configs" / "curriculum_stage3_weak_sections.yaml")
    assert s1.stage == 1 and s2.stage == 2 and s3.stage == 3
    assert s2.wall_hit_penalty < s1.wall_hit_penalty  # stronger wall penalty in stage 2
    assert s3.weak_section_sampling is True and s3.weak_section_alpha > 0.0


def test_random_agent_10000_steps_no_nan_no_leak() -> None:
    """Run 10,000 random steps and verify zero NaN/Inf values and stable Python heap memory."""
    env = KartEnv(
        track_id="village_R01",
        laps=1,
        kart_id=0,
        action_mode="discrete",
        action_repeat=2,
        reward_config=REPO_ROOT / "configs" / "reward.yaml",
    )
    try:
        obs, info = env.reset(seed=1234)
        assert np.all(np.isfinite(obs))

        # Warm up allocations before measuring memory delta
        for _ in range(500):
            a = env.action_space.sample()
            obs, r, term, trunc, info = env.step(a)
            if term or trunc:
                obs, info = env.reset()

        gc.collect()
        tracemalloc.start()
        snap_start = tracemalloc.take_snapshot()

        episodes = 0
        for step_i in range(10_000):
            a = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(a)
            assert obs.dtype == np.float32
            assert np.all(np.isfinite(obs)), f"Non-finite obs at step {step_i}"
            assert np.isfinite(reward), f"Non-finite reward at step {step_i}"
            assert env.observation_space.contains(obs)
            if terminated or truncated:
                episodes += 1
                obs, info = env.reset()
                assert np.all(np.isfinite(obs))

        gc.collect()
        current_bytes, peak_bytes = tracemalloc.get_traced_memory()
        snap_end = tracemalloc.take_snapshot()
        tracemalloc.stop()

        diff_bytes = sum(stat.size_diff for stat in snap_end.compare_to(snap_start, "lineno"))
        # Traced Python heap growth across 10,000 steps should stay tiny (< 5 MB)
        assert diff_bytes < 5 * 1024 * 1024, f"Potential memory leak: +{diff_bytes / 1e6:.2f} MB"
        assert episodes >= 1
    finally:
        env.close()


def test_vec_kart_env_step_and_autoreset() -> None:
    """VecKartEnv must step cleanly in parallel and produce finite outputs."""
    with VecKartEnv(
        track_id="village_R01",
        num_workers=2,
        envs_per_worker=4,
        laps=1,
        action_mode="discrete",
        action_repeat=2,
        seed=99,
    ) as vec:
        obs = vec.reset()
        assert obs.shape == (8, OBS_DIM)
        assert np.all(np.isfinite(obs))
        rng = np.random.default_rng(7)
        for _ in range(200):
            actions = rng.integers(0, vec.num_actions, size=vec.num_envs)
            obs, rewards, term, trunc, completed = vec.step(actions)
            assert obs.shape == (8, OBS_DIM)
            assert np.all(np.isfinite(obs))
            assert np.all(np.isfinite(rewards))
