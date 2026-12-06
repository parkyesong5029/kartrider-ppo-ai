"""High-speed vectorized KartSim RL environment with curriculum respawn and replay capture."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from env.kart_env import (
    DISCRETE_ACTION_MASKS,
    MULTIDISCRETE_DIMS,
    RewardConfig,
    load_reward_config,
)
from headless.sim import (
    FLAG_BOOSTING,
    FLAG_FELL,
    FLAG_FINISHED,
    FLAG_MINI_BOOST,
    FLAG_STUCK,
    FLAG_WALL_HIT,
    OBS_DIM,
    VectorHeadlessKartSim,
)


class VecKartEnv:
    """Vectorized RL environment backed directly by parallel Node.js physics workers.

    Avoids Python multiprocessing pickle overhead while executing identical MDP/reward
    logic to `KartEnv` in vectorized NumPy.
    """

    def __init__(
        self,
        track_id: str = "village_R01",
        num_workers: int = 8,
        envs_per_worker: int = 4,
        laps: int = 1,
        kart_id: int = 0,
        dual_boost: str = "keys",
        action_mode: str = "discrete",
        action_repeat: int = 2,
        dt: float = 0.016,
        reward_config: str | Path | RewardConfig | None = None,
        seed: int = 42,
        eval_mode: bool = False,
        record_official_actions: bool = True,
    ) -> None:
        self.track_id = track_id
        self.laps = int(laps)
        self.kart_id = int(kart_id)
        self.dual_boost = dual_boost
        self.action_mode = action_mode
        self.action_repeat = max(1, int(action_repeat))
        self.dt = float(dt)
        self.eval_mode = bool(eval_mode)
        self.record_official_actions = bool(record_official_actions)

        self.reward_cfg = (
            reward_config if isinstance(reward_config, RewardConfig) else load_reward_config(reward_config)
        )
        self.rng = np.random.default_rng(seed)

        self.sim = VectorHeadlessKartSim(
            track_id=track_id,
            num_workers=num_workers,
            envs_per_worker=envs_per_worker,
            laps=laps,
            kart_id=kart_id,
            dual_boost=dual_boost,
        )
        self.num_envs = self.sim.num_envs
        self.obs_dim = OBS_DIM
        if action_mode == "discrete":
            self.num_actions = len(DISCRETE_ACTION_MASKS)
        elif action_mode == "multidiscrete":
            self.num_actions = sum(MULTIDISCRETE_DIMS)  # 12 logits across 5 factored heads
        else:
            self.num_actions = 6
        self.lap_length = self.sim.lap_length
        self.num_sections = self.sim.num_sections

        n = self.num_envs
        self._prev_progress = np.zeros(n, dtype=np.float64)
        self._start_progress = np.zeros(n, dtype=np.float64)
        self._prev_kmh = np.zeros(n, dtype=np.float64)
        self._prev_gauge = np.zeros(n, dtype=np.float64)
        self._prev_nitro = np.zeros(n, dtype=np.float64)
        self._prev_mini_boost = np.zeros(n, dtype=np.bool_)
        self._stall_steps = np.zeros(n, dtype=np.int32)
        self._reverse_steps = np.zeros(n, dtype=np.int32)
        self._episode_steps = np.zeros(n, dtype=np.int32)
        self._wall_hits = np.zeros(n, dtype=np.int32)
        self._episode_return = np.zeros(n, dtype=np.float64)
        self._is_official = np.ones(n, dtype=np.bool_)
        self._section_failures = np.ones(max(1, self.num_sections), dtype=np.float64)
        self._action_histories: list[list[int]] = [[] for _ in range(n)]

    def set_reward_config(self, cfg: RewardConfig) -> None:
        self.reward_cfg = cfg

    def _sample_reset_params(self, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = self.num_envs
        seeds = self.rng.integers(0, 2**31 - 1, size=n, dtype=np.uint32)
        modes = np.zeros(n, dtype=np.uint8)
        sections = np.zeros(n, dtype=np.int32)
        if self.eval_mode:
            return seeds, modes, sections

        cfg = self.reward_cfg
        for i in np.flatnonzero(mask):
            r = float(self.rng.random())
            if cfg.focus_sections and r < cfg.focus_section_prob:
                modes[i] = 2
                sections[i] = int(self.rng.choice(cfg.focus_sections))
            elif float(self.rng.random()) < cfg.official_start_prob:
                modes[i] = 0
                sections[i] = 0
            elif cfg.weak_section_sampling:
                weights = np.power(self._section_failures, max(0.0, cfg.weak_section_alpha))
                probs = weights / weights.sum()
                modes[i] = 2
                sections[i] = int(self.rng.choice(len(probs), p=probs))
            else:
                modes[i] = 1
                sections[i] = 0
        return seeds, modes, sections

    def reset(self) -> np.ndarray:
        mask = np.ones(self.num_envs, dtype=np.uint8)
        seeds, modes, sections = self._sample_reset_params(mask)
        obs, info = self.sim.reset(
            seeds=seeds,
            start_modes=modes,
            section_ids=sections,
            reset_mask=mask,
            dt=self.dt,
        )
        self._init_env_trackers(mask.astype(np.bool_), modes, info)
        return np.clip(obs, -5.0, 5.0).astype(np.float32, copy=False)

    def _init_env_trackers(self, reset_bool: np.ndarray, modes: np.ndarray, info: np.ndarray) -> None:
        idx = np.flatnonzero(reset_bool)
        if len(idx) == 0:
            return
        self._prev_progress[idx] = info[idx, 10]
        self._start_progress[idx] = info[idx, 10]
        self._prev_kmh[idx] = info[idx, 6]
        self._prev_gauge[idx] = info[idx, 7]
        self._prev_nitro[idx] = info[idx, 8]
        self._prev_mini_boost[idx] = False
        self._stall_steps[idx] = 0
        self._reverse_steps[idx] = 0
        self._episode_steps[idx] = 0
        self._wall_hits[idx] = 0
        self._episode_return[idx] = 0.0
        self._is_official[idx] = modes[idx] == 0
        for i in idx:
            self._action_histories[i].clear()

    def _actions_to_masks(self, actions: np.ndarray) -> np.ndarray:
        if self.action_mode == "discrete":
            return DISCRETE_ACTION_MASKS[np.asarray(actions, dtype=np.int64)]
        if self.action_mode == "multidiscrete":
            a = np.asarray(actions, dtype=np.int64)
            masks = np.zeros(a.shape[0], dtype=np.uint8)
            masks |= np.where(a[:, 1] == 0, 1, 0).astype(np.uint8)   # Up
            masks |= np.where(a[:, 1] == 2, 2, 0).astype(np.uint8)   # Down
            masks |= np.where(a[:, 0] == 1, 4, 0).astype(np.uint8)   # Left
            masks |= np.where(a[:, 0] == 2, 8, 0).astype(np.uint8)   # Right
            masks |= np.where(a[:, 2] == 1, 16, 0).astype(np.uint8)  # Drift
            masks |= np.where(a[:, 3] == 1, 32, 0).astype(np.uint8)  # Boost
            masks |= np.where(a[:, 4] == 1, 64, 0).astype(np.uint8)  # Exceed
            return masks
        arr = np.asarray(actions, dtype=np.uint8)
        weights = np.array([1, 2, 4, 8, 16, 32], dtype=np.uint8)
        return (arr[:, :6] * weights).sum(axis=1, dtype=np.uint8)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        """Step all environments, auto-resetting completed episodes.

        Returns:
            next_obs: float32[N, OBS_DIM] (post auto-reset)
            rewards: float32[N]
            terminated: bool[N]
            truncated: bool[N]
            completed_episodes: list of summary dicts for episodes that finished this step
        """
        masks = self._actions_to_masks(actions)
        if self.record_official_actions:
            for i in np.flatnonzero(self._is_official):
                m = int(masks[i])
                for _ in range(self.action_repeat):
                    self._action_histories[i].append(m)

        obs, info, sim_done = self.sim.step(masks, dt=self.dt, repeat=self.action_repeat)
        obs = np.clip(obs, -5.0, 5.0).astype(np.float32, copy=False)

        cfg = self.reward_cfg
        self._episode_steps += 1

        progress = info[:, 10]
        kmh = info[:, 6]
        gauge = np.minimum(info[:, 7], 1.0)
        nitro = info[:, 8]
        race_ms = info[:, 13]
        flags = info[:, 14].astype(np.int64)
        sections = info[:, 12].astype(np.int32)

        raw_delta_s = progress - self._prev_progress
        delta_s = np.clip(raw_delta_s, -cfg.max_delta_s, cfg.max_delta_s)
        self._prev_progress = progress.copy()

        rewards = np.full(self.num_envs, cfg.time_penalty, dtype=np.float64)
        rewards += np.where(delta_s >= 0.0, cfg.progress_scale * delta_s, cfg.reverse_penalty * np.abs(delta_s))

        heading_cos = obs[:, 6].astype(np.float64)
        moving_aligned = (kmh > 1.0) & (heading_cos > 0.0)
        rewards += np.where(moving_aligned, cfg.speed_bonus * (kmh / 100.0) * heading_cos, 0.0)
        rewards += cfg.heading_align_bonus * heading_cos

        # Bug-free gauge delta: never penalizes spending a nitro slot while still rewarding fill->slot conversion
        nitro_gained = np.maximum(0.0, nitro - self._prev_nitro)
        gauge_delta = np.clip((gauge - self._prev_gauge) + nitro_gained, 0.0, 0.5)
        rewards += cfg.gauge_gain_reward * gauge_delta
        self._prev_gauge = gauge.copy()
        self._prev_nitro = nitro.copy()

        mini_boost = (flags & FLAG_MINI_BOOST) != 0
        if cfg.mini_boost_bonus != 0.0:
            mini_trigger = mini_boost & (~self._prev_mini_boost)
            rewards += np.where(mini_trigger, cfg.mini_boost_bonus, 0.0)
        self._prev_mini_boost = mini_boost

        boosting = (flags & FLAG_BOOSTING) != 0
        rewards += np.where(boosting, cfg.boost_bonus, 0.0)
        if cfg.dual_boost_bonus != 0.0:
            dual_boosting = obs[:, 18] > 0.5
            rewards += np.where(dual_boosting, cfg.dual_boost_bonus, 0.0)
        if cfg.exceed_bonus != 0.0:
            exceeding = obs[:, 17] > 0.5
            rewards += np.where(exceeding, cfg.exceed_bonus, 0.0)
        if cfg.boost_waste_penalty != 0.0:
            nitro_full_idle = (nitro >= 2.0) & (~boosting)
            rewards += np.where(nitro_full_idle, cfg.boost_waste_penalty, 0.0)
        if cfg.low_speed_penalty != 0.0:
            grounded = obs[:, 14] > 0.5
            past_start = self._episode_steps > 35
            slow = grounded & past_start & (kmh < cfg.low_speed_threshold_kmh)
            rewards += np.where(slow, cfg.low_speed_penalty * (cfg.low_speed_threshold_kmh - kmh) / 100.0, 0.0)

        wall_hit = (flags & FLAG_WALL_HIT) != 0
        speed_loss = np.maximum(0.0, self._prev_kmh - kmh)
        rewards += np.where(wall_hit, cfg.wall_hit_penalty + cfg.wall_speed_loss_penalty * speed_loss, 0.0)
        self._wall_hits += wall_hit.astype(np.int32)
        self._prev_kmh = kmh.copy()

        stalled_now = delta_s <= cfg.stall_min_delta_m
        self._stall_steps = np.where(stalled_now, self._stall_steps + 1, 0)
        rev_now = delta_s < -0.05
        self._reverse_steps = np.where(rev_now, self._reverse_steps + 1, 0)

        finished = (flags & FLAG_FINISHED) != 0
        fell = (flags & FLAG_FELL) != 0
        stuck = (flags & FLAG_STUCK) != 0
        rev_fail = self._reverse_steps >= cfg.reverse_timeout_steps
        stall_fail = self._stall_steps >= cfg.stall_timeout_steps
        step_limits = (
            np.where(self._is_official, cfg.max_episode_steps, cfg.practice_max_steps)
            if cfg.practice_max_steps > 0
            else cfg.max_episode_steps
        )
        timeout = self._episode_steps >= step_limits

        failed = (~finished) & (sim_done | fell | stuck | rev_fail | stall_fail)
        terminated = finished | failed
        truncated = (~terminated) & timeout

        if np.any(finished):
            race_sec = np.maximum(10.0, race_ms / 1000.0)
            rewards = np.where(finished, rewards + cfg.finish_bonus + cfg.finish_time_bonus_scale / race_sec, rewards)
        if np.any(failed):
            rewards = np.where(failed, rewards + cfg.fail_penalty, rewards)

        self._episode_return += rewards

        done_any = terminated | truncated
        completed_episodes: list[dict[str, Any]] = []
        if np.any(done_any):
            total_track_m = max(1.0, self.lap_length * self.laps)
            for i in np.flatnonzero(done_any):
                if finished[i]:
                    outcome = "finished"
                elif fell[i]:
                    outcome = "fell"
                elif stuck[i]:
                    outcome = "stuck"
                elif rev_fail[i]:
                    outcome = "reverse"
                elif stall_fail[i]:
                    outcome = "stall"
                else:
                    outcome = "timeout"

                if failed[i]:
                    sec = int(np.clip(sections[i], 0, len(self._section_failures) - 1))
                    self._section_failures[sec] += 1.0

                gained_m = float(max(0.0, progress[i] - self._start_progress[i]))
                ep_info: dict[str, Any] = {
                    "env_idx": int(i),
                    "outcome": outcome,
                    "finished": bool(finished[i]),
                    "is_official_start": bool(self._is_official[i]),
                    "episode_return": float(self._episode_return[i]),
                    "episode_steps": int(self._episode_steps[i]),
                    "wall_hits": int(self._wall_hits[i]),
                    "progress_gained_m": gained_m,
                    "progress_ratio": float(min(1.0, gained_m / total_track_m)),
                    "race_ms": float(race_ms[i]),
                    "lap_time_sec": float(race_ms[i] / 1000.0) if finished[i] else None,
                    "final_section": int(sections[i]),
                }
                if self.record_official_actions and self._is_official[i] and finished[i]:
                    ep_info["action_masks"] = list(self._action_histories[i])
                completed_episodes.append(ep_info)

            # Auto-reset completed environments
            reset_mask = done_any.astype(np.uint8)
            seeds, modes, sec_ids = self._sample_reset_params(reset_mask)
            obs_reset, info_reset = self.sim.reset(
                seeds=seeds,
                start_modes=modes,
                section_ids=sec_ids,
                reset_mask=reset_mask,
                dt=self.dt,
            )
            reset_idx = np.flatnonzero(done_any)
            obs[reset_idx] = np.clip(obs_reset[reset_idx], -5.0, 5.0).astype(np.float32, copy=False)
            self._init_env_trackers(done_any, modes, info_reset)

        return obs, rewards.astype(np.float32), terminated, truncated, completed_episodes

    def close(self) -> None:
        self.sim.close()

    def __enter__(self) -> VecKartEnv:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
