"""Standard Gymnasium RL environment wrapping the headless KartSim physics engine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import yaml
from gymnasium import spaces

from headless.sim import OBS_DIM, HeadlessKartSim, action_mask_from_keys

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REWARD_CONFIG = REPO_ROOT / "configs" / "reward.yaml"

# 19 valid non-contradictory KartRider key combinations:
# bit 0=Up(1), 1=Down(2), 2=Left(4), 3=Right(8), 4=Shift/Drift(16), 5=Ctrl/Boost(32), 6=Space/Exceed(64)
DISCRETE_ACTION_MASKS = np.array(
    [
        1,   # 0: Up
        5,   # 1: Up + Left
        9,   # 2: Up + Right
        21,  # 3: Up + Left + Drift
        25,  # 4: Up + Right + Drift
        33,  # 5: Up + Boost
        37,  # 6: Up + Left + Boost
        41,  # 7: Up + Right + Boost
        53,  # 8: Up + Left + Drift + Boost
        57,  # 9: Up + Right + Drift + Boost
        0,   # 10: Coast / Throttle-Off (for mini-boost re-tap)
        4,   # 11: Left (throttle-off)
        8,   # 12: Right (throttle-off)
        2,   # 13: Brake / Down
        6,   # 14: Down + Left
        10,  # 15: Down + Right
        65,  # 16: Up + Exceed
        69,  # 17: Up + Left + Exceed
        73,  # 18: Up + Right + Exceed
    ],
    dtype=np.uint8,
)

DISCRETE_ACTION_NAMES = [
    "UP",
    "UP+L",
    "UP+R",
    "UP+L+DRIFT",
    "UP+R+DRIFT",
    "UP+BOOST",
    "UP+L+BOOST",
    "UP+R+BOOST",
    "UP+L+DRIFT+BOOST",
    "UP+R+DRIFT+BOOST",
    "NONE",
    "LEFT",
    "RIGHT",
    "DOWN",
    "DOWN+L",
    "DOWN+R",
    "UP+EXCEED",
    "UP+L+EXCEED",
    "UP+R+EXCEED",
]


@dataclass
class RewardConfig:
    stage: int = 1
    name: str = "default"
    progress_scale: float = 0.25
    max_delta_s: float = 15.0
    reverse_penalty: float = -0.35
    speed_bonus: float = 0.002
    heading_align_bonus: float = 0.01
    gauge_gain_reward: float = 0.5
    boost_bonus: float = 0.03
    dual_boost_bonus: float = 0.0
    mini_boost_bonus: float = 0.0
    exceed_bonus: float = 0.0
    boost_waste_penalty: float = 0.0
    low_speed_penalty: float = 0.0
    low_speed_threshold_kmh: float = 140.0
    time_penalty: float = -0.02
    wall_hit_penalty: float = -0.45
    wall_speed_loss_penalty: float = -0.015
    finish_bonus: float = 150.0
    finish_time_bonus_scale: float = 1500.0
    fail_penalty: float = -25.0
    stall_min_delta_m: float = 0.15
    stall_timeout_steps: int = 90
    reverse_timeout_steps: int = 45
    max_episode_steps: int = 2500
    practice_max_steps: int = 0
    official_start_prob: float = 0.5
    weak_section_sampling: bool = False
    weak_section_alpha: float = 0.0
    focus_sections: list[int] | None = None
    focus_section_prob: float = 0.0


def load_reward_config(path: str | Path | None = None) -> RewardConfig:
    cfg_path = Path(path) if path is not None else DEFAULT_REWARD_CONFIG
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    valid_fields = {f for f in RewardConfig.__dataclass_fields__}
    filtered = {k: v for k, v in raw.items() if k in valid_fields}
    return RewardConfig(**filtered)


MULTIDISCRETE_DIMS = [3, 3, 2, 2, 2]  # [steer(0=N,1=L,2=R), accel(0=Up,1=N,2=Dn), drift, boost, exceed]


def multidiscrete_to_mask(action: Any) -> int:
    a = np.asarray(action, dtype=np.int64).reshape(-1)
    steer, accel, drift, boost, exceed = int(a[0]), int(a[1]), int(a[2]), int(a[3]), int(a[4])
    mask = 0
    if accel == 0:
        mask |= 1   # Up
    elif accel == 2:
        mask |= 2   # Down
    if steer == 1:
        mask |= 4   # Left
    elif steer == 2:
        mask |= 8   # Right
    if drift:
        mask |= 16  # Shift
    if boost:
        mask |= 32  # Ctrl
    if exceed:
        mask |= 64  # Space
    return mask


def decode_action_to_mask(action: Any, action_mode: str = "discrete") -> int:
    if action_mode == "discrete":
        idx = int(np.asarray(action).item())
        return int(DISCRETE_ACTION_MASKS[idx])
    if action_mode == "multibinary":
        return action_mask_from_keys(action)
    if action_mode == "multidiscrete":
        return multidiscrete_to_mask(action)
    raise ValueError(
        f"Unsupported action_mode={action_mode!r}; use 'discrete', 'multibinary', or 'multidiscrete'."
    )


class KartEnv(gym.Env):
    """Gymnasium environment for high-speed KartSim RL training.

    Observation (59D float32, normalized):
      [0:16]  Vehicle physics (speed, fwd/lat/vert vel, yaw rate, heading sin/cos,
              lateral offset, drifting, drift dir, boost gauge, nitro slots,
              boost remaining, instant boost ready, grounded, wall hit)
      [16:35] 19-direction wall raycasts in [0, 1] (normalized by 80 m)
      [35:59] 8 upcoming centerline waypoints in local frame (rel_right, rel_fwd, curvature_sin)

    Action:
      - action_mode="discrete": Discrete(16) valid KartRider key combinations
      - action_mode="multibinary": MultiBinary(6) [Up, Down, Left, Right, Shift, Ctrl]
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        track_id: str = "village_R01",
        laps: int = 1,
        kart_id: int = 0,
        dual_boost: str = "keys",
        action_mode: str = "discrete",
        action_repeat: int = 2,
        dt: float = 0.016,
        reward_config: str | Path | RewardConfig | None = None,
        eval_mode: bool = False,
    ) -> None:
        super().__init__()
        if action_mode not in ("discrete", "multibinary", "multidiscrete"):
            raise ValueError(f"Invalid action_mode: {action_mode}")

        self.track_id = track_id
        self.laps = int(laps)
        self.kart_id = int(kart_id)
        self.dual_boost = dual_boost
        self.action_mode = action_mode
        self.action_repeat = max(1, int(action_repeat))
        self.dt = float(dt)
        self.eval_mode = bool(eval_mode)

        if isinstance(reward_config, RewardConfig):
            self.reward_cfg = reward_config
        else:
            self.reward_cfg = load_reward_config(reward_config)

        self.observation_space = spaces.Box(
            low=-5.0,
            high=5.0,
            shape=(OBS_DIM,),
            dtype=np.float32,
        )
        if action_mode == "discrete":
            self.action_space = spaces.Discrete(len(DISCRETE_ACTION_MASKS))
        elif action_mode == "multidiscrete":
            self.action_space = spaces.MultiDiscrete(MULTIDISCRETE_DIMS)
        else:
            self.action_space = spaces.MultiBinary(6)

        self.sim = HeadlessKartSim(
            track_id=self.track_id,
            laps=self.laps,
            kart_id=self.kart_id,
            dual_boost=self.dual_boost,
        )

        self._prev_progress = 0.0
        self._start_progress = 0.0
        self._prev_kmh = 0.0
        self._prev_gauge_total = 0.0
        self._stall_steps = 0
        self._reverse_steps = 0
        self._episode_steps = 0
        self._wall_hits = 0
        self._episode_return = 0.0
        self._is_official_start = True
        self._section_failures = np.ones(max(1, self.sim.num_sections), dtype=np.float64)

    def _sample_start(self, options: dict[str, Any] | None) -> tuple[int, int]:
        if options and "start_mode" in options:
            return int(options["start_mode"]), int(options.get("section_id", 0))
        if self.eval_mode:
            return 0, 0
        if float(self.np_random.random()) < self.reward_cfg.official_start_prob:
            return 0, 0
        if self.reward_cfg.weak_section_sampling:
            weights = np.power(self._section_failures, max(0.0, self.reward_cfg.weak_section_alpha))
            probs = weights / weights.sum()
            sec = int(self.np_random.choice(len(probs), p=probs))
            return 2, sec
        return 1, 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        sim_seed = int(self.np_random.integers(0, 2**31 - 1))
        start_mode, section_id = self._sample_start(options)
        self._is_official_start = start_mode == 0

        obs = self.sim.reset(
            track_id=self.track_id,
            seed=sim_seed,
            start_mode=start_mode,
            section_id=section_id,
            dt=self.dt,
        )
        obs = np.clip(obs, -5.0, 5.0).astype(np.float32, copy=False)
        info = dict(self.sim.last_info)

        self._prev_progress = info["progress_m"]
        self._start_progress = info["progress_m"]
        self._prev_kmh = info["kmh"]
        self._prev_gauge_total = info["boost_gauge"] + float(info["nitro"])
        self._stall_steps = 0
        self._reverse_steps = 0
        self._episode_steps = 0
        self._wall_hits = 0
        self._episode_return = 0.0

        info["is_official_start"] = self._is_official_start
        info["progress_ratio"] = 0.0
        return obs, info

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        mask = decode_action_to_mask(action, self.action_mode)
        obs, info, sim_done = self.sim.step(mask, dt=self.dt, repeat=self.action_repeat)
        obs = np.clip(obs, -5.0, 5.0).astype(np.float32, copy=False)

        cfg = self.reward_cfg
        self._episode_steps += 1

        raw_delta_s = info["progress_m"] - self._prev_progress
        # Protect against large wrap artifacts while keeping genuine forward/backward motion
        delta_s = float(np.clip(raw_delta_s, -cfg.max_delta_s, cfg.max_delta_s))
        self._prev_progress = info["progress_m"]

        reward = cfg.time_penalty
        if delta_s >= 0.0:
            reward += cfg.progress_scale * delta_s
        else:
            reward += cfg.reverse_penalty * abs(delta_s)

        # Speed & heading alignment
        heading_cos = float(obs[6])
        if info["kmh"] > 1.0 and heading_cos > 0.0:
            reward += cfg.speed_bonus * (info["kmh"] / 100.0) * heading_cos
        reward += cfg.heading_align_bonus * heading_cos

        # Boost gauge gain & active boosting
        gauge_total = info["boost_gauge"] + float(info["nitro"])
        gauge_delta = max(0.0, gauge_total - self._prev_gauge_total)
        reward += cfg.gauge_gain_reward * min(gauge_delta, 0.5)
        self._prev_gauge_total = gauge_total
        if info["boosting"]:
            reward += cfg.boost_bonus

        # Wall hit penalty
        if info["wall_hit"]:
            self._wall_hits += 1
            speed_loss = max(0.0, self._prev_kmh - info["kmh"])
            reward += cfg.wall_hit_penalty + cfg.wall_speed_loss_penalty * speed_loss
        self._prev_kmh = info["kmh"]

        # Stall / reverse tracking
        if delta_s <= cfg.stall_min_delta_m:
            self._stall_steps += 1
        else:
            self._stall_steps = 0

        if delta_s < -0.05:
            self._reverse_steps += 1
        else:
            self._reverse_steps = 0

        terminated = False
        truncated = False
        outcome = "running"

        if info["finished"]:
            terminated = True
            outcome = "finished"
            race_sec = max(10.0, info["race_ms"] / 1000.0)
            reward += cfg.finish_bonus + cfg.finish_time_bonus_scale / race_sec
        elif sim_done or info["fell"] or info["stuck"]:
            terminated = True
            outcome = "fell" if info["fell"] else "stuck"
            reward += cfg.fail_penalty
        elif self._reverse_steps >= cfg.reverse_timeout_steps:
            terminated = True
            outcome = "reverse"
            reward += cfg.fail_penalty
        elif self._stall_steps >= cfg.stall_timeout_steps:
            terminated = True
            outcome = "stall"
            reward += cfg.fail_penalty
        elif self._episode_steps >= cfg.max_episode_steps:
            truncated = True
            outcome = "timeout"

        if terminated and outcome != "finished":
            sec = int(np.clip(info["section"], 0, len(self._section_failures) - 1))
            self._section_failures[sec] += 1.0

        self._episode_return += reward
        total_track_m = max(1.0, info["lap_length_m"] * self.laps)
        gained_m = max(0.0, info["progress_m"] - self._start_progress)

        out_info = dict(info)
        out_info.update(
            {
                "delta_s": delta_s,
                "wall_hits": self._wall_hits,
                "episode_steps": self._episode_steps,
                "episode_return": self._episode_return,
                "progress_gained_m": gained_m,
                "progress_ratio": min(1.0, gained_m / total_track_m),
                "outcome": outcome,
                "is_official_start": self._is_official_start,
            }
        )
        return obs, float(reward), bool(terminated), bool(truncated), out_info

    def close(self) -> None:
        self.sim.close()
