"""20-episode evaluation, deep sector/wall/booster diagnostics, and 3-gate anti-exploit verifier for ice_I01."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from env.kart_env import DISCRETE_ACTION_MASKS, KartEnv, RewardConfig, decode_action_to_mask
from eval.evaluate import load_policy_checkpoint
from headless.sim import HeadlessKartSim
from tools.replay_format import build_replay_payload, load_replay_json, save_replay_json, ticks_to_action_masks
from train.policy import FrameStacker, KartActorCritic, RunningObsNormalizer

REPO_ROOT = Path(__file__).resolve().parent.parent


@torch.no_grad()
def run_detailed_deterministic_episode(
    policy: KartActorCritic,
    obs_norm: RunningObsNormalizer,
    device: torch.device,
    *,
    track_id: str,
    laps: int,
    kart_id: int,
    dual_boost: str,
    action_mode: str,
    action_repeat: int,
    frame_stack: int,
    max_episode_steps: int = 5000,
) -> dict[str, Any]:
    """Run 1 deterministic official-start episode recording full per-decision telemetry & per-tick actions."""
    policy.eval()
    scale = 2.0 / max(1, action_repeat)
    cfg = RewardConfig(
        max_episode_steps=int(max_episode_steps * scale),
        stall_timeout_steps=int(160 * scale),
        reverse_timeout_steps=int(60 * scale),
    )
    action_masks: list[int] = []
    telemetry: list[dict[str, Any]] = []
    wall_events: list[dict[str, Any]] = []
    visited_per_lap: dict[int, set[int]] = defaultdict(set)
    max_step_jump_m = 0.0

    with KartEnv(
        track_id=track_id,
        laps=laps,
        kart_id=kart_id,
        dual_boost=dual_boost,
        action_mode=action_mode,
        action_repeat=action_repeat,
        reward_config=cfg,
        eval_mode=True,
    ) as env:
        num_sections = env.sim.num_sections
        lap_length_m = env.sim.lap_length
        obs, init_info = env.reset(seed=0)
        stacker = FrameStacker(1, obs.shape[0], stack_size=frame_stack)
        stacked = stacker.reset_all(obs_norm.normalize(obs)[None, :])
        lstm_state = policy.init_lstm_state(1, device)
        done_t = torch.zeros(1, device=device)

        prev_pos = (float(init_info["x"]), float(init_info["y"]), float(init_info["z"]))
        prev_kmh = float(init_info["kmh"])
        prev_lap = int(init_info["lap"])
        lap_split_ms: list[float] = []
        last_lap_mark_ms = 0.0

        done = False
        last_info: dict[str, Any] = dict(init_info)
        while not done:
            x = torch.as_tensor(stacked, dtype=torch.float32, device=device)
            act_t, _, _, _, lstm_state = policy.get_action_and_value(
                x, lstm_state=lstm_state, done=done_t, deterministic=True
            )
            if action_mode == "discrete":
                act = int(act_t.item())
                mask = int(DISCRETE_ACTION_MASKS[act])
            elif action_mode == "multidiscrete":
                act = act_t[0].cpu().numpy().astype(np.int64)
                mask = decode_action_to_mask(act, "multidiscrete")
            else:
                act = act_t[0].cpu().numpy().astype(np.int8)
                mask = int(sum((1 << i) for i, b in enumerate(act) if b))

            for _ in range(action_repeat):
                action_masks.append(mask)

            obs, _, term, trunc, last_info = env.step(act)
            done = term or trunc

            pos = (float(last_info["x"]), float(last_info["y"]), float(last_info["z"]))
            jump = math.dist(prev_pos, pos)
            if jump > max_step_jump_m:
                max_step_jump_m = jump
            prev_pos = pos

            cur_lap = int(last_info["lap"])
            cur_sec = int(last_info["section"])
            if 1 <= cur_lap <= laps:
                visited_per_lap[cur_lap].add(cur_sec)
            if cur_lap > prev_lap and prev_lap >= 1:
                lap_split_ms.append(float(last_info["race_ms"]) - last_lap_mark_ms)
                last_lap_mark_ms = float(last_info["race_ms"])
            prev_lap = cur_lap

            kmh = float(last_info["kmh"])
            if last_info["wall_hit"]:
                wall_events.append(
                    {
                        "race_ms": float(last_info["race_ms"]),
                        "lap": cur_lap,
                        "section": cur_sec,
                        "x": round(pos[0], 2),
                        "y": round(pos[1], 2),
                        "z": round(pos[2], 2),
                        "pre_kmh": round(prev_kmh, 1),
                        "post_kmh": round(kmh, 1),
                        "speed_loss": round(max(0.0, prev_kmh - kmh), 1),
                    }
                )

            telemetry.append(
                {
                    "lap": cur_lap,
                    "section": cur_sec,
                    "kmh": kmh,
                    "wall_hit": bool(last_info["wall_hit"]),
                    "drifting": bool(last_info["drifting"]),
                    "boosting": bool(last_info["boosting"]),
                    "dual_boosting": bool(obs[18] > 0.5) if len(obs) > 18 else False,
                    "exceeding": bool(obs[17] > 0.5) if len(obs) > 17 else False,
                    "exceed_gauge": float(obs[16]) if len(obs) > 16 else 0.0,
                    "nitro": int(last_info["nitro"]),
                    "boost_gauge": float(last_info["boost_gauge"]),
                    "progress_m": float(last_info["progress_m"]),
                }
            )
            prev_kmh = kmh
            stacked = stacker.push(obs_norm.normalize(obs)[None, :])

    # Aggregate sector statistics across all laps
    dt_decision_s = 0.016 * action_repeat
    sector_stats: list[dict[str, Any]] = []
    by_sec: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in telemetry:
        by_sec[row["section"]].append(row)

    for sec in range(num_sections):
        rows = by_sec.get(sec, [])
        if not rows:
            sector_stats.append(
                {
                    "section": sec,
                    "steps": 0,
                    "total_sec": 0.0,
                    "avg_kmh": 0.0,
                    "min_kmh": 0.0,
                    "wall_hits": 0,
                    "boost_pct": 0.0,
                    "drift_pct": 0.0,
                    "nitro_waste_pct": 0.0,
                }
            )
            continue
        kmhs = [r["kmh"] for r in rows]
        n = len(rows)
        sector_stats.append(
            {
                "section": sec,
                "steps": n,
                "total_sec": round(n * dt_decision_s, 3),
                "avg_kmh": round(float(np.mean(kmhs)), 1),
                "min_kmh": round(float(np.min(kmhs)), 1),
                "wall_hits": sum(1 for r in rows if r["wall_hit"]),
                "boost_pct": round(100.0 * sum(1 for r in rows if r["boosting"]) / n, 1),
                "drift_pct": round(100.0 * sum(1 for r in rows if r["drifting"]) / n, 1),
                "nitro_waste_pct": round(
                    100.0 * sum(1 for r in rows if r["nitro"] >= 2 and not r["boosting"]) / n, 1
                ),
            }
        )

    # Anti-exploit check: all sections visited per lap, zero falls/rescues/teleports, valid progress
    missing_sections_by_lap: dict[int, list[int]] = {}
    for lap_idx in range(1, laps + 1):
        # Section 0 is start/finish; allow missing at most 0 sections on laps 1..laps
        expected = set(range(num_sections))
        missing = sorted(expected - visited_per_lap.get(lap_idx, set()))
        if missing:
            missing_sections_by_lap[lap_idx] = missing

    # Max legitimate distance per decision step (~360 km/h = 100 m/s -> 3.2 m per 32ms; allow 5.5m margin)
    teleport_limit = 5.5 * action_repeat
    expected_total_m = lap_length_m * laps
    anti_exploit_ok = (
        bool(last_info["finished"])
        and not bool(last_info["fell"])
        and not bool(last_info["rescued"])
        and not bool(last_info["stuck"])
        and len(missing_sections_by_lap) == 0
        and max_step_jump_m <= teleport_limit
        and float(last_info["progress_m"]) >= expected_total_m - 40.0
    )

    total_n = max(1, len(telemetry))
    kmh_all = [r["kmh"] for r in telemetry] or [0.0]
    summary = {
        "finished": bool(last_info["finished"]),
        "outcome": str(last_info["outcome"]),
        "race_ms": float(last_info["race_ms"]),
        "lap_time_sec": float(last_info["race_ms"] / 1000.0) if last_info["finished"] else None,
        "lap_splits_sec": [round(ms / 1000.0, 3) for ms in lap_split_ms],
        "progress_m": float(last_info["progress_m"]),
        "progress_pct": round(100.0 * min(1.0, float(last_info["progress_m"]) / max(1.0, expected_total_m)), 2),
        "wall_hits": len(wall_events),
        "mean_kmh": round(float(np.mean(kmh_all)), 2),
        "min_kmh_post_start": round(float(np.min(kmh_all[40:])) if len(kmh_all) > 40 else float(np.min(kmh_all)), 2),
        "max_kmh": round(float(np.max(kmh_all)), 2),
        "boost_uptime_pct": round(100.0 * sum(1 for r in telemetry if r["boosting"]) / total_n, 2),
        "dual_boost_pct": round(100.0 * sum(1 for r in telemetry if r["dual_boosting"]) / total_n, 2),
        "exceed_pct": round(100.0 * sum(1 for r in telemetry if r["exceeding"]) / total_n, 2),
        "drift_pct": round(100.0 * sum(1 for r in telemetry if r["drifting"]) / total_n, 2),
        "nitro_waste_pct": round(
            100.0 * sum(1 for r in telemetry if r["nitro"] >= 2 and not r["boosting"]) / total_n, 2
        ),
        "final_pos": [float(last_info["x"]), float(last_info["y"]), float(last_info["z"])],
        "ticks": len(action_masks),
        "max_step_jump_m": round(max_step_jump_m, 3),
        "missing_sections_by_lap": missing_sections_by_lap,
        "anti_exploit_ok": anti_exploit_ok,
        "sector_stats": sector_stats,
        "wall_events": wall_events,
        "action_masks": action_masks,
    }
    return summary


@torch.no_grad()
def run_20_episode_robustness_eval(
    policy: KartActorCritic,
    obs_norm: RunningObsNormalizer,
    device: torch.device,
    *,
    track_id: str,
    laps: int,
    kart_id: int,
    dual_boost: str,
    action_mode: str,
    action_repeat: int,
    frame_stack: int,
    num_episodes: int = 20,
    max_episode_steps: int = 5000,
) -> dict[str, Any]:
    """Run 20 official-start episodes (ep 0 deterministic + ep 1..19 policy-sampled) in parallel via VecKartEnv."""
    from env.vec_kart_env import VecKartEnv

    policy.eval()
    scale = 2.0 / max(1, action_repeat)
    cfg = RewardConfig(
        max_episode_steps=int(max_episode_steps * scale),
        stall_timeout_steps=int(160 * scale),
        reverse_timeout_steps=int(60 * scale),
        official_start_prob=1.0,
    )
    workers = 4
    epw = 5  # 4 x 5 = 20 parallel official-start runs in ~2 seconds!
    assert workers * epw == num_episodes

    finished_flags = [False] * num_episodes
    outcomes = ["running"] * num_episodes
    lap_times: list[float | None] = [None] * num_episodes
    progress_pcts = [0.0] * num_episodes
    wall_counts = [0] * num_episodes
    ep_returns = [0.0] * num_episodes
    done_mask = np.zeros(num_episodes, dtype=np.bool_)

    torch.manual_seed(2026)
    with VecKartEnv(
        track_id=track_id,
        num_workers=workers,
        envs_per_worker=epw,
        laps=laps,
        kart_id=kart_id,
        dual_boost=dual_boost,
        action_mode=action_mode,
        action_repeat=action_repeat,
        reward_config=cfg,
        seed=2026,
        eval_mode=True,
        record_official_actions=False,
    ) as vec:
        raw_obs = vec.reset()
        stacker = FrameStacker(num_episodes, vec.obs_dim, stack_size=frame_stack)
        stacked = stacker.reset_all(obs_norm.normalize(raw_obs))
        lstm_state = policy.init_lstm_state(num_episodes, device)
        done_t = torch.zeros(num_episodes, device=device)

        steps = 0
        while not np.all(done_mask) and steps < cfg.max_episode_steps + 5:
            x = torch.as_tensor(stacked, dtype=torch.float32, device=device)
            # Ep 0 deterministic, ep 1..19 stochastic sample from policy distribution
            act_stoch, _, _, _, lstm_state = policy.get_action_and_value(
                x, lstm_state=lstm_state, done=done_t, deterministic=False
            )
            act_det, _, _, _, _ = policy.get_action_and_value(
                x[:1], lstm_state=(lstm_state[0][:, :1], lstm_state[1][:, :1]) if lstm_state else None,
                done=done_t[:1], deterministic=True
            )
            act_np = act_stoch.cpu().numpy()
            act_np[0] = act_det[0].cpu().numpy()

            raw_next, _, term, trunc, completed = vec.step(act_np)
            for ep in completed:
                idx = ep["env_idx"]
                if not done_mask[idx]:
                    done_mask[idx] = True
                    finished_flags[idx] = bool(ep["finished"])
                    outcomes[idx] = str(ep["outcome"])
                    lap_times[idx] = ep["lap_time_sec"]
                    progress_pcts[idx] = float(ep["progress_ratio"] * 100.0)
                    wall_counts[idx] = int(ep["wall_hits"])
                    ep_returns[idx] = float(ep["episode_return"])

            norm_next = obs_norm.normalize(raw_next)
            stacked = stacker.push(norm_next)
            done_t = torch.as_tensor((term | trunc).astype(np.float32), device=device)
            steps += 1

    valid_laps = [t for t in lap_times if t is not None]
    comp_rate = sum(1 for f in finished_flags if f) / num_episodes
    return {
        "num_episodes": num_episodes,
        "finished_count": sum(1 for f in finished_flags if f),
        "completion_rate": round(comp_rate, 4),
        "mean_lap_sec": round(float(np.mean(valid_laps)), 3) if valid_laps else None,
        "best_sampled_lap_sec": round(float(np.min(valid_laps)), 3) if valid_laps else None,
        "worst_sampled_lap_sec": round(float(np.max(valid_laps)), 3) if valid_laps else None,
        "mean_progress_pct": round(float(np.mean(progress_pcts)), 2),
        "mean_wall_hits": round(float(np.mean(wall_counts)), 2),
        "mean_return": round(float(np.mean(ep_returns)), 2),
        "outcomes": outcomes,
    }


def verify_replay_determinism(replay_path: Path, expected_race_ms: float, expected_finished: bool, dual_boost: str) -> dict[str, Any]:
    """Re-simulate saved replay JSON from tick 0 on a fresh HeadlessKartSim and verify <= 10ms error."""
    payload = load_replay_json(replay_path)
    track_id = payload["race"]["trackId"]
    kart_id = int(payload["race"]["kart"]["itemId"])
    laps = int(payload["race"]["laps"])
    masks = ticks_to_action_masks(payload["ticks"])

    with HeadlessKartSim(track_id=track_id, laps=laps, kart_id=kart_id, dual_boost=dual_boost) as sim:
        sim.reset(track_id=track_id, seed=0, start_mode=0)
        info = sim.last_info
        for mask in masks:
            _, info, done = sim.step(mask, dt=0.016, repeat=1)
            if done:
                break

    diff_ms = abs(float(info["race_ms"]) - expected_race_ms)
    ok = (bool(info["finished"]) == expected_finished) and (diff_ms <= 10.0)
    return {
        "determinism_ok": ok,
        "replayed_finished": bool(info["finished"]),
        "replayed_race_ms": float(info["race_ms"]),
        "expected_race_ms": expected_race_ms,
        "diff_ms": round(diff_ms, 3),
    }


def identify_bottleneck_sections(sector_stats: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
    """Rank sectors by combined time-loss severity (low avg speed + wall hits + low min speed)."""
    scored = []
    for s in sector_stats:
        if s["steps"] == 0:
            continue
        # Time lost relative to a 260 km/h target cruising speed
        target_kmh = 260.0
        speed_deficit = max(0.0, target_kmh - s["avg_kmh"]) / target_kmh
        est_loss_s = s["total_sec"] * speed_deficit + 0.35 * s["wall_hits"]
        scored.append({**s, "est_loss_sec": round(est_loss_s, 3)})
    scored.sort(key=lambda r: r["est_loss_sec"], reverse=True)
    return scored[:top_k]


def write_analysis_markdown(
    out_path: Path,
    round_num: int,
    strategy_desc: str,
    det: dict[str, Any],
    rob20: dict[str, Any],
    det_verify: dict[str, Any],
    adopted: bool,
    adoption_reason: str,
    prev_best_sec: float | None,
) -> list[int]:
    """Generate comprehensive round_XXX/analysis.md and return top-2 bottleneck section IDs."""
    bottlenecks = identify_bottleneck_sections(det["sector_stats"], top_k=5)
    top2_secs = [b["section"] for b in bottlenecks[:2]]

    lap_str = f"{det['lap_time_sec']:.3f}s" if det["lap_time_sec"] is not None else "DNF"
    delta_str = (
        f"{prev_best_sec - det['lap_time_sec']:+.3f}s"
        if (prev_best_sec is not None and det["lap_time_sec"] is not None)
        else "-"
    )

    lines: list[str] = [
        f"# Round {round_num:03d} — 아이스 갈라진 빙산 (`ice_I01`) 주행 진단 리포트",
        "",
        f"- **적용 전략**: {strategy_desc}",
        f"- **채택 여부**: {'✅ 채택 (NEW BEST)' if adopted else '❌ 미채택 / 롤백'} ({adoption_reason})",
        "",
        "## 1. 핵심 성능 및 3중 검증 요약",
        "",
        "| 지표 | 결과 | 기준 / 비고 |",
        "| --- | --- | --- |",
        f"| 결정론적 완주 기록 (3랩) | **{lap_str}** (직전 최고 대비 `{delta_str}`) | 목표: `< 100.000s` |",
        f"| 랩별 스플릿 | `{det['lap_splits_sec']}` | 3랩 총 6,822.8 m |",
        f"| 20회 평가 완주율 | **{rob20['completion_rate'] * 100:.1f}%** ({rob20['finished_count']}/20) | 기준: `>= 95.0%` |",
        f"| 20회 평가 평균/최고 랩타임 | {rob20['mean_lap_sec']}s / {rob20['best_sampled_lap_sec']}s | 평균 진행률 {rob20['mean_progress_pct']}% |",
        f"| 평균 / 최저(출발후) / 최고 속도 | {det['mean_kmh']} / {det['min_kmh_post_start']} / {det['max_kmh']} km/h | - |",
        f"| 부스터 유지율 / 듀얼부스터 / 익시드 | **{det['boost_uptime_pct']}%** / {det['dual_boost_pct']}% / {det['exceed_pct']}% | 드리프트 {det['drift_pct']}% |",
        f"| 니트로 풀충전 미사용(낭비) 비율 | {det['nitro_waste_pct']}% | 2슬롯 보유 중 비부스터 구간 |",
        f"| 벽 충돌 횟수 (결정론 / 20회 평균) | {det['wall_hits']}회 / {rob20['mean_wall_hits']}회 | - |",
        f"| 검증 ① 정상 완주 & 안티-익스플로잇 | {'PASS' if det['anti_exploit_ok'] else 'FAIL'} | max_jump={det['max_step_jump_m']}m, 누락섹션={det['missing_sections_by_lap']} |",
        f"| 검증 ② 결정론 리플레이 재현성 | {'PASS' if det_verify['determinism_ok'] else 'FAIL'} | 오차 `{det_verify['diff_ms']} ms` (기준 `<= 10ms`) |",
        f"| 검증 ③ 완주율 회귀 방지 | {'PASS' if rob20['completion_rate'] >= 0.95 else 'FAIL'} | {rob20['completion_rate'] * 100:.1f}% |",
        "",
        "## 2. 시간 손실 상위 5개 병목 섹터 (Top Bottlenecks)",
        "",
        "| 순위 | 섹터 | 3랩 누적 소요(s) | 평균 속도(km/h) | 최저 속도(km/h) | 벽 충돌 | 부스터율(%) | 드리프트율(%) | 추정 손실(s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, b in enumerate(bottlenecks, start=1):
        lines.append(
            f"| {rank} | sec[{b['section']}] | {b['total_sec']} | {b['avg_kmh']} | {b['min_kmh']} | "
            f"{b['wall_hits']} | {b['boost_pct']} | {b['drift_pct']} | {b['est_loss_sec']} |"
        )

    lines.extend(
        [
            "",
            "## 3. 벽 충돌 발생 좌표 및 감속 손실 구간",
            "",
        ]
    )
    if not det["wall_events"]:
        lines.append("- 결정론 주행 중 벽 충돌 0회 (클린 주행 달성).")
    else:
        lines.extend(
            [
                "| 시간(s) | 랩 | 섹터 | 좌표 `(x, y, z)` | 충돌 전(km/h) | 충돌 후(km/h) | 감속 손실(km/h) |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for ev in sorted(det["wall_events"], key=lambda e: e["speed_loss"], reverse=True)[:15]:
            lines.append(
                f"| {ev['race_ms'] / 1000:.2f} | L{ev['lap']} | sec[{ev['section']}] | "
                f"`({ev['x']}, {ev['y']}, {ev['z']})` | {ev['pre_kmh']} | {ev['post_kmh']} | -{ev['speed_loss']} |"
            )

    lines.extend(
        [
            "",
            "## 4. 전체 32개 섹터별 상세 텔레메트리",
            "",
            "| 섹터 | 누적시간(s) | 평균(km/h) | 최저(km/h) | 벽충돌 | 부스터(%) | 드리프트(%) | 게이지낭비(%) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for s in det["sector_stats"]:
        if s["steps"] == 0:
            continue
        lines.append(
            f"| sec[{s['section']}] | {s['total_sec']} | {s['avg_kmh']} | {s['min_kmh']} | "
            f"{s['wall_hits']} | {s['boost_pct']} | {s['drift_pct']} | {s['nitro_waste_pct']} |"
        )

    lines.extend(
        [
            "",
            "## 5. 다음 라운드 타겟팅 진단",
            f"- 집중 개선 추천 섹터(Top 2): `{top2_secs}`",
            f"- 20회 평가 결과 분포: `{dict((o, rob20['outcomes'].count(o)) for o in set(rob20['outcomes']))}`",
        ]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return top2_secs


def evaluate_and_analyze_checkpoint(
    ckpt_path: Path,
    round_dir: Path,
    round_num: int,
    strategy_desc: str,
    prev_best_sec: float | None,
    device_str: str = "auto",
) -> dict[str, Any]:
    device = torch.device(
        "cuda" if (device_str == "auto" and torch.cuda.is_available()) or device_str == "cuda" else "cpu"
    )
    policy, obs_norm, cfg = load_policy_checkpoint(ckpt_path, device)
    track_id = str(cfg["track_id"])
    laps = int(cfg["laps"])
    kart_id = int(cfg["kart_id"])
    dual_boost = str(cfg.get("dual_boost", "auto"))
    action_mode = str(cfg["action_mode"])
    action_repeat = int(cfg["action_repeat"])
    frame_stack = int(cfg["frame_stack"])

    det = run_detailed_deterministic_episode(
        policy,
        obs_norm,
        device,
        track_id=track_id,
        laps=laps,
        kart_id=kart_id,
        dual_boost=dual_boost,
        action_mode=action_mode,
        action_repeat=action_repeat,
        frame_stack=frame_stack,
    )
    rob20 = run_20_episode_robustness_eval(
        policy,
        obs_norm,
        device,
        track_id=track_id,
        laps=laps,
        kart_id=kart_id,
        dual_boost=dual_boost,
        action_mode=action_mode,
        action_repeat=action_repeat,
        frame_stack=frame_stack,
        num_episodes=20,
    )

    replay_path = round_dir / "replay.json"
    replay_payload = build_replay_payload(
        track_id=track_id,
        kart_id=kart_id,
        laps=laps,
        action_masks=det["action_masks"],
        race_ms=det["race_ms"],
        action_repeat=action_repeat,
        dual_boost_auto=(dual_boost == "auto"),
        finished=det["finished"],
        extra_meta={
            "round": round_num,
            "strategy": strategy_desc,
            "final_pos": det["final_pos"],
            "wall_hits": det["wall_hits"],
            "completion_rate_20": rob20["completion_rate"],
        },
    )
    save_replay_json(replay_path, replay_payload)

    det_verify = verify_replay_determinism(
        replay_path,
        expected_race_ms=det["race_ms"],
        expected_finished=det["finished"],
        dual_boost=dual_boost,
    )

    # Return full bundle without huge action_masks in JSON summary
    det_clean = {k: v for k, v in det.items() if k != "action_masks"}
    return {
        "det": det_clean,
        "rob20": rob20,
        "det_verify": det_verify,
        "replay_path": str(replay_path),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Analyze a checkpoint on ice_I01 (20 episodes + sector diagnostics)")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--round-dir", required=True)
    p.add_argument("--round-num", type=int, default=1)
    p.add_argument("--strategy", default="eval")
    p.add_argument("--prev-best", type=float, default=None)
    args = p.parse_args()

    rdir = Path(args.round_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    res = evaluate_and_analyze_checkpoint(
        Path(args.checkpoint),
        rdir,
        args.round_num,
        args.strategy,
        args.prev_best,
    )
    top2 = write_analysis_markdown(
        rdir / "analysis.md",
        args.round_num,
        args.strategy,
        res["det"],
        res["rob20"],
        res["det_verify"],
        adopted=False,
        adoption_reason="standalone eval",
        prev_best_sec=args.prev_best,
    )
    res["top2_bottleneck_sections"] = top2
    (rdir / "eval_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({
        "lap_time_sec": res["det"]["lap_time_sec"],
        "completion_rate": res["rob20"]["completion_rate"],
        "anti_exploit_ok": res["det"]["anti_exploit_ok"],
        "determinism_ok": res["det_verify"]["determinism_ok"],
        "top2_bottleneck_sections": top2,
    }, indent=2))


if __name__ == "__main__":
    main()
