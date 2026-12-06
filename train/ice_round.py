"""Structured single-round PPO runner for the Ice Cracked Iceberg (ice_I01) convergence campaign.

Manages:
  - Per-round artifacts in runs/cracked_iceberg/round_XXX/
  - Persistent campaign state in runs/cracked_iceberg/state.json
  - Cumulative leaderboard in runs/cracked_iceberg/leaderboard.csv
  - Strict 3-gate anti-exploit/determinism/completion-rate adoption & rollback
  - Best model/replay updates at checkpoints/best_cracked_iceberg.pt & replays/best_cracked_iceberg.json
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml

from env.kart_env import RewardConfig, load_reward_config
from env.vec_kart_env import VecKartEnv
from eval.analyze_ice import (
    evaluate_and_analyze_checkpoint,
    write_analysis_markdown,
)
from train.policy import FrameStacker, KartActorCritic, RunningObsNormalizer
from train.train_ppo import (
    evaluate_deterministic_official,
    plot_training_curves,
    save_checkpoint,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CAMPAIGN_DIR = REPO_ROOT / "runs" / "cracked_iceberg"
STATE_PATH = CAMPAIGN_DIR / "state.json"
LEADERBOARD_PATH = CAMPAIGN_DIR / "leaderboard.csv"
BEST_CKPT_PATH = REPO_ROOT / "checkpoints" / "best_cracked_iceberg.pt"
BEST_REPLAY_PATH = REPO_ROOT / "replays" / "best_cracked_iceberg.json"

STAGE1_LAP_GATE_SEC = 100.0
MIN_COMPLETION_RATE = 0.95
STAGE2_MIN_DELTA_SEC = 0.05
STAGE2_PATIENCE = 5


def load_campaign_state() -> dict[str, Any]:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {
        "track_id": "ice_I01",
        "laps": 3,
        "kart_id": 1587,
        "dual_boost": "auto",
        "stage": 1,
        "best_lap_sec": None,
        "best_completion_rate": 0.0,
        "best_round": None,
        "stage1_passed_round": None,
        "no_improve_rounds": 0,
        "last_round": 0,
        "last_top2_sections": [],
        "converged": False,
    }


def save_campaign_state(state: dict[str, Any]) -> None:
    CAMPAIGN_DIR.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def append_leaderboard(row: dict[str, Any]) -> None:
    CAMPAIGN_DIR.mkdir(parents=True, exist_ok=True)
    write_header = not LEADERBOARD_PATH.exists()
    fieldnames = [
        "round",
        "stage",
        "strategy",
        "total_steps",
        "elapsed_sec",
        "sps",
        "completion_rate_20",
        "det_lap_sec",
        "delta_sec",
        "best_lap_sec",
        "wall_hits",
        "boost_uptime_pct",
        "anti_exploit_ok",
        "determinism_ok",
        "adopted",
        "no_improve_rounds",
        "reason",
    ]
    with LEADERBOARD_PATH.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        w.writerow(row)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run one campaign round on ice_I01 (Ice Cracked Iceberg)")
    p.add_argument("--round-num", type=int, default=0, help="Explicit round number (0 = auto next)")
    p.add_argument("--strategy", required=True, help="Human-readable strategy description for this round")
    p.add_argument("--track", default="ice_I01")
    p.add_argument("--laps", type=int, default=3)
    p.add_argument("--kart-id", type=int, default=1587)
    p.add_argument("--dual-boost", choices=["auto", "keys"], default="auto")
    p.add_argument("--action-mode", choices=["discrete", "multibinary", "multidiscrete"], default="discrete")
    p.add_argument("--action-repeat", type=int, default=2)
    p.add_argument("--frame-stack", type=int, default=2)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--use-lstm", action="store_true")

    p.add_argument("--reward-config", required=True, help="YAML path for reward shaping")
    p.add_argument("--focus-sections", default="", help="Comma-separated section IDs for targeted respawn")
    p.add_argument("--focus-section-prob", type=float, default=-1.0)
    p.add_argument("--time-penalty", type=float, default=None)
    p.add_argument("--wall-hit-penalty", type=float, default=None)
    p.add_argument("--official-start-prob", type=float, default=None)

    p.add_argument("--resume", default="auto", help="'auto' (use best_cracked_iceberg.pt if exists), 'none', or path")
    p.add_argument("--num-workers", type=int, default=10)
    p.add_argument("--envs-per-worker", type=int, default=8)
    p.add_argument("--num-steps", type=int, default=256)
    p.add_argument("--total-timesteps", type=int, default=4_000_000)

    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-end-ratio", type=float, default=0.15)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.012)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--max-kl", type=float, default=0.03)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--eval-interval", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    state = load_campaign_state()
    round_num = args.round_num if args.round_num > 0 else int(state["last_round"]) + 1
    round_dir = CAMPAIGN_DIR / f"round_{round_num:03d}"
    round_dir.mkdir(parents=True, exist_ok=True)

    # Load and override reward config
    reward_cfg: RewardConfig = load_reward_config(args.reward_config)
    if args.focus_sections.strip():
        reward_cfg.focus_sections = [int(x) for x in args.focus_sections.split(",") if x.strip()]
    if args.focus_section_prob >= 0.0:
        reward_cfg.focus_section_prob = float(args.focus_section_prob)
    if args.time_penalty is not None:
        reward_cfg.time_penalty = float(args.time_penalty)
    if args.wall_hit_penalty is not None:
        reward_cfg.wall_hit_penalty = float(args.wall_hit_penalty)
    if args.official_start_prob is not None:
        reward_cfg.official_start_prob = float(args.official_start_prob)

    # Persist exact round config.yaml (and a temp yaml for eval helper)
    round_reward_yaml = round_dir / "reward.yaml"
    round_reward_yaml.write_text(yaml.safe_dump(asdict(reward_cfg), sort_keys=False), encoding="utf-8")

    resume_path = ""
    if args.resume == "auto":
        if BEST_CKPT_PATH.exists():
            resume_path = str(BEST_CKPT_PATH)
    elif args.resume != "none":
        resume_path = args.resume

    full_cfg = {
        "round": round_num,
        "campaign_stage_at_start": state["stage"],
        "strategy": args.strategy,
        "resume": resume_path or None,
        "hyperparams": {
            "track": args.track,
            "laps": args.laps,
            "kart_id": args.kart_id,
            "dual_boost": args.dual_boost,
            "action_mode": args.action_mode,
            "action_repeat": args.action_repeat,
            "frame_stack": args.frame_stack,
            "hidden_dim": args.hidden_dim,
            "use_lstm": args.use_lstm,
            "num_workers": args.num_workers,
            "envs_per_worker": args.envs_per_worker,
            "num_steps": args.num_steps,
            "total_timesteps": args.total_timesteps,
            "lr": args.lr,
            "lr_end_ratio": args.lr_end_ratio,
            "gamma": args.gamma,
            "gae_lambda": args.gae_lambda,
            "clip_coef": args.clip_coef,
            "ent_coef": args.ent_coef,
            "vf_coef": args.vf_coef,
            "update_epochs": args.update_epochs,
            "num_minibatches": args.num_minibatches,
            "seed": args.seed,
        },
        "reward": asdict(reward_cfg),
    }
    (round_dir / "config.yaml").write_text(yaml.safe_dump(full_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu"
    )
    num_envs = args.num_workers * args.envs_per_worker
    batch_size = num_envs * args.num_steps
    minibatch_size = max(1, batch_size // args.num_minibatches)
    num_updates = max(1, args.total_timesteps // batch_size)

    print(
        f"=== Round {round_num:03d} (Stage {state['stage']}) | {args.strategy} ===\n"
        f"  track={args.track} laps={args.laps} kart={args.kart_id} dual_boost={args.dual_boost}\n"
        f"  num_envs={num_envs} batch={batch_size} updates={num_updates} total_steps={num_updates * batch_size:,}\n"
        f"  lr={args.lr} ent={args.ent_coef} clip={args.clip_coef} gae={args.gae_lambda} resume={resume_path or 'scratch'}\n"
        f"  focus_sections={reward_cfg.focus_sections} focus_prob={reward_cfg.focus_section_prob} official_prob={reward_cfg.official_start_prob}",
        flush=True,
    )

    csv_path = round_dir / "metrics.csv"
    csv_file = csv_path.open("w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(
        [
            "update", "global_step", "elapsed_sec", "sps", "episode_return",
            "progress_pct", "completion_rate", "wall_hits", "lap_time_sec",
            "best_lap_sec", "eval_progress_pct", "eval_lap_sec", "pg_loss", "v_loss", "entropy",
        ]
    )

    vec_env = VecKartEnv(
        track_id=args.track,
        num_workers=args.num_workers,
        envs_per_worker=args.envs_per_worker,
        laps=args.laps,
        kart_id=args.kart_id,
        dual_boost=args.dual_boost,
        action_mode=args.action_mode,
        action_repeat=args.action_repeat,
        reward_config=reward_cfg,
        seed=args.seed,
        record_official_actions=False,
    )

    obs_norm = RunningObsNormalizer(vec_env.obs_dim)
    stacker = FrameStacker(num_envs, vec_env.obs_dim, stack_size=args.frame_stack)
    policy = KartActorCritic(
        obs_dim=stacker.out_dim,
        num_actions=vec_env.num_actions,
        action_mode=args.action_mode,
        hidden_dim=args.hidden_dim,
        use_lstm=args.use_lstm,
    ).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)

    if resume_path:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["model_state_dict"])
        obs_norm.load_state_dict(ckpt["obs_norm"])
        print(f"  Loaded warm-start weights & obs_norm from {resume_path}", flush=True)

    obs_buf = torch.zeros((args.num_steps, num_envs, stacker.out_dim), dtype=torch.float32, device=device)
    if args.action_mode == "discrete":
        act_buf = torch.zeros((args.num_steps, num_envs), dtype=torch.long, device=device)
    elif args.action_mode == "multidiscrete":
        act_buf = torch.zeros((args.num_steps, num_envs, 5), dtype=torch.long, device=device)
    else:
        act_buf = torch.zeros((args.num_steps, num_envs, vec_env.num_actions), dtype=torch.float32, device=device)
    logp_buf = torch.zeros((args.num_steps, num_envs), dtype=torch.float32, device=device)
    rew_buf = torch.zeros((args.num_steps, num_envs), dtype=torch.float32, device=device)
    done_buf = torch.zeros((args.num_steps, num_envs), dtype=torch.float32, device=device)
    val_buf = torch.zeros((args.num_steps, num_envs), dtype=torch.float32, device=device)

    raw_obs = vec_env.reset()
    if not resume_path:
        obs_norm.update(raw_obs)
    next_obs_np = stacker.reset_all(obs_norm.normalize(raw_obs))
    next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
    next_done = torch.zeros(num_envs, dtype=torch.float32, device=device)
    lstm_state = policy.init_lstm_state(num_envs, device)

    recent_returns: deque[float] = deque(maxlen=100)
    recent_progress: deque[float] = deque(maxlen=100)
    recent_finishes: deque[float] = deque(maxlen=100)
    recent_walls: deque[float] = deque(maxlen=100)
    recent_laps: deque[float] = deque(maxlen=50)

    round_best_ckpt = round_dir / "round_best.pt"
    round_final_ckpt = round_dir / "round_final.pt"
    round_best_eval_lap = float("inf")
    round_best_eval_prog = -1.0
    global_step = 0
    t_start = time.perf_counter()

    # Freeze obs_norm during Stage 2 fine-tuning so value/policy feature scale doesn't drift
    update_obs_norm = state["stage"] == 1 and not bool(resume_path)

    try:
        for update in range(1, num_updates + 1):
            frac = 1.0 - (update - 1.0) / max(1, num_updates)
            optimizer.param_groups[0]["lr"] = args.lr * max(args.lr_end_ratio, frac)

            for step in range(args.num_steps):
                global_step += num_envs
                obs_buf[step] = next_obs
                done_buf[step] = next_done
                with torch.no_grad():
                    action, logp, _, value, lstm_state = policy.get_action_and_value(
                        next_obs, lstm_state=lstm_state, done=next_done
                    )
                val_buf[step] = value
                act_buf[step] = action
                logp_buf[step] = logp

                raw_next, rewards_np, term_np, trunc_np, completed = vec_env.step(action.cpu().numpy())
                if update_obs_norm:
                    obs_norm.update(raw_next)
                norm_next = obs_norm.normalize(raw_next)
                done_any = term_np | trunc_np
                if np.any(done_any):
                    stacker.push(norm_next)
                    next_obs_np = stacker.reset_mask(norm_next, done_any)
                else:
                    next_obs_np = stacker.push(norm_next)

                next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
                next_done = torch.as_tensor(done_any.astype(np.float32), device=device)
                trunc_only = trunc_np & (~term_np)
                if np.any(trunc_only):
                    trunc_mask = torch.as_tensor(trunc_only.astype(np.float32), device=device)
                    rew_buf[step] = (
                        torch.as_tensor(rewards_np, dtype=torch.float32, device=device)
                        + args.gamma * value * trunc_mask
                    )
                else:
                    rew_buf[step] = torch.as_tensor(rewards_np, dtype=torch.float32, device=device)

                for ep in completed:
                    recent_returns.append(ep["episode_return"])
                    recent_progress.append(ep["progress_ratio"] * 100.0)
                    recent_finishes.append(1.0 if ep["finished"] else 0.0)
                    recent_walls.append(float(ep["wall_hits"]))
                    if ep["finished"] and ep["lap_time_sec"] is not None:
                        recent_laps.append(ep["lap_time_sec"])

            with torch.no_grad():
                next_value = policy.get_value(next_obs, lstm_state=lstm_state, done=next_done)
                advantages = torch.zeros_like(rew_buf)
                lastgaelam = torch.zeros(num_envs, dtype=torch.float32, device=device)
                for t in reversed(range(args.num_steps)):
                    if t == args.num_steps - 1:
                        nextnonterminal = 1.0 - next_done
                        nextvalues = next_value
                    else:
                        nextnonterminal = 1.0 - done_buf[t + 1]
                        nextvalues = val_buf[t + 1]
                    delta = rew_buf[t] + args.gamma * nextvalues * nextnonterminal - val_buf[t]
                    lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                    advantages[t] = lastgaelam
                returns = advantages + val_buf

            b_obs = obs_buf.reshape((-1, stacker.out_dim))
            b_logp = logp_buf.reshape(-1)
            if args.action_mode == "discrete":
                b_act = act_buf.reshape(-1)
            elif args.action_mode == "multidiscrete":
                b_act = act_buf.reshape(-1, 5)
            else:
                b_act = act_buf.reshape(-1, vec_env.num_actions)
            b_adv = advantages.reshape(-1)
            b_ret = returns.reshape(-1)
            b_val = val_buf.reshape(-1)

            pg_losses, v_losses, entropies = [], [], []
            inds = np.arange(batch_size)
            kl_exceeded = False
            for _ in range(args.update_epochs):
                np.random.shuffle(inds)
                for start in range(0, batch_size, minibatch_size):
                    mb_idx = inds[start : start + minibatch_size]
                    _, newlogp, entropy, newval, _ = policy.get_action_and_value(
                        b_obs[mb_idx], action=b_act[mb_idx]
                    )
                    logratio = newlogp - b_logp[mb_idx]
                    ratio = logratio.exp()
                    with torch.no_grad():
                        approx_kl = float(((ratio - 1.0) - logratio).mean().item())
                    if args.max_kl > 0.0 and approx_kl > args.max_kl:
                        kl_exceeded = True
                        break
                    mb_adv = b_adv[mb_idx]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                    pg_loss = torch.max(
                        -mb_adv * ratio,
                        -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef),
                    ).mean()
                    v_loss_unclipped = (newval - b_ret[mb_idx]) ** 2
                    v_clipped = b_val[mb_idx] + torch.clamp(
                        newval - b_val[mb_idx], -args.clip_coef, args.clip_coef
                    )
                    v_loss = 0.5 * torch.max(v_loss_unclipped, (v_clipped - b_ret[mb_idx]) ** 2).mean()
                    ent_loss = entropy.mean()
                    loss = pg_loss - args.ent_coef * ent_loss + args.vf_coef * v_loss
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
                    optimizer.step()
                    pg_losses.append(pg_loss.item())
                    v_losses.append(v_loss.item())
                    entropies.append(ent_loss.item())
                if kl_exceeded:
                    break

            elapsed = time.perf_counter() - t_start
            sps = global_step / max(1e-6, elapsed)
            mean_ret = float(np.mean(recent_returns)) if recent_returns else 0.0
            mean_prog = float(np.mean(recent_progress)) if recent_progress else 0.0
            comp_rate = float(np.mean(recent_finishes)) if recent_finishes else 0.0
            mean_walls = float(np.mean(recent_walls)) if recent_walls else 0.0
            mean_lap = float(np.mean(recent_laps)) if recent_laps else float("nan")

            eval_prog = float("nan")
            eval_lap = float("nan")
            if update % args.eval_interval == 0 or update == num_updates:
                ev = evaluate_deterministic_official(
                    policy=policy,
                    obs_norm=obs_norm,
                    device=device,
                    track_id=args.track,
                    laps=args.laps,
                    kart_id=args.kart_id,
                    dual_boost=args.dual_boost,
                    action_mode=args.action_mode,
                    action_repeat=args.action_repeat,
                    frame_stack=args.frame_stack,
                    reward_cfg_path=str(round_reward_yaml),
                )
                eval_prog = ev["progress_ratio"] * 100.0
                if ev["finished"] and ev["lap_time_sec"] is not None:
                    eval_lap = ev["lap_time_sec"]
                    if eval_lap < round_best_eval_lap:
                        round_best_eval_lap = eval_lap
                        save_checkpoint(
                            round_best_ckpt,
                            policy,
                            obs_norm,
                            args,
                            {"round": round_num, "global_step": global_step, "eval_lap_sec": eval_lap},
                        )
                        print(f"    [round_best] update={update} eval_lap={eval_lap:.3f}s walls={ev['wall_hits']}", flush=True)
                elif round_best_eval_lap == float("inf") and eval_prog > round_best_eval_prog:
                    round_best_eval_prog = eval_prog
                    save_checkpoint(
                        round_best_ckpt,
                        policy,
                        obs_norm,
                        args,
                        {"round": round_num, "global_step": global_step, "eval_progress_pct": eval_prog},
                    )

            csv_writer.writerow(
                [
                    update, global_step, f"{elapsed:.2f}", f"{sps:.1f}", f"{mean_ret:.3f}",
                    f"{mean_prog:.2f}", f"{comp_rate:.4f}", f"{mean_walls:.2f}",
                    "" if not np.isfinite(mean_lap) else f"{mean_lap:.3f}",
                    "" if round_best_eval_lap == float("inf") else f"{round_best_eval_lap:.3f}",
                    "" if not np.isfinite(eval_prog) else f"{eval_prog:.2f}",
                    "" if not np.isfinite(eval_lap) else f"{eval_lap:.3f}",
                    f"{float(np.mean(pg_losses)):.5f}", f"{float(np.mean(v_losses)):.5f}", f"{float(np.mean(entropies)):.4f}",
                ]
            )
            csv_file.flush()

            if update == 1 or update % 10 == 0 or update == num_updates:
                lap_s = f"{round_best_eval_lap:.3f}s" if round_best_eval_lap < float("inf") else "-"
                ev_s = (
                    f" eval={eval_lap:.3f}s"
                    if np.isfinite(eval_lap)
                    else (f" eval_prog={eval_prog:.1f}%" if np.isfinite(eval_prog) else "")
                )
                print(
                    f"  upd {update:4d}/{num_updates} | step {global_step:9,d} | SPS {sps:6,.0f} | "
                    f"ret {mean_ret:7.1f} | prog {mean_prog:5.1f}% | comp {comp_rate * 100:5.1f}% | "
                    f"walls {mean_walls:4.1f} | rnd_best {lap_s} | ent {float(np.mean(entropies)):.2f}{ev_s}",
                    flush=True,
                )

        save_checkpoint(
            round_final_ckpt,
            policy,
            obs_norm,
            args,
            {"round": round_num, "global_step": global_step},
        )
    finally:
        total_elapsed = time.perf_counter() - t_start
        vec_env.close()
        csv_file.close()
        plot_training_curves(csv_path, round_dir / "training_curve.png")

    # Select candidate checkpoint: evaluate round_best (if exists) and round_final, pick stronger verified
    candidates = []
    if round_best_ckpt.exists():
        candidates.append(("round_best", round_best_ckpt))
    candidates.append(("round_final", round_final_ckpt))

    best_eval_bundle = None
    best_cand_path = round_final_ckpt
    best_cand_score = (-1, -1.0, float("-inf"))  # (verified_ok, comp_rate, -lap_time or progress)

    for label, cpath in candidates:
        sub_dir = round_dir / f"eval_{label}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        res = evaluate_and_analyze_checkpoint(
            cpath, sub_dir, round_num, f"{args.strategy} [{label}]", state["best_lap_sec"], args.device
        )
        det = res["det"]
        rob20 = res["rob20"]
        ver = res["det_verify"]
        verified_ok = int(det["anti_exploit_ok"] and ver["determinism_ok"])
        comp = float(rob20["completion_rate"])
        perf = -det["lap_time_sec"] if det["lap_time_sec"] is not None else (det["progress_pct"] - 10000.0)
        # Prioritize passing 95% completion when in Stage 2 or when both finish
        gate_ok = int(verified_ok and comp >= MIN_COMPLETION_RATE)
        score = (gate_ok, verified_ok, comp if gate_ok == 0 else 1.0, perf)
        print(
            f"  [Eval {label}] lap={det['lap_time_sec']}s | comp20={comp*100:.1f}% | "
            f"anti_exploit={det['anti_exploit_ok']} | det_diff={ver['diff_ms']}ms | walls={det['wall_hits']}",
            flush=True,
        )
        if best_eval_bundle is None or score > best_cand_score:
            best_cand_score = score
            best_eval_bundle = res
            best_cand_path = cpath

    assert best_eval_bundle is not None
    shutil.copy2(best_eval_bundle["replay_path"], round_dir / "replay.json")
    det = best_eval_bundle["det"]
    rob20 = best_eval_bundle["rob20"]
    ver = best_eval_bundle["det_verify"]

    # Strict 3-gate adoption & Stage 1 -> Stage 2 state transition
    prev_best_sec = state["best_lap_sec"]
    det_lap = det["lap_time_sec"]
    comp20 = float(rob20["completion_rate"])
    all_3_gates = bool(det["anti_exploit_ok"] and ver["determinism_ok"] and comp20 >= MIN_COMPLETION_RATE)

    adopted = False
    reason = ""

    if state["stage"] == 1:
        # Check if Stage 1 Minimum Gate is now passed!
        if all_3_gates and det_lap is not None and det_lap < STAGE1_LAP_GATE_SEC:
            adopted = True
            state["stage"] = 2
            state["stage1_passed_round"] = round_num
            state["best_lap_sec"] = det_lap
            state["best_completion_rate"] = comp20
            state["best_round"] = round_num
            state["no_improve_rounds"] = 0
            reason = f"PASSED STAGE 1 GATE ({det_lap:.3f}s < 100.00s, comp={comp20*100:.1f}%) -> Enter Stage 2"
        else:
            # In Stage 1, adopt as warm-start best if it improves verified finish/completion/progress
            if det["anti_exploit_ok"] and ver["determinism_ok"] and det_lap is not None:
                if prev_best_sec is None or (comp20 >= state["best_completion_rate"] - 0.05 and det_lap < prev_best_sec):
                    adopted = True
                    state["best_lap_sec"] = det_lap
                    state["best_completion_rate"] = comp20
                    state["best_round"] = round_num
                    reason = f"Stage 1 progress: {det_lap:.3f}s, comp={comp20*100:.1f}%"
                elif comp20 > state["best_completion_rate"] + 0.05:
                    adopted = True
                    state["best_lap_sec"] = det_lap
                    state["best_completion_rate"] = comp20
                    state["best_round"] = round_num
                    reason = f"Stage 1 stability gain: comp {comp20*100:.1f}%, lap {det_lap:.3f}s"
                else:
                    reason = f"Stage 1 rollback (no gain: lap={det_lap:.3f}s, comp={comp20*100:.1f}%)"
            elif prev_best_sec is None:
                # No finish yet: keep best progress model for warm-start
                adopted = True
                state["best_completion_rate"] = comp20
                state["best_round"] = round_num
                reason = f"Stage 1 bootstrap (progress={det['progress_pct']}%, comp={comp20*100:.1f}%)"
            else:
                reason = f"Stage 1 rollback (DNF or verification failed: progress={det['progress_pct']}%, comp={comp20*100:.1f}%)"
    else:
        # Stage 2 Fine-Tuning & Early Stopping
        assert prev_best_sec is not None
        if not all_3_gates or det_lap is None:
            state["no_improve_rounds"] += 1
            reason = (
                f"Stage 2 rollback (gate fail: comp={comp20*100:.1f}%, "
                f"anti_exploit={det['anti_exploit_ok']}, det={ver['determinism_ok']}); "
                f"no_improve={state['no_improve_rounds']}/{STAGE2_PATIENCE}"
            )
        else:
            improvement = prev_best_sec - det_lap
            if improvement >= STAGE2_MIN_DELTA_SEC:
                adopted = True
                state["best_lap_sec"] = det_lap
                state["best_completion_rate"] = comp20
                state["best_round"] = round_num
                state["no_improve_rounds"] = 0
                reason = f"Stage 2 NEW BEST: -{improvement:.3f}s (>= 0.05s) -> {det_lap:.3f}s (no_improve reset to 0)"
            elif improvement >= 0.02:
                # Tiny gain below 0.05s patience reset threshold: save improved checkpoint but increment plateau counter
                adopted = True
                state["best_lap_sec"] = det_lap
                state["best_completion_rate"] = comp20
                state["best_round"] = round_num
                state["no_improve_rounds"] += 1
                reason = (
                    f"Stage 2 minor gain -{improvement:.3f}s (< 0.05s min_delta) -> {det_lap:.3f}s; "
                    f"no_improve={state['no_improve_rounds']}/{STAGE2_PATIENCE}"
                )
            else:
                state["no_improve_rounds"] += 1
                reason = (
                    f"Stage 2 rollback (delta={improvement:+.3f}s < 0.05s); "
                    f"no_improve={state['no_improve_rounds']}/{STAGE2_PATIENCE}"
                )

        if state["no_improve_rounds"] >= STAGE2_PATIENCE:
            state["converged"] = True

    if adopted:
        BEST_CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
        BEST_REPLAY_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_cand_path, BEST_CKPT_PATH)
        shutil.copy2(round_dir / "replay.json", BEST_REPLAY_PATH)

    top2 = write_analysis_markdown(
        round_dir / "analysis.md",
        round_num,
        args.strategy,
        det,
        rob20,
        ver,
        adopted=adopted,
        adoption_reason=reason,
        prev_best_sec=prev_best_sec,
    )
    state["last_round"] = round_num
    state["last_top2_sections"] = top2
    save_campaign_state(state)

    best_eval_bundle["top2_bottleneck_sections"] = top2
    best_eval_bundle["adopted"] = adopted
    best_eval_bundle["reason"] = reason
    (round_dir / "eval_summary.json").write_text(json.dumps(best_eval_bundle, indent=2), encoding="utf-8")

    delta_val = (
        f"{prev_best_sec - det_lap:+.3f}"
        if (prev_best_sec is not None and det_lap is not None)
        else ""
    )
    append_leaderboard(
        {
            "round": round_num,
            "stage": state["stage"],
            "strategy": args.strategy,
            "total_steps": global_step,
            "elapsed_sec": f"{total_elapsed:.1f}",
            "sps": f"{global_step / max(1e-6, total_elapsed):.0f}",
            "completion_rate_20": f"{comp20 * 100:.1f}%",
            "det_lap_sec": "" if det_lap is None else f"{det_lap:.3f}",
            "delta_sec": delta_val,
            "best_lap_sec": "" if state["best_lap_sec"] is None else f"{state['best_lap_sec']:.3f}",
            "wall_hits": det["wall_hits"],
            "boost_uptime_pct": f"{det['boost_uptime_pct']:.1f}%",
            "anti_exploit_ok": det["anti_exploit_ok"],
            "determinism_ok": ver["determinism_ok"],
            "adopted": adopted,
            "no_improve_rounds": state["no_improve_rounds"],
            "reason": reason,
        }
    )

    print(
        f"\n=== Round {round_num:03d} Summary ===\n"
        f"  Status    : {reason}\n"
        f"  Det Lap   : {det_lap}s | 20-ep Comp: {comp20*100:.1f}% | Boost: {det['boost_uptime_pct']}% | Walls: {det['wall_hits']}\n"
        f"  Top2 Loss : sections {top2}\n"
        f"  Campaign  : stage={state['stage']} | best_lap={state['best_lap_sec']}s | no_improve={state['no_improve_rounds']}/{STAGE2_PATIENCE} | converged={state['converged']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
