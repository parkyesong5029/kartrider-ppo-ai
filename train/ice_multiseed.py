"""Stage 2 (ni=4) multi-seed short fine-tuning local-minima escape runner for Ice Cracked Iceberg (ice_I01).

Trains multiple independent seeds from checkpoints/best_cracked_iceberg.pt, runs full 3-gate
verification on every seed's best candidate, selects the strongest verified candidate across all
seeds, and applies the exact Stage 2 adoption / early-stopping update for a single round.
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
from eval.analyze_ice import evaluate_and_analyze_checkpoint, write_analysis_markdown
from train.ice_round import (
    BEST_CKPT_PATH,
    BEST_REPLAY_PATH,
    CAMPAIGN_DIR as RUNS_ROOT,
    MIN_COMPLETION_RATE,
    STAGE2_MIN_DELTA_SEC,
    STAGE2_PATIENCE,
    append_leaderboard,
    load_campaign_state,
    save_campaign_state,
)
from train.policy import FrameStacker, KartActorCritic, RunningObsNormalizer
from train.train_ppo import (
    evaluate_deterministic_official,
    plot_training_curves,
    save_checkpoint,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-seed short fine-tuning local-minima escape round")
    p.add_argument("--round-num", type=int, required=True)
    p.add_argument("--strategy", type=str, required=True)
    p.add_argument("--seeds", type=str, default="201,202,203")
    p.add_argument("--steps-per-seed", type=int, default=15_000_000)
    p.add_argument("--track", type=str, default="ice_I01")
    p.add_argument("--laps", type=int, default=3)
    p.add_argument("--kart-id", type=int, default=1587)
    p.add_argument("--dual-boost", type=str, default="auto")
    p.add_argument("--action-mode", type=str, default="multidiscrete")
    p.add_argument("--action-repeat", type=int, default=1)
    p.add_argument("--reward-config", type=str, default="configs/ice_stage1_v2_62hz.yaml")
    p.add_argument("--time-penalty", type=float, default=-0.082)
    p.add_argument("--official-start-prob", type=float, default=0.80)
    p.add_argument("--num-workers", type=int, default=12)
    p.add_argument("--envs-per-worker", type=int, default=12)
    p.add_argument("--num-steps", type=int, default=384)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--hidden-dim", type=int, default=384)
    p.add_argument("--frame-stack", type=int, default=1)
    p.add_argument("--use-lstm", action="store_true")
    p.add_argument("--gamma", type=float, default=0.9985)
    p.add_argument("--gae-lambda", type=float, default=0.975)
    p.add_argument("--lr", type=float, default=6.5e-5)
    p.add_argument("--lr-end-ratio", type=float, default=0.08)
    p.add_argument("--ent-coef", type=float, default=3.0e-5)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--clip-coef", type=float, default=0.14)
    p.add_argument("--max-kl", type=float, default=0.025)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--eval-interval", type=int, default=12)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def train_single_seed(
    args: argparse.Namespace,
    seed: int,
    seed_dir: Path,
    reward_cfg: RewardConfig,
    round_reward_yaml: Path,
    resume_path: Path,
    device: torch.device,
) -> dict[str, Any]:
    seed_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    num_envs = args.num_workers * args.envs_per_worker
    batch_size = num_envs * args.num_steps
    minibatch_size = batch_size // args.num_minibatches
    num_updates = max(1, args.steps_per_seed // batch_size)

    round_best_ckpt = seed_dir / "round_best.pt"
    round_final_ckpt = seed_dir / "round_final.pt"
    csv_path = seed_dir / "metrics.csv"

    expected_header = [
        "update", "global_step", "elapsed_sec", "sps", "episode_return",
        "progress_pct", "completion_rate", "wall_hits", "lap_time_sec",
        "best_lap_sec", "eval_progress_pct", "eval_lap_sec",
        "pg_loss", "v_loss", "entropy",
    ]
    if round_final_ckpt.exists() and csv_path.exists():
        # Reuse already-completed seed (e.g. after fixing header/plot)
        lines = csv_path.read_text(encoding="utf-8").splitlines()
        if lines and not lines[0].startswith("update,global_step,elapsed_sec,sps,episode_return"):
            lines[0] = ",".join(expected_header)
            csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        last_cols = lines[-1].split(",") if len(lines) > 1 else []
        prev_steps = int(last_cols[1]) if len(last_cols) > 2 else args.steps_per_seed
        prev_elapsed = float(last_cols[2]) if len(last_cols) > 2 else 0.0
        plot_training_curves(csv_path, seed_dir / "training_curve.png")
        print(f"\n  --- [Seed {seed}] reusing completed checkpoints ({prev_steps:,} steps, {prev_elapsed:.1f}s) ---", flush=True)
        return {
            "seed": seed,
            "steps": prev_steps,
            "elapsed_sec": prev_elapsed,
            "round_best_ckpt": round_best_ckpt if round_best_ckpt.exists() else None,
            "round_final_ckpt": round_final_ckpt,
            "csv_path": csv_path,
            "curve_path": seed_dir / "training_curve.png",
        }

    # Create a lightweight Namespace compatible with save_checkpoint
    ckpt_args = argparse.Namespace(**vars(args))
    ckpt_args.seed = seed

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
        seed=seed,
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

    ckpt = torch.load(resume_path, map_location=device, weights_only=False)
    policy.load_state_dict(ckpt["model_state_dict"])
    obs_norm.load_state_dict(ckpt["obs_norm"])

    obs_buf = torch.zeros((args.num_steps, num_envs, stacker.out_dim), dtype=torch.float32, device=device)
    act_buf = torch.zeros((args.num_steps, num_envs, 5), dtype=torch.long, device=device)
    logp_buf = torch.zeros((args.num_steps, num_envs), dtype=torch.float32, device=device)
    rew_buf = torch.zeros((args.num_steps, num_envs), dtype=torch.float32, device=device)
    done_buf = torch.zeros((args.num_steps, num_envs), dtype=torch.float32, device=device)
    val_buf = torch.zeros((args.num_steps, num_envs), dtype=torch.float32, device=device)

    raw_obs = vec_env.reset()
    next_obs_np = stacker.reset_all(obs_norm.normalize(raw_obs))
    next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
    next_done = torch.zeros(num_envs, dtype=torch.float32, device=device)
    lstm_state = policy.init_lstm_state(num_envs, device)

    csv_file = csv_path.open("w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(expected_header)

    recent_returns: deque[float] = deque(maxlen=100)
    recent_progress: deque[float] = deque(maxlen=100)
    recent_finishes: deque[float] = deque(maxlen=100)
    recent_walls: deque[float] = deque(maxlen=100)
    recent_laps: deque[float] = deque(maxlen=50)

    round_best_eval_lap = float("inf")
    global_step = 0
    t_start = time.perf_counter()

    print(
        f"\n  --- [Seed {seed}] updates={num_updates} steps={num_updates*batch_size:,} "
        f"lr={args.lr} ent={args.ent_coef} clip={args.clip_coef} ---",
        flush=True,
    )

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
            b_act = act_buf.reshape(-1, 5)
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
                            ckpt_args,
                            {"round": args.round_num, "seed": seed, "global_step": global_step, "eval_lap_sec": eval_lap},
                        )
                        print(f"    [seed={seed} best] upd={update} eval_lap={eval_lap:.3f}s walls={ev['wall_hits']}", flush=True)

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

            if update == 1 or update % 25 == 0 or update == num_updates:
                lap_s = f"{round_best_eval_lap:.3f}s" if round_best_eval_lap < float("inf") else "-"
                ev_s = f" eval={eval_lap:.3f}s" if np.isfinite(eval_lap) else ""
                print(
                    f"  [s{seed}] upd {update:3d}/{num_updates} | step {global_step:9,d} | SPS {sps:6,.0f} | "
                    f"comp {comp_rate * 100:5.1f}% | walls {mean_walls:4.1f} | best {lap_s} | ent {float(np.mean(entropies)):.2f}{ev_s}",
                    flush=True,
                )

        save_checkpoint(
            round_final_ckpt,
            policy,
            obs_norm,
            ckpt_args,
            {"round": args.round_num, "seed": seed, "global_step": global_step},
        )
    finally:
        elapsed_total = time.perf_counter() - t_start
        vec_env.close()
        csv_file.close()
        plot_training_curves(csv_path, seed_dir / "training_curve.png")

    return {
        "seed": seed,
        "steps": global_step,
        "elapsed_sec": elapsed_total,
        "round_best_ckpt": round_best_ckpt if round_best_ckpt.exists() else None,
        "round_final_ckpt": round_final_ckpt,
        "csv_path": csv_path,
        "curve_path": seed_dir / "training_curve.png",
    }


def main() -> None:
    args = parse_args()
    state = load_campaign_state()
    round_num = args.round_num
    round_dir = RUNS_ROOT / f"round_{round_num:03d}"
    round_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    reward_cfg = load_reward_config(args.reward_config)
    reward_cfg.time_penalty = args.time_penalty
    reward_cfg.official_start_prob = args.official_start_prob

    round_reward_yaml = round_dir / "reward_config.yaml"
    round_reward_yaml.write_text(yaml.safe_dump(asdict(reward_cfg), sort_keys=False), encoding="utf-8")

    resume_path = BEST_CKPT_PATH
    assert resume_path.exists(), f"Missing best checkpoint: {resume_path}"

    round_config = {
        "round": round_num,
        "stage": state["stage"],
        "strategy": args.strategy,
        "seeds": seeds,
        "steps_per_seed": args.steps_per_seed,
        "resume_from": str(resume_path),
        "args": vars(args),
        "reward_config": asdict(reward_cfg),
    }
    (round_dir / "config.yaml").write_text(yaml.safe_dump(round_config, sort_keys=False), encoding="utf-8")

    device = torch.device(args.device)
    print(
        f"=== Round {round_num:03d} (Stage {state['stage']} Multi-Seed) | {args.strategy} ===\n"
        f"  seeds={seeds} steps_per_seed={args.steps_per_seed:,} resume={resume_path}",
        flush=True,
    )

    total_steps = 0
    total_elapsed = 0.0
    seed_results: list[dict[str, Any]] = []

    best_overall_bundle = None
    best_overall_ckpt: Path | None = None
    best_overall_seed_info: dict[str, Any] | None = None
    best_overall_score = (-1, -1, -1.0, float("-inf"))

    for seed in seeds:
        seed_dir = round_dir / f"seed_{seed}"
        train_info = train_single_seed(
            args=args,
            seed=seed,
            seed_dir=seed_dir,
            reward_cfg=reward_cfg,
            round_reward_yaml=round_reward_yaml,
            resume_path=resume_path,
            device=device,
        )
        total_steps += train_info["steps"]
        total_elapsed += train_info["elapsed_sec"]

        candidates = []
        if train_info["round_best_ckpt"] is not None:
            candidates.append(("round_best", train_info["round_best_ckpt"]))
        candidates.append(("round_final", train_info["round_final_ckpt"]))

        seed_best_bundle = None
        seed_best_ckpt = train_info["round_final_ckpt"]
        seed_best_score = (-1, -1, -1.0, float("-inf"))
        for label, cpath in candidates:
            sub_dir = seed_dir / f"eval_{label}"
            sub_dir.mkdir(parents=True, exist_ok=True)
            res = evaluate_and_analyze_checkpoint(
                cpath, sub_dir, round_num, f"{args.strategy} [seed={seed}, {label}]", state["best_lap_sec"], args.device
            )
            det = res["det"]
            rob20 = res["rob20"]
            ver = res["det_verify"]
            verified_ok = int(det["anti_exploit_ok"] and ver["determinism_ok"])
            comp = float(rob20["completion_rate"])
            perf = -det["lap_time_sec"] if det["lap_time_sec"] is not None else (det["progress_pct"] - 10000.0)
            gate_ok = int(verified_ok and comp >= MIN_COMPLETION_RATE)
            score = (gate_ok, verified_ok, comp if gate_ok == 0 else 1.0, perf)
            print(
                f"  [Seed {seed} Eval {label}] lap={det['lap_time_sec']}s | comp20={comp*100:.1f}% | "
                f"anti_exploit={det['anti_exploit_ok']} | det_diff={ver['diff_ms']}ms | walls={det['wall_hits']}",
                flush=True,
            )
            if seed_best_bundle is None or score > seed_best_score:
                seed_best_score = score
                seed_best_bundle = res
                seed_best_ckpt = cpath

        assert seed_best_bundle is not None
        seed_results.append(
            {
                "seed": seed,
                "lap_time_sec": seed_best_bundle["det"]["lap_time_sec"],
                "completion_rate_20": seed_best_bundle["rob20"]["completion_rate"],
                "wall_hits": seed_best_bundle["det"]["wall_hits"],
                "boost_uptime_pct": seed_best_bundle["det"]["boost_uptime_pct"],
                "anti_exploit_ok": seed_best_bundle["det"]["anti_exploit_ok"],
                "determinism_ok": seed_best_bundle["det_verify"]["determinism_ok"],
                "ckpt": str(seed_best_ckpt),
            }
        )
        if best_overall_bundle is None or seed_best_score > best_overall_score:
            best_overall_score = seed_best_score
            best_overall_bundle = seed_best_bundle
            best_overall_ckpt = seed_best_ckpt
            best_overall_seed_info = train_info

    assert best_overall_bundle is not None and best_overall_ckpt is not None and best_overall_seed_info is not None

    shutil.copy2(best_overall_bundle["replay_path"], round_dir / "replay.json")
    shutil.copy2(best_overall_seed_info["csv_path"], round_dir / "metrics.csv")
    shutil.copy2(best_overall_seed_info["curve_path"], round_dir / "training_curve.png")
    shutil.copy2(best_overall_ckpt, round_dir / "round_best.pt")
    (round_dir / "multiseed_summary.json").write_text(
        json.dumps(
            {
                "winning_seed": best_overall_seed_info["seed"],
                "seeds": seed_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    det = best_overall_bundle["det"]
    rob20 = best_overall_bundle["rob20"]
    ver = best_overall_bundle["det_verify"]
    prev_best_sec = state["best_lap_sec"]
    assert prev_best_sec is not None
    det_lap = det["lap_time_sec"]
    comp20 = float(rob20["completion_rate"])
    all_3_gates = bool(det["anti_exploit_ok"] and ver["determinism_ok"] and comp20 >= MIN_COMPLETION_RATE)

    adopted = False
    seed_summary_str = ", ".join(
        f"s{r['seed']}={r['lap_time_sec']:.3f}s({r['completion_rate_20']*100:.0f}%)"
        if r["lap_time_sec"] is not None
        else f"s{r['seed']}=DNF"
        for r in seed_results
    )

    if not all_3_gates or det_lap is None:
        state["no_improve_rounds"] += 1
        reason = (
            f"Stage 2 multi-seed rollback [{seed_summary_str}] (gate fail); "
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
            reason = (
                f"Stage 2 NEW BEST (multi-seed winner s{best_overall_seed_info['seed']} [{seed_summary_str}]): "
                f"-{improvement:.3f}s (>= 0.05s) -> {det_lap:.3f}s (no_improve reset to 0)"
            )
        elif improvement >= 0.02:
            adopted = True
            state["best_lap_sec"] = det_lap
            state["best_completion_rate"] = comp20
            state["best_round"] = round_num
            state["no_improve_rounds"] += 1
            reason = (
                f"Stage 2 multi-seed minor gain [{seed_summary_str}] -{improvement:.3f}s (< 0.05s) -> {det_lap:.3f}s; "
                f"no_improve={state['no_improve_rounds']}/{STAGE2_PATIENCE}"
            )
        else:
            state["no_improve_rounds"] += 1
            reason = (
                f"Stage 2 multi-seed rollback [{seed_summary_str}] (best delta={improvement:+.3f}s < 0.05s); "
                f"no_improve={state['no_improve_rounds']}/{STAGE2_PATIENCE}"
            )

    if state["no_improve_rounds"] >= STAGE2_PATIENCE:
        state["converged"] = True

    if adopted:
        BEST_CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
        BEST_REPLAY_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_overall_ckpt, BEST_CKPT_PATH)
        shutil.copy2(round_dir / "replay.json", BEST_REPLAY_PATH)

    top2 = write_analysis_markdown(
        round_dir / "analysis.md",
        round_num,
        f"{args.strategy} [winner=seed_{best_overall_seed_info['seed']}; {seed_summary_str}]",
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

    best_overall_bundle["top2_bottleneck_sections"] = top2
    best_overall_bundle["adopted"] = adopted
    best_overall_bundle["reason"] = reason
    best_overall_bundle["multiseed_results"] = seed_results
    (round_dir / "eval_summary.json").write_text(json.dumps(best_overall_bundle, indent=2), encoding="utf-8")

    delta_val = f"{prev_best_sec - det_lap:+.3f}" if det_lap is not None else ""
    append_leaderboard(
        {
            "round": round_num,
            "stage": state["stage"],
            "strategy": args.strategy,
            "total_steps": total_steps,
            "elapsed_sec": f"{total_elapsed:.1f}",
            "sps": f"{total_steps / max(1e-6, total_elapsed):.0f}",
            "completion_rate_20": f"{comp20 * 100:.1f}%",
            "det_lap_sec": "" if det_lap is None else f"{det_lap:.3f}",
            "delta_sec": delta_val,
            "best_lap_sec": f"{state['best_lap_sec']:.3f}",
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
        f"\n=== Round {round_num:03d} Multi-Seed Summary ===\n"
        f"  Seeds     : {seed_summary_str}\n"
        f"  Winner    : seed={best_overall_seed_info['seed']} -> {det_lap}s | comp20={comp20*100:.1f}% | walls={det['wall_hits']}\n"
        f"  Status    : {reason}\n"
        f"  Campaign  : stage={state['stage']} | best_lap={state['best_lap_sec']}s | no_improve={state['no_improve_rounds']}/{STAGE2_PATIENCE} | converged={state['converged']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
