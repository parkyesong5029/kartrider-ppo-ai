"""High-speed parallel PPO trainer (CleanRL style) for KartSim on CUDA/CPU.

Features:
  - Parallel Node.js physics workers via VecKartEnv (20,000+ SPS on multi-core CPU)
  - MLP policy with optional Frame Stacking (--frame-stack) and LSTM (--use-lstm)
  - Running observation normalization persisted inside checkpoints
  - TensorBoard + CSV + matplotlib curve logging (episode_return, lap_time, completion_rate, wall_hits, sps)
  - Automatic best lap checkpoint (checkpoints/best.pt) and native KartSim replay (replays/best_lap.json)
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import deque
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from env.kart_env import DISCRETE_ACTION_MASKS, KartEnv, decode_action_to_mask, load_reward_config
from env.vec_kart_env import VecKartEnv
from tools.replay_format import build_replay_payload, save_replay_json
from train.policy import FrameStacker, KartActorCritic, RunningObsNormalizer

REPO_ROOT = Path(__file__).resolve().parent.parent


def evaluate_random_baseline(
    track_id: str,
    laps: int,
    kart_id: int,
    action_mode: str,
    action_repeat: int,
    reward_cfg_path: str,
    episodes: int = 10,
    seed: int = 100,
) -> dict[str, float]:
    """Measure random policy baseline on official starts for comparison."""
    returns: list[float] = []
    progresses: list[float] = []
    wall_hits: list[int] = []
    finishes = 0
    with KartEnv(
        track_id=track_id,
        laps=laps,
        kart_id=kart_id,
        action_mode=action_mode,
        action_repeat=action_repeat,
        reward_config=reward_cfg_path,
        eval_mode=True,
    ) as env:
        rng = np.random.default_rng(seed)
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)
            done = False
            last_info: dict[str, Any] = {}
            while not done:
                if action_mode == "discrete":
                    act = int(rng.integers(0, env.action_space.n))
                else:
                    act = rng.integers(0, 2, size=6, dtype=np.int8)
                obs, _, term, trunc, last_info = env.step(act)
                done = term or trunc
            returns.append(float(last_info.get("episode_return", 0.0)))
            progresses.append(float(last_info.get("progress_ratio", 0.0)))
            wall_hits.append(int(last_info.get("wall_hits", 0)))
            if last_info.get("finished"):
                finishes += 1
    return {
        "mean_return": float(np.mean(returns)),
        "mean_progress_pct": float(np.mean(progresses) * 100.0),
        "max_progress_pct": float(np.max(progresses) * 100.0),
        "mean_wall_hits": float(np.mean(wall_hits)),
        "completion_rate": float(finishes / max(1, episodes)),
    }


@torch.no_grad()
def evaluate_deterministic_official(
    policy: KartActorCritic,
    obs_norm: RunningObsNormalizer,
    device: torch.device,
    track_id: str,
    laps: int,
    kart_id: int,
    dual_boost: str,
    action_mode: str,
    action_repeat: int,
    frame_stack: int,
    reward_cfg_path: str,
) -> dict[str, Any]:
    """Run one deterministic official-start rollout and capture exact per-16ms action masks."""
    policy.eval()
    action_masks: list[int] = []
    with KartEnv(
        track_id=track_id,
        laps=laps,
        kart_id=kart_id,
        dual_boost=dual_boost,
        action_mode=action_mode,
        action_repeat=action_repeat,
        reward_config=reward_cfg_path,
        eval_mode=True,
    ) as env:
        obs, _ = env.reset(seed=0)
        stacker = FrameStacker(1, obs.shape[0], stack_size=frame_stack)
        stacked = stacker.reset_all(obs_norm.normalize(obs)[None, :])
        lstm_state = policy.init_lstm_state(1, device)
        done_tensor = torch.zeros(1, device=device)
        done = False
        last_info: dict[str, Any] = {}

        while not done:
            x = torch.as_tensor(stacked, dtype=torch.float32, device=device)
            act_t, _, _, _, lstm_state = policy.get_action_and_value(
                x, lstm_state=lstm_state, done=done_tensor, deterministic=True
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
            stacked = stacker.push(obs_norm.normalize(obs)[None, :])

    policy.train()
    return {
        "finished": bool(last_info.get("finished", False)),
        "race_ms": float(last_info.get("race_ms", 0.0)),
        "lap_time_sec": float(last_info["race_ms"] / 1000.0) if last_info.get("finished") else None,
        "progress_ratio": float(last_info.get("progress_ratio", 0.0)),
        "progress_m": float(last_info.get("progress_gained_m", 0.0)),
        "episode_return": float(last_info.get("episode_return", 0.0)),
        "wall_hits": int(last_info.get("wall_hits", 0)),
        "outcome": str(last_info.get("outcome", "unknown")),
        "action_masks": action_masks,
    }


def save_checkpoint(
    path: Path,
    policy: KartActorCritic,
    obs_norm: RunningObsNormalizer,
    args: argparse.Namespace,
    metrics: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": policy.state_dict(),
            "obs_norm": obs_norm.state_dict(),
            "config": {
                "track_id": args.track,
                "laps": args.laps,
                "kart_id": args.kart_id,
                "dual_boost": args.dual_boost,
                "action_mode": args.action_mode,
                "action_repeat": args.action_repeat,
                "frame_stack": args.frame_stack,
                "hidden_dim": args.hidden_dim,
                "use_lstm": args.use_lstm,
                "obs_dim": policy.obs_dim,
                "num_actions": policy.num_actions,
            },
            "metrics": metrics,
        },
        path,
    )


def plot_training_curves(csv_path: Path, out_png: Path) -> None:
    if not csv_path.exists():
        return
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    if len(rows) < 2:
        return
    steps = [int(r["global_step"]) for r in rows]
    ret = [float(r["episode_return"]) for r in rows]
    prog = [float(r["progress_pct"]) for r in rows]
    comp = [float(r["completion_rate"]) * 100.0 for r in rows]
    sps = [float(r["sps"]) for r in rows]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes[0, 0].plot(steps, ret, color="#1f77b4")
    axes[0, 0].set_title("Mean Episode Return")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(steps, prog, color="#2ca02c")
    axes[0, 1].set_title("Mean Progress (%)")
    axes[0, 1].set_ylim(0, 105)
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(steps, comp, color="#d62728")
    axes[1, 0].set_title("Completion Rate (%)")
    axes[1, 0].set_ylim(0, 105)
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(steps, sps, color="#9467bd")
    axes[1, 1].set_title("Training Throughput (SPS)")
    axes[1, 1].grid(True, alpha=0.3)

    for ax in axes.flat:
        ax.set_xlabel("Env Steps")
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="High-speed Parallel PPO for KartSim")
    p.add_argument("--track", default="village_R01")
    p.add_argument("--laps", type=int, default=1)
    p.add_argument("--kart-id", type=int, default=0)
    p.add_argument("--dual-boost", choices=["keys", "auto"], default="keys")
    p.add_argument("--action-mode", choices=["discrete", "multibinary"], default="discrete")
    p.add_argument("--action-repeat", type=int, default=2, help="Physics ticks per decision (2 = 31.25 Hz)")
    p.add_argument("--reward-config", default="configs/curriculum_stage1_finish.yaml")

    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--envs-per-worker", type=int, default=8)
    p.add_argument("--num-steps", type=int, default=256, help="Rollout horizon per env per update")
    p.add_argument("--total-timesteps", type=int, default=3_000_000)
    p.add_argument("--max-minutes", type=float, default=0.0, help="Optional wall-clock limit in minutes (0 = disabled)")

    p.add_argument("--frame-stack", type=int, default=2)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--use-lstm", action="store_true")

    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.015)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--num-minibatches", type=int, default=8)

    p.add_argument("--eval-interval", type=int, default=20, help="Run official deterministic eval every N updates")
    p.add_argument("--resume", default="", help="Optional checkpoint path to resume from")
    p.add_argument("--exp-name", default="ppo_smoke")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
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

    run_dir = REPO_ROOT / "runs" / args.exp_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = REPO_ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    replay_dir = REPO_ROOT / "replays"
    replay_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"=== KartSim Parallel PPO ===\n"
        f"  track={args.track} laps={args.laps} kart={args.kart_id} device={device}\n"
        f"  workers={args.num_workers} x envs/worker={args.envs_per_worker} => num_envs={num_envs}\n"
        f"  batch_size={batch_size} updates={num_updates} total_timesteps={args.total_timesteps:,}\n"
        f"  action_mode={args.action_mode} repeat={args.action_repeat} frame_stack={args.frame_stack} lstm={args.use_lstm}\n"
        f"  reward_config={args.reward_config}"
    )

    baseline = evaluate_random_baseline(
        track_id=args.track,
        laps=args.laps,
        kart_id=args.kart_id,
        action_mode=args.action_mode,
        action_repeat=args.action_repeat,
        reward_cfg_path=args.reward_config,
        episodes=8,
        seed=args.seed,
    )
    print(
        f"[Random Baseline] return={baseline['mean_return']:.2f} | "
        f"progress={baseline['mean_progress_pct']:.1f}% (max {baseline['max_progress_pct']:.1f}%) | "
        f"completion={baseline['completion_rate'] * 100:.1f}% | wall_hits={baseline['mean_wall_hits']:.1f}"
    )

    writer = SummaryWriter(log_dir=str(run_dir))
    csv_path = run_dir / "metrics.csv"
    csv_file = csv_path.open("w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(
        [
            "update",
            "global_step",
            "elapsed_sec",
            "sps",
            "episode_return",
            "progress_pct",
            "completion_rate",
            "wall_hits",
            "lap_time_sec",
            "best_lap_sec",
            "eval_progress_pct",
            "eval_lap_sec",
            "pg_loss",
            "v_loss",
            "entropy",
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
        reward_config=args.reward_config,
        seed=args.seed,
        record_official_actions=True,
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

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["model_state_dict"])
        obs_norm.load_state_dict(ckpt["obs_norm"])
        print(f"Resumed weights and obs normalizer from {args.resume}")

    # Rollout storage on GPU/CPU
    obs_buf = torch.zeros((args.num_steps, num_envs, stacker.out_dim), dtype=torch.float32, device=device)
    if args.action_mode == "discrete":
        act_buf = torch.zeros((args.num_steps, num_envs), dtype=torch.long, device=device)
    else:
        act_buf = torch.zeros((args.num_steps, num_envs, vec_env.num_actions), dtype=torch.float32, device=device)
    logp_buf = torch.zeros((args.num_steps, num_envs), dtype=torch.float32, device=device)
    rew_buf = torch.zeros((args.num_steps, num_envs), dtype=torch.float32, device=device)
    done_buf = torch.zeros((args.num_steps, num_envs), dtype=torch.float32, device=device)
    val_buf = torch.zeros((args.num_steps, num_envs), dtype=torch.float32, device=device)

    raw_obs = vec_env.reset()
    obs_norm.update(raw_obs)
    next_obs_np = stacker.reset_all(obs_norm.normalize(raw_obs))
    next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
    next_done = torch.zeros(num_envs, dtype=torch.float32, device=device)
    lstm_state = policy.init_lstm_state(num_envs, device)

    recent_returns: deque[float] = deque(maxlen=100)
    recent_progress: deque[float] = deque(maxlen=100)
    recent_finishes: deque[float] = deque(maxlen=100)
    recent_walls: deque[float] = deque(maxlen=100)
    recent_lap_times: deque[float] = deque(maxlen=50)

    best_lap_ms = float("inf")
    best_eval_progress = -1.0
    global_step = 0
    t_start = time.perf_counter()

    try:
        for update in range(1, num_updates + 1):
            frac = 1.0 - (update - 1.0) / max(1, num_updates)
            optimizer.param_groups[0]["lr"] = args.lr * max(0.1, frac)
            initial_lstm_state = (
                (lstm_state[0].clone(), lstm_state[1].clone()) if lstm_state is not None else None
            )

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

                act_np = action.cpu().numpy()
                raw_next, rewards_np, term_np, trunc_np, completed = vec_env.step(act_np)
                obs_norm.update(raw_next)
                norm_next = obs_norm.normalize(raw_next)

                done_any = term_np | trunc_np
                if np.any(done_any):
                    # Advance stack for continuing envs, then reset stack for reset envs
                    stacker.push(norm_next)
                    next_obs_np = stacker.reset_mask(norm_next, done_any)
                else:
                    next_obs_np = stacker.push(norm_next)

                next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
                next_done = torch.as_tensor(done_any.astype(np.float32), device=device)
                rew_buf[step] = torch.as_tensor(rewards_np, dtype=torch.float32, device=device)

                for ep in completed:
                    recent_returns.append(ep["episode_return"])
                    recent_progress.append(ep["progress_ratio"] * 100.0)
                    recent_finishes.append(1.0 if ep["finished"] else 0.0)
                    recent_walls.append(float(ep["wall_hits"]))
                    if ep["finished"] and ep["lap_time_sec"] is not None:
                        recent_lap_times.append(ep["lap_time_sec"])
                        if ep["is_official_start"] and ep["race_ms"] < best_lap_ms and "action_masks" in ep:
                            best_lap_ms = ep["race_ms"]
                            replay_payload = build_replay_payload(
                                track_id=args.track,
                                kart_id=args.kart_id,
                                laps=args.laps,
                                action_masks=ep["action_masks"],
                                race_ms=best_lap_ms,
                                action_repeat=args.action_repeat,
                                dual_boost_auto=(args.dual_boost == "auto"),
                                finished=True,
                                extra_meta={
                                    "source": "train_rollout",
                                    "global_step": global_step,
                                    "wall_hits": ep["wall_hits"],
                                },
                            )
                            save_replay_json(replay_dir / "best_lap.json", replay_payload)
                            save_checkpoint(
                                ckpt_dir / "best.pt",
                                policy,
                                obs_norm,
                                args,
                                {
                                    "global_step": global_step,
                                    "best_lap_ms": best_lap_ms,
                                    "source": "train_rollout",
                                },
                            )
                            print(
                                f"  [NEW BEST LAP] {best_lap_ms / 1000.0:.3f}s "
                                f"(step={global_step:,}, wall_hits={ep['wall_hits']}) -> checkpoints/best.pt & replays/best_lap.json"
                            )

            # GAE advantage calculation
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

            # PPO Minibatch Update
            b_obs = obs_buf.reshape((-1, stacker.out_dim))
            b_logp = logp_buf.reshape(-1)
            b_act = act_buf.reshape((-1,) if args.action_mode == "discrete" else (-1, vec_env.num_actions))
            b_adv = advantages.reshape(-1)
            b_ret = returns.reshape(-1)
            b_val = val_buf.reshape(-1)
            b_done = done_buf.reshape(-1)

            pg_losses, v_losses, entropies = [], [], []
            if args.use_lstm:
                envs_per_mb = max(1, num_envs // args.num_minibatches)
                env_inds = np.arange(num_envs)
                for _ in range(args.update_epochs):
                    np.random.shuffle(env_inds)
                    for start in range(0, num_envs, envs_per_mb):
                        mb_envs = env_inds[start : start + envs_per_mb]
                        mb_obs = obs_buf[:, mb_envs].reshape(-1, stacker.out_dim)
                        mb_act = act_buf[:, mb_envs].reshape(
                            (-1,) if args.action_mode == "discrete" else (-1, vec_env.num_actions)
                        )
                        mb_logp = logp_buf[:, mb_envs].reshape(-1)
                        mb_adv = advantages[:, mb_envs].reshape(-1)
                        mb_ret = returns[:, mb_envs].reshape(-1)
                        mb_val = val_buf[:, mb_envs].reshape(-1)
                        mb_done = done_buf[:, mb_envs].reshape(-1)
                        mb_state = (
                            initial_lstm_state[0][:, mb_envs],
                            initial_lstm_state[1][:, mb_envs],
                        )
                        _, newlogp, entropy, newval, _ = policy.get_action_and_value(
                            mb_obs, action=mb_act, lstm_state=mb_state, done=mb_done
                        )
                        ratio = (newlogp - mb_logp).exp()
                        mb_adv_norm = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                        pg_loss = torch.max(
                            -mb_adv_norm * ratio,
                            -mb_adv_norm * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef),
                        ).mean()
                        v_loss = 0.5 * ((newval - mb_ret) ** 2).mean()
                        ent_loss = entropy.mean()
                        loss = pg_loss - args.ent_coef * ent_loss + args.vf_coef * v_loss
                        optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
                        optimizer.step()
                        pg_losses.append(pg_loss.item())
                        v_losses.append(v_loss.item())
                        entropies.append(ent_loss.item())
            else:
                inds = np.arange(batch_size)
                for _ in range(args.update_epochs):
                    np.random.shuffle(inds)
                    for start in range(0, batch_size, minibatch_size):
                        mb_idx = inds[start : start + minibatch_size]
                        _, newlogp, entropy, newval, _ = policy.get_action_and_value(
                            b_obs[mb_idx], action=b_act[mb_idx]
                        )
                        ratio = (newlogp - b_logp[mb_idx]).exp()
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

            elapsed = time.perf_counter() - t_start
            sps = global_step / max(1e-6, elapsed)
            mean_ret = float(np.mean(recent_returns)) if recent_returns else 0.0
            mean_prog = float(np.mean(recent_progress)) if recent_progress else 0.0
            comp_rate = float(np.mean(recent_finishes)) if recent_finishes else 0.0
            mean_walls = float(np.mean(recent_walls)) if recent_walls else 0.0
            mean_lap = float(np.mean(recent_lap_times)) if recent_lap_times else float("nan")
            mean_pg = float(np.mean(pg_losses))
            mean_vf = float(np.mean(v_losses))
            mean_ent = float(np.mean(entropies))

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
                    reward_cfg_path=args.reward_config,
                )
                eval_prog = ev["progress_ratio"] * 100.0
                if ev["finished"] and ev["lap_time_sec"] is not None:
                    eval_lap = ev["lap_time_sec"]
                    if ev["race_ms"] < best_lap_ms:
                        best_lap_ms = ev["race_ms"]
                        replay_payload = build_replay_payload(
                            track_id=args.track,
                            kart_id=args.kart_id,
                            laps=args.laps,
                            action_masks=ev["action_masks"],
                            race_ms=best_lap_ms,
                            action_repeat=args.action_repeat,
                            dual_boost_auto=(args.dual_boost == "auto"),
                            finished=True,
                            extra_meta={
                                "source": "deterministic_eval",
                                "global_step": global_step,
                                "wall_hits": ev["wall_hits"],
                            },
                        )
                        save_replay_json(replay_dir / "best_lap.json", replay_payload)
                        save_checkpoint(
                            ckpt_dir / "best.pt",
                            policy,
                            obs_norm,
                            args,
                            {
                                "global_step": global_step,
                                "best_lap_ms": best_lap_ms,
                                "eval_progress_pct": eval_prog,
                                "source": "deterministic_eval",
                            },
                        )
                        print(
                            f"  [EVAL NEW BEST LAP] {best_lap_ms / 1000.0:.3f}s "
                            f"(wall_hits={ev['wall_hits']}) -> checkpoints/best.pt & replays/best_lap.json"
                        )
                elif eval_prog > best_eval_progress:
                    best_eval_progress = eval_prog
                    save_checkpoint(
                        ckpt_dir / "best_progress.pt",
                        policy,
                        obs_norm,
                        args,
                        {
                            "global_step": global_step,
                            "eval_progress_pct": eval_prog,
                            "eval_return": ev["episode_return"],
                        },
                    )
                    if best_lap_ms == float("inf"):
                        # Keep a valid best-so-far replay & checkpoint even before first lap finish
                        save_checkpoint(
                            ckpt_dir / "best.pt",
                            policy,
                            obs_norm,
                            args,
                            {
                                "global_step": global_step,
                                "eval_progress_pct": eval_prog,
                                "eval_return": ev["episode_return"],
                            },
                        )
                        replay_payload = build_replay_payload(
                            track_id=args.track,
                            kart_id=args.kart_id,
                            laps=args.laps,
                            action_masks=ev["action_masks"],
                            race_ms=ev["race_ms"],
                            action_repeat=args.action_repeat,
                            dual_boost_auto=(args.dual_boost == "auto"),
                            finished=False,
                            extra_meta={
                                "source": "best_progress_eval",
                                "global_step": global_step,
                                "progress_pct": eval_prog,
                                "wall_hits": ev["wall_hits"],
                            },
                        )
                        save_replay_json(replay_dir / "best_lap.json", replay_payload)

            writer.add_scalar("charts/episode_return", mean_ret, global_step)
            writer.add_scalar("charts/progress_pct", mean_prog, global_step)
            writer.add_scalar("charts/completion_rate", comp_rate, global_step)
            writer.add_scalar("charts/wall_hits", mean_walls, global_step)
            writer.add_scalar("charts/sps", sps, global_step)
            if np.isfinite(mean_lap):
                writer.add_scalar("charts/lap_time", mean_lap, global_step)
            writer.add_scalar("losses/policy_loss", mean_pg, global_step)
            writer.add_scalar("losses/value_loss", mean_vf, global_step)
            writer.add_scalar("losses/entropy", mean_ent, global_step)

            csv_writer.writerow(
                [
                    update,
                    global_step,
                    f"{elapsed:.2f}",
                    f"{sps:.1f}",
                    f"{mean_ret:.3f}",
                    f"{mean_prog:.2f}",
                    f"{comp_rate:.4f}",
                    f"{mean_walls:.2f}",
                    "" if not np.isfinite(mean_lap) else f"{mean_lap:.3f}",
                    "" if best_lap_ms == float("inf") else f"{best_lap_ms / 1000.0:.3f}",
                    "" if not np.isfinite(eval_prog) else f"{eval_prog:.2f}",
                    "" if not np.isfinite(eval_lap) else f"{eval_lap:.3f}",
                    f"{mean_pg:.5f}",
                    f"{mean_vf:.5f}",
                    f"{mean_ent:.4f}",
                ]
            )
            csv_file.flush()

            if update == 1 or update % 5 == 0 or update == num_updates:
                lap_str = f"{best_lap_ms / 1000.0:.3f}s" if best_lap_ms < float("inf") else "-"
                eval_str = f" eval_prog={eval_prog:.1f}%" if np.isfinite(eval_prog) else ""
                print(
                    f"upd {update:4d}/{num_updates} | step {global_step:9,d} | "
                    f"SPS {sps:7,.0f} | ret {mean_ret:7.2f} | prog {mean_prog:5.1f}% | "
                    f"comp {comp_rate * 100:5.1f}% | walls {mean_walls:4.1f} | "
                    f"best_lap {lap_str} | ent {mean_ent:.2f}{eval_str}",
                    flush=True,
                )

            if args.max_minutes > 0 and elapsed >= args.max_minutes * 60.0:
                print(f"Reached max wall-clock budget ({args.max_minutes:.1f} min). Stopping training.")
                break

        # Final deterministic evaluation and checkpoint save
        final_eval = evaluate_deterministic_official(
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
            reward_cfg_path=args.reward_config,
        )
        if final_eval["finished"] and final_eval["race_ms"] < best_lap_ms:
            best_lap_ms = final_eval["race_ms"]
            replay_payload = build_replay_payload(
                track_id=args.track,
                kart_id=args.kart_id,
                laps=args.laps,
                action_masks=final_eval["action_masks"],
                race_ms=best_lap_ms,
                action_repeat=args.action_repeat,
                dual_boost_auto=(args.dual_boost == "auto"),
                finished=True,
                extra_meta={
                    "source": "final_deterministic_eval",
                    "global_step": global_step,
                    "wall_hits": final_eval["wall_hits"],
                },
            )
            save_replay_json(replay_dir / "best_lap.json", replay_payload)
            save_checkpoint(
                ckpt_dir / "best.pt",
                policy,
                obs_norm,
                args,
                {"global_step": global_step, "best_lap_ms": best_lap_ms, "source": "final_eval"},
            )

        save_checkpoint(
            ckpt_dir / "latest.pt",
            policy,
            obs_norm,
            args,
            {
                "global_step": global_step,
                "best_lap_ms": best_lap_ms if best_lap_ms < float("inf") else None,
                "final_eval": {k: v for k, v in final_eval.items() if k != "action_masks"},
            },
        )
        summary = {
            "track": args.track,
            "laps": args.laps,
            "kart_id": args.kart_id,
            "global_step": global_step,
            "elapsed_sec": time.perf_counter() - t_start,
            "random_baseline": baseline,
            "best_lap_sec": best_lap_ms / 1000.0 if best_lap_ms < float("inf") else None,
            "final_eval": {k: v for k, v in final_eval.items() if k != "action_masks"},
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"\n=== Training Complete ===\n"
            f"  Random Baseline : return={baseline['mean_return']:.2f}, progress={baseline['mean_progress_pct']:.1f}%\n"
            f"  Final PPO Eval  : return={final_eval['episode_return']:.2f}, "
            f"progress={final_eval['progress_ratio'] * 100:.1f}%, "
            f"finished={final_eval['finished']}, lap_time={final_eval['lap_time_sec']}\n"
            f"  Best Lap Time   : {best_lap_ms / 1000.0:.3f}s"
            if best_lap_ms < float("inf")
            else f"\n=== Training Complete ===\n"
            f"  Random Baseline : return={baseline['mean_return']:.2f}, progress={baseline['mean_progress_pct']:.1f}%\n"
            f"  Final PPO Eval  : return={final_eval['episode_return']:.2f}, "
            f"progress={final_eval['progress_ratio'] * 100:.1f}%, finished={final_eval['finished']}"
        )
    finally:
        vec_env.close()
        csv_file.close()
        writer.close()
        plot_training_curves(csv_path, run_dir / "training_curve.png")


if __name__ == "__main__":
    main()
