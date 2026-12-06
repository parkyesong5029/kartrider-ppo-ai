"""Closed-loop policy evaluation (PyTorch or ONNX) on the headless KartSim simulator."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from env.kart_env import DISCRETE_ACTION_MASKS, KartEnv, decode_action_to_mask
from tools.replay_format import build_replay_payload, save_replay_json
from train.policy import FrameStacker, KartActorCritic, RunningObsNormalizer

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_policy_checkpoint(
    ckpt_path: str | Path, device: torch.device
) -> tuple[KartActorCritic, RunningObsNormalizer, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    policy = KartActorCritic(
        obs_dim=int(cfg["obs_dim"]),
        num_actions=int(cfg["num_actions"]),
        action_mode=str(cfg["action_mode"]),
        hidden_dim=int(cfg["hidden_dim"]),
        use_lstm=bool(cfg.get("use_lstm", False)),
    ).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()

    obs_norm = RunningObsNormalizer(int(ckpt["obs_norm"]["dim"]))
    obs_norm.load_state_dict(ckpt["obs_norm"])
    return policy, obs_norm, cfg


def export_policy_to_onnx(
    policy: KartActorCritic,
    obs_norm: RunningObsNormalizer,
    onnx_path: str | Path,
) -> Path:
    """Export stateless MLP policy (with embedded obs normalization) to ONNX."""
    if policy.use_lstm:
        raise ValueError("ONNX export currently supports non-LSTM MLP policies.")

    class NormalizedPolicyWrapper(torch.nn.Module):
        def __init__(self, net: KartActorCritic, mean: np.ndarray, var: np.ndarray, eps: float, clip: float, stack: int):
            super().__init__()
            self.net = net
            std = np.sqrt(var + eps)
            self.register_buffer("mean", torch.tensor(np.tile(mean, stack), dtype=torch.float32))
            self.register_buffer("std", torch.tensor(np.tile(std, stack), dtype=torch.float32))
            self.clip = float(clip)

        def forward(self, raw_stacked_obs: torch.Tensor) -> torch.Tensor:
            normed = torch.clamp((raw_stacked_obs - self.mean) / self.std, -self.clip, self.clip)
            logits, _ = self.net(normed)
            return logits

    stack_size = policy.obs_dim // obs_norm.dim
    cpu_policy = KartActorCritic(
        obs_dim=policy.obs_dim,
        num_actions=policy.num_actions,
        action_mode=policy.action_mode,
        hidden_dim=policy.hidden_dim,
        use_lstm=False,
    )
    cpu_policy.load_state_dict(policy.state_dict())
    cpu_policy.eval()

    wrapper = NormalizedPolicyWrapper(
        cpu_policy, obs_norm.mean, obs_norm.var, obs_norm.eps, obs_norm.clip, stack_size
    )
    wrapper.eval()

    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, policy.obs_dim, dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        input_names=["obs"],
        output_names=["action_logits"],
        dynamic_axes={"obs": {0: "batch"}, "action_logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    return out_path


@torch.no_grad()
def run_closed_loop_eval(
    ckpt_path: str | Path,
    *,
    track_override: str | None = None,
    laps_override: int | None = None,
    episodes: int = 1,
    deterministic: bool = True,
    save_replay: str | Path | None = None,
    export_onnx: str | Path | None = None,
    device_str: str = "auto",
) -> dict[str, Any]:
    device = torch.device(
        "cuda" if (device_str == "auto" and torch.cuda.is_available()) or device_str == "cuda" else "cpu"
    )
    policy, obs_norm, cfg = load_policy_checkpoint(ckpt_path, device)

    if export_onnx:
        exported = export_policy_to_onnx(policy, obs_norm, export_onnx)
        print(f"Exported ONNX model -> {exported}")

    track_id = track_override or cfg["track_id"]
    laps = int(laps_override if laps_override is not None else cfg["laps"])
    kart_id = int(cfg["kart_id"])
    dual_boost = str(cfg.get("dual_boost", "keys"))
    action_mode = str(cfg["action_mode"])
    action_repeat = int(cfg["action_repeat"])
    frame_stack = int(cfg["frame_stack"])

    ep_results: list[dict[str, Any]] = []
    best_masks: list[int] | None = None
    best_result: dict[str, Any] | None = None

    with KartEnv(
        track_id=track_id,
        laps=laps,
        kart_id=kart_id,
        dual_boost=dual_boost,
        action_mode=action_mode,
        action_repeat=action_repeat,
        eval_mode=True,
    ) as env:
        for ep in range(episodes):
            obs, _ = env.reset(seed=ep)
            stacker = FrameStacker(1, obs.shape[0], stack_size=frame_stack)
            stacked = stacker.reset_all(obs_norm.normalize(obs)[None, :])
            lstm_state = policy.init_lstm_state(1, device)
            done_tensor = torch.zeros(1, device=device)

            action_masks: list[int] = []
            speeds: list[float] = []
            drift_steps = 0
            boost_steps = 0
            infer_times: list[float] = []
            done = False
            last_info: dict[str, Any] = {}

            while not done:
                t0 = time.perf_counter()
                x = torch.as_tensor(stacked, dtype=torch.float32, device=device)
                act_t, _, _, _, lstm_state = policy.get_action_and_value(
                    x, lstm_state=lstm_state, done=done_tensor, deterministic=deterministic
                )
                infer_times.append((time.perf_counter() - t0) * 1000.0)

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
                speeds.append(float(last_info.get("kmh", 0.0)))
                if last_info.get("drifting"):
                    drift_steps += 1
                if last_info.get("boosting"):
                    boost_steps += 1
                stacked = stacker.push(obs_norm.normalize(obs)[None, :])

            res = {
                "episode": ep,
                "finished": bool(last_info.get("finished", False)),
                "outcome": str(last_info.get("outcome", "unknown")),
                "race_ms": float(last_info.get("race_ms", 0.0)),
                "lap_time_sec": float(last_info["race_ms"] / 1000.0) if last_info.get("finished") else None,
                "progress_pct": float(last_info.get("progress_ratio", 0.0) * 100.0),
                "progress_m": float(last_info.get("progress_gained_m", 0.0)),
                "episode_return": float(last_info.get("episode_return", 0.0)),
                "wall_hits": int(last_info.get("wall_hits", 0)),
                "mean_kmh": float(np.mean(speeds)) if speeds else 0.0,
                "max_kmh": float(np.max(speeds)) if speeds else 0.0,
                "drift_ratio_pct": float(100.0 * drift_steps / max(1, len(speeds))),
                "boost_ratio_pct": float(100.0 * boost_steps / max(1, len(speeds))),
                "mean_infer_ms": float(np.mean(infer_times)) if infer_times else 0.0,
                "final_pos": [
                    float(last_info.get("x", 0.0)),
                    float(last_info.get("y", 0.0)),
                    float(last_info.get("z", 0.0)),
                ],
                "ticks": len(action_masks),
            }
            ep_results.append(res)

            is_better = False
            if best_result is None:
                is_better = True
            elif res["finished"] and (not best_result["finished"] or res["race_ms"] < best_result["race_ms"]):
                is_better = True
            elif not best_result["finished"] and res["progress_pct"] > best_result["progress_pct"]:
                is_better = True

            if is_better:
                best_result = res
                best_masks = action_masks

    if save_replay and best_result is not None and best_masks is not None:
        payload = build_replay_payload(
            track_id=track_id,
            kart_id=kart_id,
            laps=laps,
            action_masks=best_masks,
            race_ms=best_result["race_ms"],
            action_repeat=action_repeat,
            dual_boost_auto=(dual_boost == "auto"),
            finished=best_result["finished"],
            extra_meta={
                "source": "eval_closed_loop",
                "checkpoint": str(ckpt_path),
                "final_pos": best_result["final_pos"],
                "progress_pct": best_result["progress_pct"],
                "wall_hits": best_result["wall_hits"],
            },
        )
        save_replay_json(save_replay, payload)
        print(f"Saved closed-loop replay -> {save_replay}")

    summary = {
        "checkpoint": str(ckpt_path),
        "track_id": track_id,
        "laps": laps,
        "kart_id": kart_id,
        "episodes": ep_results,
        "best": best_result,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop PPO policy evaluator for KartSim")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--track", default=None)
    parser.add_argument("--laps", type=int, default=None)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--save-replay", default="")
    parser.add_argument("--export-onnx", default="")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    summary = run_closed_loop_eval(
        args.checkpoint,
        track_override=args.track,
        laps_override=args.laps,
        episodes=args.episodes,
        deterministic=not args.stochastic,
        save_replay=args.save_replay or None,
        export_onnx=args.export_onnx or None,
        device_str=args.device,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
