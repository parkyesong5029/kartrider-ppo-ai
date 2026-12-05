"""Phase 5 verification tests: replay format parity, headless re-simulation, and ONNX export check."""

from __future__ import annotations

import math
from pathlib import Path

import onnx

from headless.sim import HeadlessKartSim
from tools.replay_format import load_replay_json, ticks_to_action_masks

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_best_lap_replay_headless_exact_match() -> None:
    """Re-simulating replays/best_lap.json in HeadlessKartSim must reproduce exact lap time and finish pose."""
    replay_path = REPO_ROOT / "replays" / "best_lap.json"
    assert replay_path.exists(), "replays/best_lap.json must exist after training/eval"
    payload = load_replay_json(replay_path)

    assert payload["format"] == "kart-ai-live-trajectory-v1"
    assert payload["timing"]["tickMs"] == 16
    track_id = payload["race"]["trackId"]
    kart_id = int(payload["race"]["kart"]["itemId"])
    laps = int(payload["race"]["laps"])
    expected_ms = float(payload["race"]["raceMs"])
    expected_finished = payload["race"]["state"] == "finished"

    masks = ticks_to_action_masks(payload["ticks"])
    assert len(masks) == len(payload["ticks"]) and len(masks) > 0

    with HeadlessKartSim(track_id=track_id, laps=laps, kart_id=kart_id, dual_boost="keys") as sim:
        sim.reset(track_id=track_id, seed=0, start_mode=0)
        info = sim.last_info
        for mask in masks:
            _, info, done = sim.step(mask, dt=0.016, repeat=1)
            if done:
                break

    assert info["finished"] == expected_finished
    assert info["race_ms"] == expected_ms, f"Expected {expected_ms}ms, got {info['race_ms']}ms"

    expected_pos = payload.get("meta", {}).get("final_pos")
    if expected_pos:
        dist = math.dist(
            [info["x"], info["y"], info["z"]],
            [float(expected_pos[0]), float(expected_pos[1]), float(expected_pos[2])],
        )
        assert dist == 0.0, f"Expected exact 0.0m position diff, got {dist}"


def test_exported_onnx_model_is_valid() -> None:
    """checkpoints/best.onnx must pass ONNX graph validation."""
    onnx_path = REPO_ROOT / "checkpoints" / "best.onnx"
    assert onnx_path.exists(), "checkpoints/best.onnx must exist"
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
