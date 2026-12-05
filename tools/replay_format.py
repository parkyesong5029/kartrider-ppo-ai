"""Utilities for saving and loading KartSim replay files in native kart-ai-live-trajectory-v1 format."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

# Bit index in action_mask -> KartSim DrivingAction code
# Matches headless/node/headless_sim.ts BIT_TO_ACTION and FINGERING_STANDARD.md order
BIT_TO_DRIVING_ACTION: tuple[tuple[int, int], ...] = (
    (1, 2),   # bit 0: Up -> DrivingAction.Forward
    (2, 3),   # bit 1: Down -> DrivingAction.Reverse
    (4, 0),   # bit 2: Left -> DrivingAction.SteerLeft
    (8, 1),   # bit 3: Right -> DrivingAction.SteerRight
    (16, 4),  # bit 4: Shift -> DrivingAction.Drift
    (32, 5),  # bit 5: Ctrl -> DrivingAction.UseItemOrBooster
    (64, 8),  # bit 6: Space -> DrivingAction.GaugeState
)


def action_masks_to_ticks(action_masks: Sequence[int], tick_ms: int = 16) -> list[dict[str, Any]]:
    """Convert per-16ms-tick action bitmasks into edge-event frames for KartSim's parseAIInput."""
    ticks: list[dict[str, Any]] = []
    held = 0
    for idx, raw_mask in enumerate(action_masks):
        mask = int(raw_mask) & 0x7F
        diff = mask ^ held
        edges: list[dict[str, Any]] = []
        if diff:
            for bit, action_code in BIT_TO_DRIVING_ACTION:
                if diff & bit:
                    edges.append({"action": action_code, "down": bool(mask & bit)})
            held = mask
        ticks.append(
            {
                "tick": idx,
                "timeMs": idx * tick_ms,
                "edges": edges,
            }
        )
    return ticks


def ticks_to_action_masks(ticks: Sequence[dict[str, Any]]) -> list[int]:
    """Reconstruct per-tick action bitmasks from kart-ai-live-trajectory-v1 edge events."""
    action_to_bit = {action_code: bit for bit, action_code in BIT_TO_DRIVING_ACTION}
    held = 0
    masks: list[int] = []
    for tick in ticks:
        for edge in tick.get("edges", []):
            bit = action_to_bit.get(int(edge["action"]))
            if bit is not None:
                if edge["down"]:
                    held |= bit
                else:
                    held &= ~bit
        masks.append(held)
    return masks


def build_replay_payload(
    track_id: str,
    kart_id: int,
    laps: int,
    action_masks: Sequence[int],
    race_ms: float,
    *,
    speed: int = 7,
    tick_ms: int = 16,
    action_repeat: int = 2,
    dual_boost_auto: bool = False,
    finished: bool = True,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable replay object compatible with KartSim's client parseAIInput."""
    ticks = action_masks_to_ticks(action_masks, tick_ms=tick_ms)
    if not ticks:
        ticks = [{"tick": 0, "timeMs": 0, "edges": []}]
    payload: dict[str, Any] = {
        "format": "kart-ai-live-trajectory-v1",
        "source": "kartrider-ppo-ai",
        "exportedAt": datetime.now(timezone.utc).isoformat(),
        "timing": {
            "tickMs": tick_ms,
            "repeat": action_repeat,
            "decisionMs": tick_ms * action_repeat,
        },
        "conversion": {
            "sourceConfiguration": {
                "track": track_id,
                "kart": int(kart_id),
                "region": "国服",
                "speed": int(speed),
                "resourceVersion": "p3553",
                "personalNitro": True,
                "startSlot": 0,
            }
        },
        "race": {
            "trackId": track_id,
            "kart": {"itemId": int(kart_id)},
            "laps": int(laps),
            "dualBoostAuto": bool(dual_boost_auto),
            "raceMs": float(race_ms),
            "ticks": len(ticks),
            "state": "finished" if finished else "unfinished",
        },
        "ticks": ticks,
    }
    if extra_meta:
        payload["meta"] = extra_meta
    return payload


def save_replay_json(path: str | Path, payload: dict[str, Any]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return out_path


def load_replay_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
