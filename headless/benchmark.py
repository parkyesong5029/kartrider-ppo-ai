"""Headless simulator speed benchmark (single-core & multi-process Python IPC SPS)."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from headless.sim import HeadlessKartSim, VectorHeadlessKartSim


def bench_scalar(track_id: str, steps: int = 3000) -> dict[str, float]:
    with HeadlessKartSim(track_id=track_id) as sim:
        sim.reset(track_id=track_id, seed=42)
        # Warm-up V8 JIT
        for _ in range(100):
            _, _, done = sim.step(1, dt=0.016)
            if done:
                sim.reset(seed=42)

        sim.reset(seed=42)
        t0 = time.perf_counter()
        for i in range(steps):
            mask = 1 | (4 if (i % 40) < 10 else 8 if (i % 40) < 20 else 0)
            _, _, done = sim.step(mask, dt=0.016)
            if done:
                sim.reset(seed=42 + i)
        elapsed = time.perf_counter() - t0
    return {
        "mode": "single_env_ipc",
        "num_workers": 1,
        "envs_per_worker": 1,
        "num_envs": 1,
        "total_steps": steps,
        "elapsed_sec": elapsed,
        "sps": steps / elapsed,
    }


def bench_vector(
    track_id: str,
    num_workers: int,
    envs_per_worker: int,
    iters: int = 1000,
    repeat: int = 1,
) -> dict[str, float]:
    num_envs = num_workers * envs_per_worker
    rng = np.random.default_rng(123)
    with VectorHeadlessKartSim(
        track_id=track_id,
        num_workers=num_workers,
        envs_per_worker=envs_per_worker,
    ) as vec:
        vec.reset(seeds=np.arange(num_envs, dtype=np.uint32))
        # Warm-up V8 JIT
        warm_act = np.ones(num_envs, dtype=np.uint8)
        for _ in range(50):
            _, _, dones = vec.step(warm_act, dt=0.016, repeat=repeat)
            if np.any(dones):
                vec.reset(reset_mask=dones)

        vec.reset(seeds=np.arange(num_envs, dtype=np.uint32))
        actions = rng.choice(np.array([1, 5, 9, 21, 25, 33], dtype=np.uint8), size=(iters, num_envs))
        t0 = time.perf_counter()
        for i in range(iters):
            _, _, dones = vec.step(actions[i], dt=0.016, repeat=repeat)
            if np.any(dones):
                vec.reset(
                    seeds=np.full(num_envs, i + 100, dtype=np.uint32),
                    reset_mask=dones,
                )
        elapsed = time.perf_counter() - t0
    total_env_steps = iters * num_envs
    total_physics_ticks = total_env_steps * repeat
    return {
        "mode": f"vector_w{num_workers}_b{envs_per_worker}_r{repeat}",
        "num_workers": num_workers,
        "envs_per_worker": envs_per_worker,
        "num_envs": num_envs,
        "repeat": repeat,
        "total_steps": total_env_steps,
        "total_physics_ticks": total_physics_ticks,
        "elapsed_sec": elapsed,
        "sps": total_env_steps / elapsed,
        "physics_ticks_per_sec": total_physics_ticks / elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Headless KartSim SPS")
    parser.add_argument("--track", default="village_R01")
    parser.add_argument("--out", default="docs/benchmark_sps.json")
    args = parser.parse_args()

    cpu_count = os.cpu_count() or 4
    print(f"=== Headless KartSim SPS Benchmark (track={args.track}, CPU logical={cpu_count}) ===")

    results = []
    configs = [
        ("scalar", None),
        ("vector", (1, 8, 800, 1)),
        ("vector", (4, 8, 600, 1)),
        ("vector", (8, 8, 500, 1)),
        ("vector", (min(12, cpu_count), 8, 400, 1)),
        ("vector", (min(16, cpu_count), 4, 400, 1)),
        ("vector", (min(12, cpu_count), 8, 300, 2)),
    ]

    for kind, cfg in configs:
        if kind == "scalar":
            r = bench_scalar(args.track, steps=3000)
        else:
            w, b, it, rep = cfg
            r = bench_vector(args.track, num_workers=w, envs_per_worker=b, iters=it, repeat=rep)
        results.append(r)
        extra = (
            f" | physics_ticks/s={r['physics_ticks_per_sec']:,.0f}"
            if "physics_ticks_per_sec" in r and r.get("repeat", 1) > 1
            else ""
        )
        print(
            f"  {r['mode']:<22} | envs={r['num_envs']:<3} | "
            f"steps={r['total_steps']:<7} | time={r['elapsed_sec']:.3f}s | "
            f"SPS={r['sps']:,.1f}{extra}"
        )

    peak = max(r["sps"] for r in results)
    print(f"=== Peak Python-IPC SPS (dt=16ms, repeat=1): {peak:,.1f} SPS ===")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"track": args.track, "cpu_logical": cpu_count, "results": results}, indent=2), encoding="utf-8")
    print(f"Saved report -> {out_path}")


if __name__ == "__main__":
    main()
