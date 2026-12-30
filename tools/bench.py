"""Performance benchmarks (spec SSE 1.9): M2 200@64x64 >=200 t/s, M3 2000@1024 >=20 t/s."""
from __future__ import annotations

import time

import numpy as np

from sim.config import load as load_cfg
from sim.engine import Engine


def run_bench(args):
    cfg = load_cfg(args.config)
    eng = Engine(cfg, int(args.seed), out_dir=None)
    from sim.__main__ import _initial_population
    if not eng.agents:
        _initial_population(eng, cfg)
    # warm-up
    for _ in range(10):
        eng.step()
    n = int(args.ticks)
    t0 = time.time()
    for _ in range(n):
        eng.step()
    dt = time.time() - t0
    print(f"config={args.config} seed={args.seed} pop={len(eng.agents)} "
          f"ticks={n} time={dt:.2f}s -> {n/dt:.1f} ticks/s")
    return n / dt
