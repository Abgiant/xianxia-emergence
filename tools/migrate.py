"""M3 migration: load an M2 checkpoint population and seed a large bounded world.

SSE 9 M3: 从 M2 checkpoint 载入健康群体，每个复制 10 份（带变异），约 2000 体，
分散投放各盆地。
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from sim.config import load as load_cfg
from sim.engine import Engine
from sim.checkpoint import load as ck_load


def migrate(m2_ckpt, m3_config, out_ckpt, seed=42, copies=10, max_agents=2000):
    cfg2 = load_cfg(m2_config_for(m2_ckpt))
    cfg3 = load_cfg(m3_config)
    src = ck_load(m2_ckpt)

    # live M2 engine state (world/meridian/agents) just to reuse genomes + skills
    eng2 = Engine(cfg2, int(src.get("seed", 1)), out_dir=None)
    from sim.checkpoint import apply as ck_apply
    ck_apply(eng2, src)
    alive = [ag for ag in eng2.agents.values() if ag.vit > 0]
    alive.sort(key=lambda a: -(a.realm * 1e9 + a.cult))
    base = alive[:max(1, max_agents // copies)]

    eng3 = Engine(cfg3, seed, out_dir=None)
    W = eng3.world
    from world.genesis import basin_label
    nb = 1
    if getattr(W, "basin_layout", None):
        nb = W.basin_layout[0] * W.basin_layout[1]
    cells = [np.array([p for p in range(W.size)
                       if W.terrain.ravel()[p] == 0 and basin_label(W, p) == b])
             for b in range(nb)]
    cells = [c for c in cells if len(c)]
    print(f"basin cells: {[len(c) for c in cells]}")
    rng = np.random.default_rng(seed)
    n = 0
    for rep in range(copies):
        for ag in base:
            if n >= max_agents:
                break
            basin = cells[n % len(cells)]
            # land on qi-rich free cells: a migrant dropped onto a drained cell has
            # no food under it (birth deducts vit from the cell) and starves.
            pos = None
            best_q = -1.0
            for _ in range(60):
                cand = int(basin[rng.integers(0, len(basin))])
                if eng3.occ_agent[cand] >= 0:
                    continue
                q = float(W.free_qi.ravel()[cand])
                if q > best_q:
                    best_q, pos = q, cand
                    if q >= 40.0:
                        break
            if pos is None:
                continue
            y, x = divmod(pos, W.w)
            vit = min(80.0, float(W.free_qi[y, x]))
            W.free_qi[y, x] -= vit
            src_slot = eng2.slot_of[ag.aid]
            # fresh slot in the M3 genome bank, then import the M2 weights + mutate
            new_slot = eng3.bank.new_random(eng3.rng)
            eng3.bank.import_(new_slot, eng2.bank.export(src_slot))
            eng3.bank.mutate_inplace(new_slot, eng3.rng, 0.05, 0.1)
            # 修为与境界随身体一起移民（§9"载入 M2 群体"；否则所有移民都是白身，
            # 高阶修士的功法与文化就成了没有载体的空壳）。修为受 M3 境界阈值约束，
            # 只带过来、不额外叠加。
            child = eng3.spawn(pos, vit, tag=ag.tag, network_slot=new_slot,
                               gen=ag.gen + 1000, cult=float(ag.cult),
                               realm=int(ag.realm))
            # copy skills with mutation
            for k in range(5):
                src = ag.skills[k]
                if src.seq is not None and eng3.rng.random() < 0.5:
                    dst = child.skills[k]
                    dst.seq = tuple(src.seq)
                    dst.mean_yield = float(src.mean_yield)
                    dst.uses = int(src.uses)
                    dst.source_tag = getattr(src, "source_tag", None)
            n += 1
    from sim.checkpoint import save as ck_save
    ck_save(eng3, out_ckpt)   # gzipped checkpoint (big world -> must compress)
    print(f"migrated {n} agents into {W.h}x{W.w} ({len(cells)} basins) -> {out_ckpt}")
    return out_ckpt


def m2_config_for(ckpt):
    """Infer M2 config from checkpoint world size (configs are small; default m2)."""
    return "configs/m2_cradle.yaml"


def _basin_cells(W):  # kept for ad-hoc inspection
    """Connected components of free (non-wall) cells (4-connectivity)."""
    from collections import deque
    seen = np.zeros(W.size, dtype=bool)
    free = (W.terrain.ravel() == 0)
    comps = []
    for start in range(W.size):
        if seen[start] or not free[start]:
            continue
        q = deque([start])
        seen[start] = True
        comp = []
        while q:
            p = q.popleft()
            comp.append(p)
            y, x = divmod(int(p), W.w)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < W.h and 0 <= xx < W.w:
                    q2 = yy * W.w + xx
                    if not seen[q2] and free[q2]:
                        seen[q2] = True
                        q.append(q2)
        comps.append(np.array(comp))
    comps.sort(key=len, reverse=True)
    return comps


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="M2 checkpoint -> M3 bounded world")
    ap.add_argument("ckpt")
    ap.add_argument("--config", default="configs/m3_dahuang.yaml")
    ap.add_argument("--out", default="runs/m3_boot.json.gz")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--copies", type=int, default=10)
    ap.add_argument("--max-agents", type=int, default=2000)
    a = ap.parse_args(argv)
    migrate(a.ckpt, a.config, a.out, seed=a.seed, copies=a.copies, max_agents=a.max_agents)


if __name__ == "__main__":
    main()
