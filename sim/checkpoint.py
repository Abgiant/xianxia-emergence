"""Checkpoint save / resume (spec SSE 9 M2f)."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np


def _r(x, nd=6):
    """Round floats for storage: full precision is not needed for a resumable state
    (and 600 agents x 3548 params as plain JSON does not fit in memory)."""
    if isinstance(x, float):
        return round(x, nd)
    return x


def save(engine, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    nets = {}
    for aid, ag in engine.agents.items():
        rows.append(ag.to_dict())
        d = engine.bank.export(engine.slot_of[aid])
        # float32 -> python float is an exact round-trip (the bank itself is float32),
        # so a resumed brain samples identical actions.
        nets[str(aid)] = {k: v.astype(np.float32).astype(np.float64).tolist()
                          for k, v in d.items()}
    ck = {
        "tick": engine.tick,
        "next_aid": engine.next_aid,
        "interventions": engine.interventions,
        "seed": engine.seed,
        # D-033: emissions of the last tick are part of the state the next snapshot
        # reads, so they must survive a checkpoint (otherwise resume diverges).
        "heard": [[int(y), int(x), int(sym), int(r)] + [float(t) for t in tg]
                  for (y, x, sym, r, tg) in engine.heard],
        "regen_mask": None if getattr(engine.world, "regen_mask", None) is None
                      else engine.world.regen_mask.astype(np.uint8).tolist(),
        "hall_of_fame": [(float(c), {k: np.asarray(v).astype(np.float64).tolist() for k, v in net.items()},
                          [None if q is None else [int(x) for x in q] for q in seqs])
                         for c, net, seqs in engine.hall_of_fame],
        "world": {
            "h": engine.world.h, "w": engine.world.w,
            "wrap": engine.world.wrap,
            # exact float64 storage: a resumed run is bit-identical (M2f)
            "free_qi": engine.world.free_qi.tolist(),
            "stones": engine.world.stones.tolist(),
            "stone_tiers": engine.world.stone_tiers.tolist(),
            "vein_mask": engine.world.vein_mask.tolist(),
            "mist_mask": engine.world.mist_mask.tolist(),
            "ore_mask": engine.world.ore_mask.tolist(),
            "hazard_mask": engine.world.hazard_mask.tolist(),
            "artifacts": {str(k): list(v) for k, v in getattr(engine.world, "artifacts", {}).items()},
            "terrain": engine.world.terrain.tolist(),
            "basin_rows": (engine.world.basin_layout or (1, 1))[0],
            "basin_cols": (engine.world.basin_layout or (1, 1))[1],
        },
        "meridian": engine.meridian.to_dict(),
        "agents": rows,
        "nets": nets,
        "stats": engine.stats.census_rows,
        "rng_state": engine.rng.bit_generator.state,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(ck, f)
    tmp.replace(path)


def save_gz(engine, path):
    """Alias kept for readability at call sites."""
    return save(engine, path)


def load(path):
    path = Path(path)
    open_fn = gzip.open if path.suffix == ".gz" else open
    with open_fn(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def apply(engine, ck):
    from world.grid import World
    from meridian.graph import Meridian
    wd = ck["world"]
    eng_world = World(wd["h"], wd["w"], np.asarray(wd["free_qi"]), 
                      np.asarray(wd["terrain"]), np.asarray(wd["stones"]),
                      wrap=wd["wrap"], stone_value=engine.world.stone_value,
                      block=engine.world.block)
    if "stone_tiers" in wd:
        eng_world.stone_tiers = np.asarray(wd["stone_tiers"], dtype=np.int64)
    if "vein_mask" in wd:
        eng_world.vein_mask = np.asarray(wd["vein_mask"], dtype=np.int8)
    if "mist_mask" in wd:
        eng_world.mist_mask = np.asarray(wd["mist_mask"], dtype=np.int8)
    if "ore_mask" in wd:
        eng_world.ore_mask = np.asarray(wd["ore_mask"], dtype=np.int8)
    if "hazard_mask" in wd:
        eng_world.hazard_mask = np.asarray(wd["hazard_mask"], dtype=np.int8)
    if "artifacts" in wd:
        eng_world.artifacts = {int(k): [dict(x) for x in v] for k, v in wd["artifacts"].items()}
    eng_world.regen_to = engine.world.regen_to
    eng_world.regen_every = getattr(engine.world, "regen_every", 1)
    eng_world.peaks = getattr(engine.world, "peaks", [])
    eng_world.basin_layout = getattr(engine.world, "basin_layout", None)
    engine.world = eng_world
    engine.occ_agent = np.full(eng_world.size, -1, dtype=np.int64)
    engine.meridian = Meridian.from_dict(ck["meridian"])
    engine.M = engine.meridian
    engine.tick = int(ck["tick"])
    engine.next_aid = int(ck["next_aid"])
    engine.interventions = int(ck["interventions"])
    rm = ck.get("regen_mask")
    engine.world.regen_mask = None if rm is None else np.asarray(rm, dtype=bool)
    engine.hall_of_fame = [(float(c), {k: np.asarray(v, dtype=np.float64) for k, v in d.items()},
                            [None if q is None else tuple(int(x) for x in q) for q in seqs])
                           for c, d, seqs in ck["hall_of_fame"]]
    engine.rng.bit_generator.state = ck["rng_state"]
    engine.stats.census_rows = ck.get("stats", [])
    engine.restore_agents(ck["agents"], ck["nets"])
    # restore_agents resets the buffer; the last tick's emissions must come back afterwards
    engine.heard = [(int(r[0]), int(r[1]), int(r[2]), int(r[3]),
                     [float(x) for x in r[4:]]) for r in ck.get("heard", []) or []]
