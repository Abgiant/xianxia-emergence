"""CLI: python -m sim run --config configs/m2_cradle.yaml --seed 42 --ticks 20000 --out runs/<name>

Subcommands:
  run        run a simulation
  bench      M1 benchmark / perf test
  lab        run M1a / M1b acceptance experiments
  analyze    post-hoc language analysis + reports
  viewer     static matplotlib snapshot viewer
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from sim.config import load as load_cfg
from sim.engine import Engine


def _setup_engine(args, overrides=None):
    cfg = load_cfg(args.config, overrides=overrides)
    seed = int(args.seed)
    out = Path(args.out) if args.out else Path(cfg["run"]["out"]) / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    eng = Engine(cfg, seed, out_dir=str(out))
    return cfg, eng, out


def cmd_run(args):
    overrides = {}
    if args.K is not None:
        overrides.setdefault("comm", {})["K"] = int(args.K)
    if args.no_outward:
        overrides.setdefault("actions", {})["no_outward"] = True
        overrides["actions"]["allow_melee"] = False
    cfg, eng, out = _setup_engine(args, overrides)
    if args.resume:
        from sim.checkpoint import load as ck_load, apply as ck_apply
        ck = ck_load(args.resume)
        ck_apply(eng, ck)
        print(f"resumed from {args.resume} at tick {eng.tick}", flush=True)
    else:
        _initial_population(eng, cfg)
    print(f"engine ready: pop={len(eng.agents)} params={eng.net_params_count()} "
          f"out={out}", flush=True)
    ticks = int(args.ticks or cfg["run"]["ticks"])
    save_every = int(cfg["run"].get("checkpoint_every", 0) or 0)
    t0 = time.time()
    last = eng.tick
    for _ in range(ticks):
        eng.step()
        if save_every and eng.tick % save_every == 0:
            from sim.checkpoint import save as ck_save
            ck_save(eng, out / f"ckpt_{eng.tick}.json.gz")
            _write_summary(eng, out)
    dt = time.time() - t0
    tps = ticks / max(dt, 1e-9)
    print(f"done {ticks} ticks in {dt:.1f}s ({tps:.1f} ticks/s), "
          f"pop={len(eng.agents)} tick={eng.tick}", flush=True)
    from sim.checkpoint import save as ck_save
    ck_save(eng, out / f"final_{eng.tick}.json.gz")
    eng.stats._flush_census()
    _write_summary(eng, out)
    eng.events.close()


def _write_summary(eng, out):
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "tick": eng.tick,
            "pop": len(eng.agents),
            "interventions": eng.interventions,
            "params": eng.net_params_count(),
            "last_census": eng.stats.census_rows[-1] if eng.stats.census_rows else {},
            "death_breakdown": eng.stats.death_breakdown(),
            "selfcheck": eng.selfcheck.history[-5:],
        }, f, indent=2)


def _initial_population(eng, cfg):
    """Spawn initial population per config init block (M1a uses 200 agents)."""
    init = cfg.get("init", {})
    n = int(init.get("population", 200))
    vit = float(cfg["physics"]["init_agent_vit"])
    skills_mode = init.get("skills", "empty")
    planted = init.get("planted_skills", [])
    from body.agent import SkillSlot
    from meridian.util import random_seq
    from meridian.graph import seq_interruption
    boot_frac = float(init.get("bootstrap_frac", 0.0))
    boot_len = int(init.get("bootstrap_len", 4))
    boot_tries = int(init.get("bootstrap_tries", 6000))
    boot_mode = str(init.get("bootstrap_mode", "random"))
    boot_share = float(init.get("long_seed_frac", 0.02))

    def find_valid_closed(length, mode="random"):
        from meridian.graph import _simple_cycles_of_len, cycle_valid
        if mode == "cycle":
            adj = np.isfinite(eng.M.rho)
            cyc = _simple_cycles_of_len(adj, length, limit=200000)
            valids = [c for c in cyc if cycle_valid(c, eng.M.rho, eng.M.dead, eng.M.polarity)]
            if valids:
                return tuple(int(v) for v in valids[int(eng.rng.integers(0, len(valids)))])
            return None
        for _ in range(boot_tries):
            seq = random_seq(eng.rng, eng.n_nodes, length, allow_closed=True)
            ok, _a = seq_interruption(seq, eng.M.rho, eng.M.dead, eng.M.polarity)
            if ok:
                return seq
        return None

    # D-018: seed a little existing 秘法 culture (valid open paths, one per R class)
    mi_frac = float(init.get("mi_seed_frac", 0.0))
    mi_classes = list(init.get("mi_seed_classes", []) or [])
    mi_lens = list(init.get("mi_seed_lens", [3, 4]) or [3, 4])
    mi_seeds = {}
    if mi_frac > 0 and mi_classes:
        from meridian.graph import seq_interruption, r_class_of
        from itertools import permutations
        pool = {c: [] for c in range(3)}
        for L in mi_lens:
            for path in permutations(range(eng.n_nodes), int(L)):
                ok, _a = seq_interruption(path, eng.M.rho, eng.M.dead, eng.M.polarity)
                if ok:
                    pool[r_class_of(float(eng.M.w[path[-1]]))].append(tuple(int(x) for x in path))
        for c in mi_classes:
            if pool.get(int(c)):
                mi_seeds[int(c)] = pool[int(c)]
        print("mi seeds:", {k: len(v) for k, v in mi_seeds.items()}, flush=True)

    boot_seq = find_valid_closed(boot_len, boot_mode) if boot_frac > 0 else None
    long_seeds = []
    for L in init.get("long_seed_lens", []) or []:
        s2 = find_valid_closed(int(L), "cycle")
        if s2 is not None:
            long_seeds.append(s2)
    if long_seeds:
        print(f"long-cycle seeds: {long_seeds}", flush=True)
    if boot_frac > 0 and boot_seq is None:
        print("warning: no valid bootstrap sequence found", flush=True)

    for i in range(n):
        skills = None
        if skills_mode == "planted" or planted:
            skills = [SkillSlot() for _ in range(5)]
            for slot_i, seq in enumerate(planted):
                if isinstance(seq, str):
                    seq = [int(x) for x in seq.split("-")]
                if slot_i < 5:
                    skills[slot_i] = SkillSlot(tuple(seq))
        elif skills_mode == "random":
            skills = [SkillSlot() for _ in range(5)]
            for k in range(3):
                skills[k] = SkillSlot(random_seq(eng.rng, eng.n_nodes,
                                                 int(eng.rng.integers(3, 6))))
        if boot_seq is not None and eng.rng.random() < boot_frac:
            if skills is None:
                skills = [SkillSlot() for _ in range(5)]
            skills[0] = SkillSlot(boot_seq)
        if mi_seeds and eng.rng.random() < mi_frac:
            if skills is None:
                skills = [SkillSlot() for _ in range(5)]
            c = int(mi_classes[int(eng.rng.integers(0, len(mi_classes)))])
            if mi_seeds.get(c):
                pick = mi_seeds[c][int(eng.rng.integers(0, len(mi_seeds[c])))]
                skills[2] = SkillSlot(pick)
        # M1a-c: a small cultural seed carrying a long valid cycle (D-012).
        # D-037: 必须放进 slot 0 —— 继承 (_make_child) 与传授 (_act_teach) 都只认 slot 0，
        # 原先写进 slot 1 的长周天**不可遗传**，于是无论种多少次都在几代内绝迹
        # （实测 13 个持有者 → 600 回合后剩 1 个，群体最长周天始终停在 4）。
        if long_seeds and eng.rng.random() < boot_share:
            if skills is None:
                skills = [SkillSlot() for _ in range(5)]
            skills[0] = SkillSlot(long_seeds[int(eng.rng.integers(0, len(long_seeds)))])
        ag = eng.spawn_at_random(vit, prefer_qi=bool(init.get("prefer_qi", False)),
                                 skills=skills, tag=eng.rng.random(3))
        if ag is None:
            print("warning: map full during init", flush=True)
            break


def cmd_bench(args):
    from tools.bench import run_bench
    run_bench(args)


def cmd_lab(args):
    from tools.labs import run_lab
    run_lab(args)


def cmd_analyze(args):
    from tools.analyze import run_analyze
    run_analyze(args)


def cmd_viewer(args):
    from viewer.snapshot import render_snapshot
    render_snapshot(args)


def build_parser():
    p = argparse.ArgumentParser(prog="sim")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("--config", required=True)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--ticks", type=int, default=None)
    r.add_argument("--out", default=None)
    r.add_argument("--resume", default=None)
    r.add_argument("--K", type=int, default=None)
    r.add_argument("--no-outward", action="store_true")
    r.set_defaults(func=cmd_run)

    b = sub.add_parser("bench")
    b.add_argument("--config", required=True)
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--ticks", type=int, default=200)
    b.set_defaults(func=cmd_bench)

    l = sub.add_parser("lab")
    l.add_argument("lab", choices=["m1a", "m1b"])
    l.add_argument("--seed", type=int, default=42)
    l.add_argument("--ticks", type=int, default=5000)
    l.add_argument("--out", default=None)
    l.set_defaults(func=cmd_lab)

    a = sub.add_parser("analyze")
    a.add_argument("--run", required=True)
    a.add_argument("--kind", default="lang")
    a.set_defaults(func=cmd_analyze)

    v = sub.add_parser("viewer")
    v.add_argument("--checkpoint", required=True)
    v.add_argument("--out", default=None)
    v.set_defaults(func=cmd_viewer)
    return p


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
