"""M1a / M1b milestone experiments (spec SSE 9).

M1a acceptance:
  a) absorption/cell bookkeeping consistency
  b) within 5000 generations, >=3 distinct valid circulations stable in pop
  c) a circulation of length >=7 has appeared, and its holders <30%
  d) output 功法谱系 DAG (each sequence derived from which mutation)

M1b acceptance:
  a) >=3 distinct 秘法 sequences each used by >=5% of population
  b) 3 different R values (0/1/2) coexisting
  c) at least one event: same seq = gong for A, mi for B (kind flip)
  d) spray damage/cell return bookkeeping consistent
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from sim.config import load as load_cfg
from sim.engine import Engine
from sim.__main__ import _initial_population
from meridian.graph import seq_interruption
from meridian.util import canonical_cycle


def run_lab(args):
    lab = args.lab
    cfg_path = "configs/m1a_lab.yaml" if lab == "m1a" else "configs/m1b_lab.yaml"
    cfg = load_cfg(cfg_path)
    seed = int(args.seed)
    out = Path(args.out or (f"runs/{lab}_s{seed}"))
    out.mkdir(parents=True, exist_ok=True)
    eng = Engine(cfg, seed, out_dir=str(out))
    _initial_population(eng, cfg)
    print(f"[{lab}] seed={seed} pop={len(eng.agents)} ticks={args.ticks} -> {out}", flush=True)
    _instrument_lab(eng, out)

    t0 = time.time()
    for i in range(int(args.ticks)):
        eng.step()
        if (i + 1) % 500 == 0:
            el = time.time() - t0
            print(f"  tick {eng.tick} pop={len(eng.agents)} "
                  f"({(i+1)/el:.1f} t/s)", flush=True)
    eng.stats._flush_census()
    eng.events.close()
    report = analyze_lab(eng, lab, out)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    with open(out / "m1_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


def _instrument_lab(eng, out):
    """Record sequence genealogy (mutation parent->child) and kind flips."""
    eng._genealogy = []          # (child_seq, parent_seq, source)  source: birth|teach|explore
    eng._seen_kinds = defaultdict(set)   # seq -> {"gong","mi"}
    orig_make_child = eng._make_child

    def make_child(parent, pos):
        before = [s.seq for s in parent.skills]
        child = orig_make_child(parent, pos)
        after = [s.seq for s in child.skills]
        for b, a in zip(before, after):
            if a is not None and b is not None and a != b:
                eng._genealogy.append((tuple(a), tuple(b), "birth"))
        return child
    eng._make_child = make_child

    orig_teach = eng._act_teach
    def teach(ag, dy, dx):
        s1 = ag.skills[0].seq
        orig_teach(ag, dy, dx)
        nc = eng._neighbor_cell(ag, dy, dx)
        if nc is not None and s1 is not None:
            tgt = eng._agent_at(*nc)
            if tgt >= 0 and int(tgt) in eng.agents:
                newseq = eng.agents[int(tgt)].skills[4].seq
                if newseq is not None and newseq != s1:
                    eng._genealogy.append((tuple(newseq), tuple(s1), "teach"))
    eng._act_teach = teach

    orig_rec = eng._record_skill
    def record(ag, slot, seq, gain, label):
        if label in ("gong", "inward"):
            eng._seen_kinds[tuple(seq)].add("gong")
        elif label in ("mi", "outward"):
            eng._seen_kinds[tuple(seq)].add("mi")
        orig_rec(ag, slot, seq, gain, label)
    eng._record_skill = record


def _valid(seq, M):
    ok, _ = seq_interruption(seq, M.rho, M.dead, M.polarity)
    return ok


def analyze_lab(eng, lab, out):
    M = eng.M
    # valid closed sequences currently held in main slots
    gong_hold = Counter()
    mi_hold = Counter()
    for ag in eng.agents.values():
        for s in ag.skills[:3]:
            if s.seq is None:
                continue
            if s.seq[0] == s.seq[-1]:
                if _valid(s.seq, M):
                    gong_hold[canonical_cycle(s.seq)] += 1
            else:
                ok, _ = seq_interruption(s.seq, M.rho, M.dead, M.polarity)
                if ok:
                    mi_hold[tuple(s.seq)] += 1
    pop = max(1, len(eng.agents))
    rep = {
        "lab": lab, "seed": eng.seed, "tick": eng.tick, "pop": len(eng.agents),
        "distinct_valid_gong_held": len(gong_hold),
        "distinct_valid_mi_held": len(mi_hold),
        "gong_hold_top": [(list(k), v, round(v / pop, 3))
                          for k, v in gong_hold.most_common(10)],
        "mi_hold_top": [(list(k), v, round(v / pop, 3))
                        for k, v in mi_hold.most_common(10)],
        "deaths": {"age": eng.stats.cum["deaths_age"],
                   "melee": eng.stats.cum["deaths_melee"],
                   "mi": eng.stats.cum["deaths_mi"]},
        "cumulative": dict(eng.stats.cum),
        "deaths_by_realm_mode": eng.stats.death_breakdown(),
        "gong_len_max_seen": 0,
        "gong_len_ge7_share": 0.0,
        "kind_flips": len(eng.events.seen_flip),
        "mi_R_coexist": sorted(int(k) for k in eng.stats.mi_by_R),
        "gong_closes_total": eng.stats.cum["gong_closes"],
        "mi_casts_total": eng.stats.cum["mi_casts"],
        "gong_len_hist": dict(eng.stats.gong_by_len),
        "selfcheck_last": eng.selfcheck.history[-1] if eng.selfcheck.history else None,
        "interventions": eng.interventions,
    }
    # length >=7 circulation appeared? use events log (first close events)
    ev = Path(out) / "events.jsonl"
    max_len = 0
    if ev.exists():
        with open(ev, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if d.get("type") == "gong_first_close":
                    max_len = max(max_len, int(d.get("len", 0)))
    rep["gong_len_max_seen"] = max_len
    holders = sum(v for k, v in gong_hold.items() if len(k) - 1 >= 7)
    rep["gong_len_ge7_share"] = round(holders / pop, 3)

    # genealogy DAG (m1a d)
    if eng._genealogy:
        edges = Counter((p, c) for c, p, src in eng._genealogy)
        nodes = set()
        for (p, c), n in edges.items():
            nodes.add(p)
            nodes.add(c)
        rep["genealogy_nodes"] = len(nodes)
        rep["genealogy_edges"] = len(edges)
        rep["genealogy_sample"] = [[list(p), list(c), n] for (p, c), n in edges.most_common(20)]
        with open(out / "genealogy_dag.json", "w", encoding="utf-8") as f:
            json.dump({"nodes": [list(n) for n in nodes],
                       "edges": [[list(p), list(c), n] for (p, c), n in edges.items()]},
                      f, ensure_ascii=False)
    # acceptance rollup
    if lab == "m1a":
        rep["accept_a_bookkeeping"] = "see tests/test_conservation.py"
        rep["accept_b_ge3_valid_gong"] = len(gong_hold) >= 3
        rep["accept_c_len7_lt30pct"] = (max_len >= 7 and rep["gong_len_ge7_share"] < 0.30)
        rep["accept_d_dag"] = bool(eng._genealogy)
    else:
        mi_use = Counter(eng.stats.mi_by_seq)
        mi_users = Counter()   # distinct individuals currently holding each mifa seq
        for ag in eng.agents.values():
            for sl in ag.skills[:3]:
                if sl.seq is not None and sl.seq[0] != sl.seq[-1]:
                    ok, _ = seq_interruption(sl.seq, M.rho, M.dead, M.polarity)
                    if ok:
                        mi_users[tuple(sl.seq)] += 1
        tot = max(1, sum(mi_use.values()))
        ge5 = sum(1 for s, c in mi_use.items() if c / tot >= 0.05)
        pop_now = max(1, len(eng.agents))
        ge5_people = sum(1 for s, c in mi_users.items() if c / pop_now >= 0.05)
        rep["mi_use_share_by_seq"] = [[list(k), v, round(v / tot, 3)]
                                      for k, v in mi_use.most_common(10)]
        rep["mi_users_share_by_seq"] = [[list(k), v, round(v / pop_now, 3)]
                                        for k, v in mi_users.most_common(10)]
        rep["accept_a_ge3_mi_ge5pct"] = ge5 >= 3
        rep["accept_a_alt_ge3_mi_users_ge5pct"] = ge5_people >= 3
        rep["accept_b_R_coexist"] = set(rep["mi_R_coexist"]) >= {0, 1, 2}
        rep["accept_c_kind_flip"] = len(eng.events.seen_flip) >= 1
    return rep
