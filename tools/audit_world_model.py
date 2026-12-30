"""Deep behavioral & World Model audit script for overnight engineering iterations."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from sim.config import load
from sim.engine import Engine, ACTION_NAMES, DIRV
from sim.checkpoint import load as ck_load, apply as ck_apply
from meridian.util import kind_of


def _torus_dist(p1, p2, h, w):
    y1, x1 = divmod(p1, w)
    y2, x2 = divmod(p2, w)
    dy = min(abs(y1 - y2), h - abs(y1 - y2))
    dx = min(abs(x1 - x2), w - abs(x1 - x2))
    return max(dy, dx)


def audit(config_path: str, run_dir: str, ckpt_name: str, replay_path: str | None = None, ticks: int = 300):
    rd = Path(run_dir)
    s_path = rd / "summary.json"
    if s_path.exists():
        s = json.loads(s_path.read_text(encoding="utf-8"))
        lc = s.get("last_census", {})
        print(f"=== SUMMARY ({run_dir}) ===")
        print(f"tick={s['tick']}, pop={s['pop']}, interventions={s['interventions']}, params={s['params']}")
        print(f"realms: R0={lc.get('realm0')}, R1={lc.get('realm1')}, R2={lc.get('realm2')}, R3={lc.get('realm3')}, R4={lc.get('realm4')}")
        print(f"age_mean={lc.get('age_mean', 0):.1f}, age_max={lc.get('age_max', 0):.1f}, cycle_len_mean={lc.get('cycle_len_mean', 0):.2f}")
        print(f"cum_births={lc.get('cum_births')}, age_d={lc.get('cum_deaths_age')}, melee_d={lc.get('cum_deaths_melee')}, mi_d={lc.get('cum_deaths_mi')}, interrupt={lc.get('cum_interrupt')}")
        print(f"tag_clusters={lc.get('tag_clusters')}, tag_morans_i={lc.get('tag_morans_i', 0):.3f}, free_qi={lc.get('free_qi_total', 0):.0f}")
        print("death_breakdown:", s.get("death_breakdown"))
        if s.get("selfcheck"):
            print("last selfcheck:", s["selfcheck"][-1])

    cfg = load(config_path)
    ck = ck_load(str(rd / ckpt_name))
    eng = Engine(cfg, ck["seed"], out_dir=None)
    ck_apply(eng, ck)

    W = eng.world
    cy, cx = W.h // 2, W.w // 2
    c_pos = cy * W.w + cx

    # Snapshot structure
    has_gong = sum(1 for a in eng.agents.values() if a.skills[0].seq is not None and kind_of(a.skills[0].seq) == "inward")
    has_mi = sum(1 for a in eng.agents.values() if any(sk.seq is not None and kind_of(sk.seq) != "inward" for sk in a.skills[:3]))
    kills_list = [a.kills for a in eng.agents.values()]
    stones_tot = sum(a.stones for a in eng.agents.values())
    stone_tiers_tot = [sum(a.stone_tiers[t] for a in eng.agents.values()) for t in range(3)]
    in_core = sum(1 for a in eng.agents.values() if _torus_dist(a.pos, c_pos, W.h, W.w) <= 14)
    print(f"\n=== SNAPSHOT (pop={len(eng.agents)}) ===")
    print(f"skills: has_gong={has_gong}, has_mi={has_mi}; stones_carried={stones_tot} (tiers={stone_tiers_tot})")
    print(f"world_stones={int(W.stones.sum())} (tiers={[int(W.stone_tiers[...,t].sum()) for t in range(3)]})")
    print(f"center(r<=14): {in_core}/{len(eng.agents)} ({in_core/max(1,len(eng.agents))*100:.1f}%), center_qi={W.free_qi[cy,cx]:.1f}")
    print(f"kills: max={max(kills_list, default=0)}, killers(>=1)={sum(1 for k in kills_list if k>=1)}, serial(>=3)={sum(1 for k in kills_list if k>=3)}")

    if getattr(eng, "_is_world_model", False) and eng.agents:
        slots = np.array([eng.slot_of[a] for a in eng.agents], dtype=np.int64)
        dr = eng.bank.drives[slots]
        names = ["vit", "mp", "cult", "qi", "stone", "safe", "hit", "repro", "curiosity"]
        print("\n=== EVOLVED DRIVES ===")
        for j, nm in enumerate(names):
            print(f"  {nm:10s}: mean={dr[:,j].mean():+.3f}, std={dr[:,j].std():.3f}, range=[{dr[:,j].min():+.2f}, {dr[:,j].max():+.2f}]")

    # 300-tick live diagnostic window
    act_cnt = Counter()
    mi_casts = 0
    mi_hits = 0
    mi_rand_p = []
    flee_from_killer = [0, 0]  # [moved_away, total_moves_near_killer]
    move_toward_qi = [0, 0]    # [moved_to_higher_qi, total_moves]
    wm_mse_list = []

    orig_res = eng._resolve
    orig_spray = eng._spray

    def wrap_res(a, d, sig, ag):
        if ag.cycle is None:
            act_cnt[ACTION_NAMES[a]] += 1
        else:
            act_cnt["[channeling]"] += 1
        y0, x0 = divmod(ag.pos, W.w)
        q0 = float(W.free_qi[y0, x0])
        # Check if near a serial killer (kills >= 2 or realm > ag.realm) within dist <= 3
        near_threats = [
            o for o in eng.agents.values()
            if o.aid != ag.aid and (o.kills >= 2 or o.realm > ag.realm)
            and _torus_dist(ag.pos, o.pos, W.h, W.w) <= 3
        ]
        d_before = min((_torus_dist(ag.pos, o.pos, W.h, W.w) for o in near_threats), default=99)
        res = orig_res(a, d, sig, ag)
        y1, x1 = divmod(ag.pos, W.w)
        if a == 0 and (y1 != y0 or x1 != x0):
            move_toward_qi[1] += 1
            if float(W.free_qi[y1, x1]) > q0 + 1e-6:
                move_toward_qi[0] += 1
            if near_threats:
                d_after = min((_torus_dist(ag.pos, o.pos, W.h, W.w) for o in near_threats), default=99)
                flee_from_killer[1] += 1
                if d_after > d_before:
                    flee_from_killer[0] += 1
        return res

    def wrap_spray(ag, slot, seq, d, L):
        nonlocal mi_casts, mi_hits
        mi_casts += 1
        y, x = eng._cell(ag)
        last = seq[-1]
        R = eng.M.sprays_radius(last)
        dir_hits = []
        chosen_hit = False
        for dd, (dy, dx) in enumerate(DIRV):
            ny, nx = (y + dy) % W.h, (x + dx) % W.w
            found = False
            for oy in range(-R, R + 1):
                for ox in range(-R, R + 1):
                    yy, xx = (ny + oy) % W.h, (nx + ox) % W.w
                    if yy == y and xx == x:
                        continue
                    if eng._agent_at(yy, xx) >= 0:
                        found = True
                        break
                if found:
                    break
            dir_hits.append(found)
            if dd == d:
                chosen_hit = found
        mi_rand_p.append(float(np.mean(dir_hits)))
        if chosen_hit:
            mi_hits += 1
        return orig_spray(ag, slot, seq, d, L)

    eng._resolve = wrap_res
    eng._spray = wrap_spray

    for _ in range(ticks):
        eng.step()
        if getattr(eng, "_is_world_model", False) and hasattr(eng.bank, "last_mse"):
            wm_mse_list.append(float(eng.bank.last_mse))

    tot_act = sum(act_cnt.values())
    print(f"\n=== {ticks}-TICK ACTION DISTRIBUTION ===")
    for k, v in act_cnt.most_common():
        print(f"  {k:16s}: {v:6d} ({v/max(1,tot_act)*100:5.1f}%)")
    if move_toward_qi[1] > 0:
        print(f"\nMove toward higher qi: {move_toward_qi[0]}/{move_toward_qi[1]} ({move_toward_qi[0]/move_toward_qi[1]*100:.1f}%)")
    if flee_from_killer[1] > 0:
        print(f"Flee from killer/higher-realm (dist<=3): {flee_from_killer[0]}/{flee_from_killer[1]} ({flee_from_killer[0]/flee_from_killer[1]*100:.1f}%)")
    if mi_casts > 0:
        print(f"Mifa aiming: hits={mi_hits}/{mi_casts} ({mi_hits/mi_casts*100:.1f}%) vs random-dir baseline={np.mean(mi_rand_p)*100:.1f}%")
    if wm_mse_list:
        print(f"WorldModel online MSE: start={wm_mse_list[0]:.5f}, end={wm_mse_list[-1]:.5f}, mean={np.mean(wm_mse_list):.5f}")

    if replay_path and Path(replay_path).exists():
        r = json.loads(Path(replay_path).read_text(encoding="utf-8"))
        ev_types = Counter()
        for evs in r["bios"].values():
            for e in evs:
                ev_types[e["type"]] += 1
        print("\n=== REPLAY BIO EVENT COUNTS ===", dict(ev_types))
        for aid in r["meta"]["featured_aids"][:4]:
            m = r["agents_meta"][str(aid)]
            evs = r["bios"].get(str(aid), [])
            print(f"  Protagonist #{aid}: max_realm={m['max_realm']}, kills={m['kills']}, mi={m['mi_casts']}, teaches={m['teaches']}, events={len(evs)}")
            for e in evs[:6]:
                print(f"     {e['time']} {e['text']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/m2_route_a.yaml")
    ap.add_argument("--run", default="runs/m2_wm_v3_128_s1")
    ap.add_argument("--ckpt", default="final_2000.json.gz")
    ap.add_argument("--replay", default="viewer/replay_data.json")
    ap.add_argument("--ticks", type=int, default=300)
    args = ap.parse_args()
    audit(args.config, args.run, args.ckpt, args.replay, args.ticks)


if __name__ == "__main__":
    main()
