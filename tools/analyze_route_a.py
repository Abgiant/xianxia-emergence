"""Behavioral analysis for Route A on a saved small-map run (e.g. runs/m2_route_a_s1).

Inspects the checkpoint snapshot (bonds, spatial proximity, realm & gong lengths)
and simulates a 500-tick diagnostic window from the checkpoint to measure:
  1. Channeling completion vs interruption rate & nearby-bond guarding;
  2. Attack target selectivity (bonded vs stranger, compared to local neighbor base rate);
  3. Mifa (outward skill) cast timing accuracy (hit rate vs random-direction baseline).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from sim.config import load
from sim.engine import Engine, DIRV
from sim.checkpoint import load as ck_load, apply as ck_apply
from meridian.util import kind_of


def _torus_dist(p1, p2, h, w, wrap=True):
    y1, x1 = divmod(p1, w)
    y2, x2 = divmod(p2, w)
    dy, dx = abs(y1 - y2), abs(x1 - x2)
    if wrap:
        dy = min(dy, h - dy)
        dx = min(dx, w - dx)
    return max(dy, dx)


def analyze_snapshot(eng: Engine):
    W = eng.world
    agents = list(eng.agents.values())
    n = len(agents)
    bond_counts = []
    bond_dists = []
    rand_dists = []
    rng = np.random.default_rng(123)

    for ag in agents:
        live_bonds = {k: v for k, v in ag.bonds.items() if k in eng.agents and v > 0.05}
        bond_counts.append(len(live_bonds))
        for ok in live_bonds:
            bond_dists.append(_torus_dist(ag.pos, eng.agents[ok].pos, W.h, W.w, W.wrap))
        if n > 1:
            other = agents[int(rng.integers(0, n))]
            if other.aid != ag.aid:
                rand_dists.append(_torus_dist(ag.pos, other.pos, W.h, W.w, W.wrap))

    realm_lens = {r: [] for r in range(5)}
    gong_cnt, mi_cnt = 0, 0
    for ag in agents:
        s0 = ag.skills[0].seq
        if s0 is not None:
            if kind_of(s0) == "inward":
                gong_cnt += 1
                realm_lens[ag.realm].append(len(s0) - 1)
            else:
                mi_cnt += 1

    print("=== 1. 终态快照结构 (tick =", eng.tick, ", pop =", n, ") ===")
    print(f"主槽位 skills[0]: 功法={gong_cnt}, 秘法={mi_cnt}")
    for r in range(5):
        ls = realm_lens[r]
        if ls:
            print(f"  境界 {r}: {len(ls)} 人, 主功法长度均值={np.mean(ls):.2f}, 最长={max(ls)}")
    print(f"存活亲近关系(bond>0.05): 人均 {np.mean(bond_counts):.2f} 个, 中位数 {np.median(bond_counts):.1f}")
    if bond_dists and rand_dists:
        print(f"空间距离对比: 亲近熟人平均距离={np.mean(bond_dists):.2f} 格 (<=3格占比 {np.mean(np.array(bond_dists)<=3)*100:.1f}%) "
              f"vs 随机两人平均距离={np.mean(rand_dists):.2f} 格 (<=3格占比 {np.mean(np.array(rand_dists)<=3)*100:.1f}%)")
    cy, cx = W.h // 2, W.w // 2
    c_pos = cy * W.w + cx
    in_core = [ag for ag in agents if _torus_dist(ag.pos, c_pos, W.h, W.w, W.wrap) <= 8]
    core_area_frac = (17 * 17) / float(W.size)
    print(f"世界中心聚集(半径<=8格, 占地图面积 {core_area_frac*100:.1f}%): "
          f"{len(in_core)}/{n} 人 ({len(in_core)/max(1,n)*100:.1f}%), "
          f"中心点灵气={W.free_qi[cy, cx]:.1f}, 全图总自由灵气={W.free_qi.sum():.0f}")


def analyze_window(eng: Engine, ticks: int = 500):
    W = eng.world
    stats = {
        "chan_started": 0,
        "chan_completed": 0,
        "chan_completed_with_guard": 0,
        "chan_interrupted": 0,
        "melee_hits": 0,
        "melee_hit_bonded": 0,
        "melee_opp_total_nbrs": 0,
        "melee_opp_bonded_nbrs": 0,
        "mi_casts": 0,
        "mi_hits_any": 0,
        "mi_hit_targets": 0,
        "mi_hit_bonded": 0,
        "mi_by_realm": Counter(),
        "mi_hit_by_realm": Counter(),
        "mi_len_counts": Counter(),
        "mi_rand_baseline_hit_prob": [],
    }

    orig_complete = eng._complete_cycle
    orig_interrupt = eng._interrupt
    orig_melee = eng._act_melee
    orig_spray = eng._spray

    def _has_guard(ag):
        for ok, bv in ag.bonds.items():
            if bv > 0.2 and ok in eng.agents:
                if _torus_dist(ag.pos, eng.agents[ok].pos, W.h, W.w, W.wrap) <= 2:
                    return True
        return False

    def wrap_complete(ag, slot, seq, d, no_outward):
        if kind_of(seq) == "inward":
            stats["chan_completed"] += 1
            if _has_guard(ag):
                stats["chan_completed_with_guard"] += 1
        return orig_complete(ag, slot, seq, d, no_outward)

    def wrap_interrupt(ag, penalty, slot, seq):
        if kind_of(seq) == "inward":
            stats["chan_interrupted"] += 1
        return orig_interrupt(ag, penalty, slot, seq)

    def wrap_melee(ag, dy, dx):
        nc = eng._neighbor_cell(ag, dy, dx)
        tgt = int(eng._agent_at(*nc)) if nc is not None else -1
        # count adjacent neighbors before attack to compute base rate
        adj_tot, adj_bond = 0, 0
        for ddy, ddx in DIRV:
            c2 = eng._neighbor_cell(ag, ddy, ddx)
            if c2 is not None:
                a2 = int(eng._agent_at(*c2))
                if a2 >= 0 and a2 in eng.agents:
                    adj_tot += 1
                    if ag.bonds.get(a2, 0.0) > 0.1:
                        adj_bond += 1
        if tgt >= 0 and tgt in eng.agents:
            stats["melee_hits"] += 1
            if ag.bonds.get(tgt, 0.0) > 0.1:
                stats["melee_hit_bonded"] += 1
            stats["melee_opp_total_nbrs"] += adj_tot
            stats["melee_opp_bonded_nbrs"] += adj_bond
        return orig_melee(ag, dy, dx)

    def wrap_spray(ag, slot, seq, d, L):
        stats["mi_casts"] += 1
        stats["mi_by_realm"][ag.realm] += 1
        stats["mi_len_counts"][int(L)] += 1
        # compute random-direction hit probability for this caster at this moment
        R = eng.M.sprays_radius(seq[-1])
        y, x = eng._cell(ag)
        dir_hits = []
        chosen_hits = []
        for dd, (ddy, ddx) in enumerate(DIRV):
            ny, nx = y + ddy, x + ddx
            valid = True
            if not W.wrap and (ny < 0 or ny >= W.h or nx < 0 or nx >= W.w):
                valid = False
            if valid:
                ny %= W.h
                nx %= W.w
                if W.terrain[ny, nx] != 0:
                    valid = False
            hs = []
            if valid:
                for oy in range(-R, R + 1):
                    for ox in range(-R, R + 1):
                        yy, xx = ny + oy, nx + ox
                        if not W.wrap and (yy < 0 or yy >= W.h or xx < 0 or xx >= W.w):
                            continue
                        yy %= W.h
                        xx %= W.w
                        if yy == y and xx == x:
                            continue
                        aid = int(eng._agent_at(yy, xx))
                        if aid >= 0:
                            hs.append(aid)
            dir_hits.append(len(hs) > 0)
            if dd == d:
                chosen_hits = hs
        stats["mi_rand_baseline_hit_prob"].append(float(np.mean(dir_hits)))
        if chosen_hits:
            stats["mi_hits_any"] += 1
            stats["mi_hit_by_realm"][ag.realm] += 1
            stats["mi_hit_targets"] += len(chosen_hits)
            for aid in chosen_hits:
                if ag.bonds.get(aid, 0.0) > 0.1:
                    stats["mi_hit_bonded"] += 1
        return orig_spray(ag, slot, seq, d, L)

    eng._complete_cycle = wrap_complete
    eng._interrupt = wrap_interrupt
    eng._act_melee = wrap_melee
    eng._spray = wrap_spray

    for _ in range(ticks):
        prev_cyc = {aid for aid, ag in eng.agents.items() if ag.cycle is not None}
        eng.step()
        now_cyc = {aid for aid, ag in eng.agents.items() if ag.cycle is not None}
        stats["chan_started"] += len(now_cyc - prev_cyc)

    print(f"\n=== 2. 续跑 {ticks} 回合行为细粒度统计 (ticks {eng.tick - ticks} -> {eng.tick}) ===")
    tot_chan = stats["chan_completed"] + stats["chan_interrupted"]
    print(f"闭关情况: 完成={stats['chan_completed']} 次 (其中身边2格有熟人护法={stats['chan_completed_with_guard']} 次, "
          f"占比 {stats['chan_completed_with_guard']/max(1, stats['chan_completed'])*100:.1f}%), "
          f"被打断/失败={stats['chan_interrupted']} 次")
    if stats["melee_hits"] > 0:
        hit_b_rate = stats["melee_hit_bonded"] / stats["melee_hits"] * 100
        base_b_rate = stats["melee_opp_bonded_nbrs"] / max(1, stats["melee_opp_total_nbrs"]) * 100
        print(f"近战攻击选择性: 有效命中={stats['melee_hits']} 次, 打到熟人={stats['melee_hit_bonded']} 次 ({hit_b_rate:.1f}%) "
              f"vs 攻击时身边邻居中熟人基线占比={base_b_rate:.1f}%")
    if stats["mi_casts"] > 0:
        mi_hit_rate = stats["mi_hits_any"] / stats["mi_casts"] * 100
        rand_hit_rate = np.mean(stats["mi_rand_baseline_hit_prob"]) * 100
        print(f"秘法释放时机: 共施放={stats['mi_casts']} 次, 命中目标={stats['mi_hits_any']} 次 ({mi_hit_rate:.1f}%) "
              f"vs 同刻随机选方向的基线命中率={rand_hit_rate:.1f}%")
        print(f"  秘法共命中 {stats['mi_hit_targets']} 人次, 其中误伤熟人={stats['mi_hit_bonded']} 人次 "
              f"({stats['mi_hit_bonded']/max(1, stats['mi_hit_targets'])*100:.1f}%)")
        for r in sorted(stats["mi_by_realm"]):
            c = stats["mi_by_realm"][r]
            h = stats["mi_hit_by_realm"][r]
            print(f"  境界 {r}: 施放 {c} 次, 命中 {h} 次 ({h/max(1,c)*100:.1f}%)")
        low_mi = sum(v for k, v in stats["mi_len_counts"].items() if k <= 3)
        mid_mi = sum(v for k, v in stats["mi_len_counts"].items() if k == 4)
        hi_mi = sum(v for k, v in stats["mi_len_counts"].items() if k >= 5)
        print(f"  秘法品阶分布(按步长): 低品(L<=3)={low_mi} 次, 中品(L=4)={mid_mi} 次, 高品杀招(L>=5)={hi_mi} 次")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/m2_route_a.yaml")
    ap.add_argument("--ckpt", default="runs/m2_route_a_s1/final_3000.json.gz")
    ap.add_argument("--ticks", type=int, default=500)
    args = ap.parse_args()

    cfg = load(args.config)
    ck = ck_load(args.ckpt)
    eng = Engine(cfg, ck["seed"], out_dir=None)
    ck_apply(eng, ck)

    analyze_snapshot(eng)
    analyze_window(eng, ticks=args.ticks)


if __name__ == "__main__":
    main()
