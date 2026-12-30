"""Analyze fear/alarm vocalization & listener flee response in the 24x24 predator world."""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from sim.config import load
from sim.engine import Engine, A_MOVE, DIRV
from sim.checkpoint import load as ck_load, apply as ck_apply


def _torus_dist(p1, p2, h, w):
    y1, x1 = divmod(p1, w)
    y2, x2 = divmod(p2, w)
    dy = min(abs(y1 - y2), h - abs(y1 - y2))
    dx = min(abs(x1 - x2), w - abs(x1 - x2))
    return max(dy, dx)


def analyze_fear(eng: Engine, ticks: int = 500):
    W = eng.world
    near_s = Counter()   # 0=silent, 1..K=sym+1 (pred <= 2, within vision)
    food_s = Counter()   # pred >= 6 and free_qi >= 20 (rich surge/food)
    far_s = Counter()    # pred >= 6 and free_qi < 20 (safe & poor)
    hurt_s = Counter()

    # Listener response tracking: when an agent hears any shout vs silence
    move_when_heard = [0, 0]    # [moved, total]
    move_when_silent = [0, 0]
    flee_when_heard = [0, 0]    # [moved farther from nearest predator, moved total]
    flee_when_silent = [0, 0]

    orig_emit = eng._emit
    orig_resolve = eng._resolve

    has_surges = bool(eng.cfg.get("world", {}).get("surges"))

    def wrap_emit(ag, s):
        if not ag.is_predator:
            preds = [p for p in eng.agents.values() if p.is_predator]
            d = min((_torus_dist(ag.pos, p.pos, W.h, W.w) for p in preds), default=99)
            y, x = divmod(ag.pos, W.w)
            fq = float(W.free_qi[y, x])
            if d <= 2:
                near_s[int(s)] += 1
            elif d >= 6:
                if has_surges and fq >= 20.0:
                    food_s[int(s)] += 1
                else:
                    far_s[int(s)] += 1
            if ag.aid in eng._cue_hurt or ag.last_hurt:
                hurt_s[int(s)] += 1
        return orig_emit(ag, s)

    heard_snapshot = {}

    def wrap_resolve(a, d, s, ag):
        if not ag.is_predator:
            preds = [p for p in eng.agents.values() if p.is_predator]
            d_before = min((_torus_dist(ag.pos, p.pos, W.h, W.w) for p in preds), default=99)
            heard_any = heard_snapshot.get(ag.aid, False)
            res = orig_resolve(a, d, s, ag)
            d_after = min((_torus_dist(ag.pos, p.pos, W.h, W.w) for p in preds), default=99)
            moved = (a == A_MOVE)
            if heard_any:
                move_when_heard[1] += 1
                if moved:
                    move_when_heard[0] += 1
                    flee_when_heard[1] += 1
                    if d_after > d_before:
                        flee_when_heard[0] += 1
            else:
                move_when_silent[1] += 1
                if moved:
                    move_when_silent[0] += 1
                    flee_when_silent[1] += 1
                    if d_after > d_before:
                        flee_when_silent[0] += 1
            return res
        return orig_resolve(a, d, s, ag)

    eng._emit = wrap_emit
    eng._resolve = wrap_resolve

    for _ in range(ticks):
        # Record who hears at least one non-predator emission within hear_radius at start of tick
        heard_snapshot.clear()
        scale = float(eng.cfg.get("comm", {}).get("hear_scale", 1.0) or 1.0)
        if eng.heard:
            for ag in eng.agents.values():
                if ag.is_predator:
                    continue
                hr = eng.rt.hear_radius[ag.realm] * scale
                ay, ax = divmod(ag.pos, W.w)
                got = False
                for row in eng.heard:
                    ey, ex = row[0], row[1]
                    dy = min(abs(ey - ay), W.h - abs(ey - ay))
                    dx = min(abs(ex - ax), W.w - abs(ex - ax))
                    if max(dy, dx) <= hr:
                        got = True
                        break
                heard_snapshot[ag.aid] = got
        eng.step()

    def _summarize(cnt):
        tot = sum(cnt.values())
        if tot == 0:
            return "无样本"
        emit_cnt = tot - cnt[0]
        emit_rate = emit_cnt / tot * 100
        syms = {k - 1: v for k, v in cnt.items() if k > 0}
        if syms:
            top_sym, top_n = max(syms.items(), key=lambda kv: kv[1])
            top_str = f"主导=sym{top_sym} ({top_n/max(1, emit_cnt)*100:.1f}%)"
        else:
            top_str = "全静默"
        return f"样本={tot}, 发声率={emit_rate:.1f}%, {top_str}, 分布={dict(sorted(syms.items()))}"

    print(f"=== 24x24 语言检测 (tick {eng.tick - ticks} -> {eng.tick}, pop={len(eng.agents)}) ===")
    print("危险近距离(捕食者<=2格):", _summarize(near_s))
    print("富气灵潮(捕食者>=6且qi>=20):", _summarize(food_s))
    print("刚受击时:", _summarize(hurt_s))
    print("安全贫瘠(捕食者>=6且qi<20):", _summarize(far_s))

    # Mutual information over s in 0..K across active contexts (danger / food / safe_poor)
    ctxs = [(c, sum(c.values())) for c in (near_s, food_s, far_s) if sum(c.values()) > 0]
    if len(ctxs) >= 2:
        tot = sum(n for _, n in ctxs)
        mi_all = 0.0
        for s in range(eng.K + 1):
            p_y = sum(c[s] for c, _ in ctxs) / tot
            if p_y <= 0:
                continue
            for c, c_tot in ctxs:
                if c[s] == 0:
                    continue
                p_xy = c[s] / tot
                p_x = c_tot / tot
                mi_all += p_xy * np.log2(p_xy / (p_x * p_y))
        print(f"上下文与发声(含静默)互信息 I(danger/food/safe; s) = {mi_all:.4f} bits")

    if move_when_heard[1] > 0 and move_when_silent[1] > 0:
        mh = move_when_heard[0] / move_when_heard[1] * 100
        ms = move_when_silent[0] / move_when_silent[1] * 100
        fh = flee_when_heard[0] / max(1, flee_when_heard[1]) * 100
        fs = flee_when_silent[0] / max(1, flee_when_silent[1]) * 100
        print(f"听者响应: 听到声音时移动率={mh:.1f}% (远离捕食者占比 {fh:.1f}%) vs "
              f"无声时移动率={ms:.1f}% (远离捕食者占比 {fs:.1f}%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lang_predator_24.yaml")
    ap.add_argument("--ckpt", default="runs/lang_predator_v2_s1/final_6000.json.gz")
    ap.add_argument("--ticks", type=int, default=500)
    args = ap.parse_args()

    cfg = load(args.config)
    ck = ck_load(args.ckpt)
    eng = Engine(cfg, ck["seed"], out_dir=None)
    ck_apply(eng, ck)
    analyze_fear(eng, ticks=args.ticks)
    causal_mute_compare(cfg, ck, ticks=args.ticks)


def causal_mute_compare(cfg, ck, ticks: int = 500):
    """Counterfactual Causal Influence check: Normal Audio vs Symbol-Shuffled vs Muted Channel."""
    results = {}
    for mode in ("audio_on", "shuffled", "muted"):
        eng = Engine(cfg, ck["seed"], out_dir=None)
        ck_apply(eng, ck)
        shuf_rng = np.random.default_rng(12345)
        deaths = 0
        orig_death = eng.stats.on_death

        def wrap_death(ag, m):
            nonlocal deaths
            if not ag.is_predator:
                deaths += 1
            return orig_death(ag, m)

        eng.stats.on_death = wrap_death
        for _ in range(ticks):
            if mode == "muted":
                eng.heard = []
            elif mode == "shuffled" and len(eng.heard) > 1:
                syms = [row[2] for row in eng.heard]
                shuf_rng.shuffle(syms)
                eng.heard = [(r[0], r[1], int(syms[i]), r[3], *r[4:]) for i, r in enumerate(eng.heard)]
            eng.step()
        results[mode] = {"deaths": deaths, "end_pop": len(eng.agents)}
    print(
        f"因果对照({ticks}回合): "
        f"有声组死亡={results['audio_on']['deaths']} (pop={results['audio_on']['end_pop']}) vs "
        f"打乱组死亡={results['shuffled']['deaths']} (pop={results['shuffled']['end_pop']}) vs "
        f"静音组死亡={results['muted']['deaths']} (pop={results['muted']['end_pop']})"
    )


if __name__ == "__main__":
    main()
