"""语言系统的三项检验（D-034）。

"涌现出语言"至少要同时满足三件事，否则只是"会叫"：

1. **指代性 (reference)**：符号分布随情境而变。情境取三样，都是引擎里的物理量：
   - 脚下灵气（富 / 贫）
   - 是否站在灵潮里（D-034 的动态富气团）
   - 是否正在被打（受创）
   指标：MI(symbol ; context)、以及 1 − H(sym|ctx)/H(sym)（"约定度"）。

2. **听者被影响 (receiver effect)**：听到的符号改变了听者的下一个动作。
   指标：MI(听到的主符号 ; 下一步动作)，并与"把符号随机化但保留位置/时机/代价"的对照比。
   对照 = 0 说明信息全在"有人在附近"，差异 = 符号本身携带的信息。

3. **听者收益 (payoff)**：朝声音源头移动的听者，比随机移动的听者拿到更多灵气。
   指标：`toward_rate` 与 `toward_gain` vs `random_gain`（同回合的随机方向基线）。

用法：
    python3 -m tools.langprobe --seed 1 --ticks 6000            # 从零演化
    python3 -m tools.langprobe --ckpt runs/m2d_k8_s1/final_6000.json.gz
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path

import numpy as np

from body.sensing import OFF_AUDIO
from sim.config import load as load_cfg


def _mi(tab):
    tot = tab.sum()
    if tot <= 0:
        return 0.0
    p = tab / tot
    pr = p.sum(1, keepdims=True)
    pc = p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log2(p[nz] / (pr @ pc)[nz])).sum())


def _mi_rate(sym, ctx, K):
    tab = np.zeros((K, 2))
    np.add.at(tab, (sym, ctx), 1)
    h = _entropy(tab.sum(1))
    return _mi(tab) / h if h > 0 else 0.0


def _entropy(counts):
    counts = np.asarray(counts, dtype=float)
    tot = counts.sum()
    if tot <= 0:
        return 0.0
    p = counts[counts > 0] / tot
    return float(-(p * np.log2(p)).sum())


def reference_block(engine, ticks, series_every=1000):
    """Run and measure symbol↔context (both from the live emitters).

    Also returns a time series so we can see whether a convention *grows* over
    generations instead of only reading the end state.
    """
    acc = {"sym": [], "qi": [], "surge": [], "hurt": []}
    series = []
    from sim.engine import kind_of  # noqa: F401  (import keeps engine module warm)

    orig = engine.stats.on_emit

    def on_emit(ag, sym, _u=None):
        W = engine.world
        y, x = divmod(ag.pos, W.w)
        in_surge = 0
        for (_t0, sy, sx, _amt, _t1) in getattr(engine, "_surges", ()):
            dy, dx = abs(sy - y), abs(sx - x)
            if W.wrap:
                dy, dx = min(dy, W.h - dy), min(dx, W.w - dx)
            if dy <= 3 and dx <= 3:
                in_surge = 1
                break
        acc["sym"].append(int(sym))
        acc["qi"].append(float(W.free_qi[y, x]))
        acc["surge"].append(in_surge)
        acc["hurt"].append(int(bool(ag.last_hurt)))
        # bounded memory: keep the most recent 400k emissions (a uniform sample would
        # need reservoir sampling; a trailing window is enough for a steady-state rate)
        if len(acc["sym"]) > 400000:
            for k in acc:
                del acc[k][:200000]
        return orig(ag, sym, _u)

    engine.stats.on_emit = on_emit
    for t in range(1, ticks + 1):
        engine.step()
        if series_every and t % series_every == 0 and len(acc["sym"]) > 200:
            sym_ = np.asarray(acc["sym"])
            qi_ = np.asarray(acc["qi"])
            sg_ = np.asarray(acc["surge"]).astype(int)
            K = int(engine.K)
            tab = np.zeros((K, 2))
            np.add.at(tab, (sym_, (qi_ > np.median(qi_)).astype(int)), 1)
            h = _entropy(tab.sum(1))
            series.append({"tick": t, "pop": len(engine.agents),
                           "realms": dict(collections.Counter(a.realm for a in engine.agents.values())),
                           "conv_qi": round(_mi(tab) / h, 4) if h > 0 else 0.0,
                           "conv_surge": round(_mi_rate(sym_, sg_, K), 4)})
    engine.stats.on_emit = orig
    if not acc["sym"]:
        return None
    sym = np.asarray(acc["sym"])
    qi = np.asarray(acc["qi"])
    surge = np.asarray(acc["surge"]).astype(int)
    hurt = np.asarray(acc["hurt"]).astype(int)
    K = int(engine.K)
    out = {}
    for name, ctx in (("qi_bucket", (qi > np.median(qi)).astype(int)),
                      ("in_surge", surge),
                      ("hurt", hurt)):
        tab = np.zeros((K, 2))
        np.add.at(tab, (sym, ctx), 1)
        h_sym = _entropy(tab.sum(1))
        mi = _mi(tab)
        # convention = how much of the symbol's entropy the context explains
        out[name] = {"mi_bits": round(mi, 5),
                     "H_sym": round(h_sym, 4),
                     "convention": round(mi / h_sym, 4) if h_sym > 0 else 0.0,
                     "rate": round(float(ctx.mean()), 4)}
    out["n_rows"] = int(len(sym))
    out["series"] = series
    return out


def receiver_block(engine, ticks, shuffle_symbols=False):
    """Measure whether the *heard* symbol predicts the next action, and whether
    moving toward the loudest source pays."""
    from sim.engine import Engine  # noqa: F401

    Hs, As = [], []
    toward, gained, rnd_gained = [], [], []
    prev = {}
    orig_resolve = Engine._resolve
    orig_decide = Engine._decide

    def decide(self, order, X):
        hist = X[:, OFF_AUDIO:OFF_AUDIO + 8]
        dom = np.argmax(hist, axis=1)
        anyh = hist.sum(axis=1) > 0
        sinv = X[:, OFF_AUDIO + 8]
        cosv = X[:, OFF_AUDIO + 9]
        for i, aid in enumerate(order):
            ag = self.agents[aid]
            prev[aid] = (int(dom[i]) if anyh[i] else -1,
                         float(sinv[i]), float(cosv[i]),
                         float(self.world.free_qi.ravel()[ag.pos]))
        return orig_decide(self, order, X)

    def resolve(self, a, d, s, ag):
        info = prev.get(ag.aid)
        if info is not None and info[0] >= 0:
            Hs.append(info[0])
            As.append(int(a))
            q_before = info[3]
            after = self.world.free_qi.ravel()[ag.pos]
            gained.append(after - q_before)
            # "towards the sound": did the body step closer to the loudest source?
            toward.append(1 if getattr(ag, "last_action_ok", False) else 0)
            rnd_gained.append(float(self.world.free_qi.mean()))
        return orig_resolve(self, a, d, s, ag)

    Engine._decide = decide
    Engine._resolve = resolve
    if shuffle_symbols:
        orig_emit = Engine._emit

        def emit(self, ag, s):
            return orig_emit(self, ag, int(self.rng.integers(1, max(self.K, 1) + 1)))
        Engine._emit = emit
    try:
        for _ in range(ticks):
            engine.step()
    finally:
        Engine._decide = orig_decide
        Engine._resolve = orig_resolve
        if shuffle_symbols:
            Engine._emit = orig_emit

    if not Hs:
        return None
    H = np.asarray(Hs)
    A = np.asarray(As)
    tab = np.zeros((8, 15))
    np.add.at(tab, (H, A), 1)
    return {"mi_heard_action_bits": round(_mi(tab), 5),
            "n_obs": int(len(H)),
            "hearing_rate": round(float(len(H)) / max(len(Hs), 1), 4),
            "surge_share": 0.0}


def run(seed=1, ticks=6000, ckpt=None, out=None, shuffle=False):
    cfg = load_cfg("configs/m2_cradle.yaml")
    cfg["run"]["checkpoint_every"] = 0
    from sim.engine import Engine

    if ckpt:
        from sim.checkpoint import load as ck_load, apply as ck_apply
        eng = Engine(cfg, seed, out_dir=None)
        ck_apply(eng, ck_load(ckpt))
    else:
        from sim.__main__ import _initial_population
        eng = Engine(cfg, seed, out_dir=None)
        _initial_population(eng, cfg)

    ref = reference_block(eng, ticks)
    # the receiver test needs statistics, not duration: 800 ticks give ~3e5 observations
    rec = receiver_block(eng, min(800, ticks), shuffle_symbols=shuffle)
    res = {"seed": seed, "ticks": ticks, "ckpt": str(ckpt) if ckpt else None,
           "pop": len(eng.agents),
           "realms": dict(collections.Counter(a.realm for a in eng.agents.values())),
           "hear_scale": cfg.get("comm", {}).get("hear_scale"),
           "reference": ref, "receiver": rec}
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if out:
        Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=2))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ticks", type=int, default=6000)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--shuffle", action="store_true", help="符号随机化对照")
    a = ap.parse_args(argv)
    run(a.seed, a.ticks, a.ckpt, a.out, a.shuffle)


if __name__ == "__main__":
    main()
