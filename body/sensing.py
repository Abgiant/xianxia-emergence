"""57-dim perception vector (spec SSE 6.3).

Layout (fixed order, tests assert these offsets):
  0..9    self (10)
 10..18   cell / local qi (9)
 19..34   others per direction (16)
 35..48   audition (14)  [K=8 -> 35..42 hist, 43 sin, 44 cos, 45 realm diff,
                           46 H_hear/12, 47..48 reserved=0]
 49..56   memory (8)
"""
from __future__ import annotations

import numpy as np

from meridian.util import kind_of

IN_DIM = 60
OFF_SELF = 0
OFF_CELL = 10
OFF_OTHERS = 19
OFF_AUDIO = 35
OFF_MEM = 52
VISION = 3
DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
DIR_SIN = np.array([-1.0, 0.0, 1.0, 0.0])
DIR_COS = np.array([0.0, 1.0, 0.0, -1.0])


def build_sense(engine, order):
    """Build (n,57) float64 sense matrix for agents given by `order` (list of aids)."""
    W = engine.world
    h, w = W.h, W.w
    rt = engine.rt
    n = len(order)
    X = np.zeros((n, IN_DIM), dtype=np.float64)
    if n == 0:
        return X

    pos = np.array([engine.agents[a].pos for a in order], dtype=np.int64)
    ys = pos // w
    xs = pos % w

    vit = np.array([engine.agents[a].vit for a in order])
    cult = np.array([engine.agents[a].cult for a in order])
    realm = np.array([engine.agents[a].realm for a in order], dtype=np.int64)
    stones = np.array([engine.agents[a].stones for a in order])
    age = np.array([engine.agents[a].age for a in order])
    tags = np.stack([engine.agents[a].tag for a in order])

    cap = rt.vit_cap[realm]
    life = rt.lifespan[realm]
    carry = rt.carry_cap[realm]
    nxt_thr = np.full(n, np.inf)
    for r in range(4):
        m = realm == r
        nxt_thr[m] = rt.cult_threshold[r + 1]
    prog = np.where(np.isfinite(nxt_thr), cult / nxt_thr, 1.0)
    prog = np.clip(prog, 0.0, 1.0)

    X[:, OFF_SELF + 0] = np.clip(vit / cap, 0.0, 2.0)
    X[:, OFF_SELF + 1] = prog
    X[:, OFF_SELF + 2] = realm / 4.0
    X[:, OFF_SELF + 3] = np.clip(stones / np.maximum(carry, 1), 0.0, 2.0)
    X[:, OFF_SELF + 4] = np.clip(age / life, 0.0, 1.0)
    for i, a in enumerate(order):
        ag = engine.agents[a]
        circ = getattr(ag, "last_circ", None)
        if ag.cycle is not None:
            X[i, OFF_SELF + 5] = 1.0
            tot = max(1, int(ag.cycle.get("total_ticks", 1)))
            X[i, OFF_SELF + 6] = min(1.0, float(ag.cycle["step"]) / tot)
        elif circ is not None:
            # "正在/最近一次行气": flag = 1.0 if succeeded/active else 0.0 if aborted
            X[i, OFF_SELF + 5] = 1.0 if circ["ok"] else 0.0
            L = max(1, circ["len"])
            X[i, OFF_SELF + 6] = min(1.0, circ["walked"] / L)
        X[i, OFF_SELF + 7] = 1.0 if ag.last_action_ok else 0.0
        X[i, OFF_SELF + 8] = 1.0 if ag.last_hurt else 0.0
        X[i, OFF_SELF + 9] = 1.0 if ag.buffer_new else 0.0

    # ---- cell / local qi (9) ----
    vis = max(1, int(engine.cfg.get("world", {}).get("vision", VISION)))
    fq = W.free_qi
    st = W.stones
    X[:, OFF_CELL + 0] = np.clip(fq[ys, xs], 0, 1e6) / 100.0
    X[:, OFF_CELL + 4] = np.clip(st[ys, xs], 0, 500) / 10.0
    for k, (dy, dx) in enumerate(DIRS):
        vals = np.zeros(n)
        sts = np.zeros(n, dtype=np.int64)
        for s in range(1, vis + 1):
            yy, xx = ys + dy * s, xs + dx * s
            if W.wrap:
                yy %= h
                xx %= w
            else:
                yy = np.clip(yy, 0, h - 1)
                xx = np.clip(xx, 0, w - 1)
            vals += fq[yy, xx]
            sts += st[yy, xx]
        X[:, OFF_CELL + 1 + k] = vals / (3.0 * 100.0)
        X[:, OFF_CELL + 5 + k] = sts / 30.0

    # ---- others (16) ----
    _fill_others(engine, order, ys, xs, tags, realm, X, vis)

    # ---- audition (14) ----
    _fill_audio(engine, order, ys, xs, X)

    # ---- memory ----
    for i, a in enumerate(order):
        X[i, OFF_MEM:OFF_MEM + 8] = engine.agents[a].h
    return X


def _fill_others(engine, order, ys, xs, tags, myrealm, X, vis=VISION):
    """Directional other-agent sensing via engine.occ_agent (cell -> aid), vectorised.

    For every agent and direction we look at cells d=1..vis ahead; nearest distance,
    realm difference of the nearest, count, and mean tag distance (SSE 6.3).
    """
    W = engine.world
    h, w = W.h, W.w
    n = len(ys)
    occ_agent = engine.occ_agent
    realm_of = engine.realm_of_cell   # (h*w,) int8, -1 empty
    tag_of = engine.tag_of_cell       # (h*w,3) float, 0 where empty
    near_d = np.ones(n)
    near_r = np.zeros(n)
    cnt = np.zeros(n)
    tacc = np.zeros(n)
    base = ys * w + xs
    for k, (dy, dx) in enumerate(DIRS):
        found_near = np.zeros(n, dtype=bool)
        for step in range(1, vis + 1):
            yy = ys + dy * step
            xx = xs + dx * step
            if W.wrap:
                yy = yy % h
                xx = xx % w
            else:
                yy = np.clip(yy, 0, h - 1)
                xx = np.clip(xx, 0, w - 1)
            idx = yy * w + xx
            has = occ_agent[idx] >= 0
            if not has.any():
                continue
            r_here = realm_of[idx]
            first = has & ~found_near
            near_d[first] = step / float(vis)
            kill_here = engine.kill_of_cell[idx] if hasattr(engine, "kill_of_cell") else 0.0
            near_r[first] = (r_here[first] - myrealm[first]) + 2.0 * (kill_here[first] if hasattr(engine, "kill_of_cell") else 0.0)
            found_near |= has
            cnt += has
            td = np.abs(tag_of[idx] - tags).sum(axis=1) / 3.0
            if np.any(has):
                for i in np.nonzero(has)[0]:
                    ag = engine.agents[order[int(i)]]
                    if ag.bonds:
                        bval = ag.bonds.get(int(occ_agent[idx[i]]), 0.0)
                        if bval > 0.0:
                            td[i] = max(0.0, td[i] - 0.5 * bval)
            tacc += np.where(has, td, 0.0)
        X[:, OFF_OTHERS + 4 * k + 0] = near_d
        X[:, OFF_OTHERS + 4 * k + 1] = near_r / 4.0
        X[:, OFF_OTHERS + 4 * k + 2] = cnt / 3.0
        X[:, OFF_OTHERS + 4 * k + 3] = np.clip(tacc / np.maximum(cnt, 1.0), 0, 2)

def _fill_audio(engine, order, ys, xs, X):
    """14-dim audition block, SSE 6.3.

    Histogram over K symbols weighted 1/distance (Chebyshev d <= H_hear[realm]);
    loudest source direction sin/cos; loudest source realm - my realm;
    my H_hear/12; dims 12..13 reserved 0.
    """
    K = engine.K
    n = len(order)
    # dims 12..16: nearby bond, channeling, mp ratio, slot0 gong/mi+prof, mi readiness
    X[:, OFF_AUDIO + 12] = 0.0
    X[:, OFF_AUDIO + 13] = 0.0
    X[:, OFF_AUDIO + 14] = 0.0
    X[:, OFF_AUDIO + 15] = 0.0
    X[:, OFF_AUDIO + 16] = 0.0
    W = engine.world
    rt = engine.rt
    for i, a in enumerate(order):
        ag = engine.agents[a]
        mp_cap = max(1.0, float(rt.mp_cap[ag.realm]))
        X[i, OFF_AUDIO + 14] = float(np.clip(ag.mp / mp_cap, 0.0, 2.0))
        s0 = ag.skills[0]
        if s0.seq is not None:
            prof = float(np.clip(s0.proficiency, 0.0, 1.0))
            if kind_of(s0.seq) == "inward":
                X[i, OFF_AUDIO + 15] = 0.5 + 0.5 * prof
            else:
                X[i, OFF_AUDIO + 15] = -(0.5 + 0.5 * prof)
        has_mi = any(s.seq is not None and kind_of(s.seq) != "inward" for s in ag.skills[:3])
        if has_mi and ag.mp > 0.1 * mp_cap:
            X[i, OFF_AUDIO + 16] = 1.0
        bonds = getattr(ag, "bonds", None)
        if not bonds:
            continue
        ay, ax = divmod(ag.pos, W.w)
        max_b = 0.0
        chan_near = 0.0
        for other_aid, bval in bonds.items():
            other = engine.agents.get(other_aid)
            if other is None:
                continue
            oy, ox = divmod(other.pos, W.w)
            dy = abs(oy - ay)
            dx = abs(ox - ax)
            if W.wrap:
                dy = min(dy, W.h - dy)
                dx = min(dx, W.w - dx)
            if max(dy, dx) <= VISION:
                if bval > max_b:
                    max_b = bval
                if other.cycle is not None and max(dy, dx) <= 2 and bval > 0.1:
                    chan_near = 1.0
        X[i, OFF_AUDIO + 12] = min(1.0, max_b)
        X[i, OFF_AUDIO + 13] = chan_near
    # D-034: 声波传得比视线远。规格 §4.2 的"传音半径"按 comm.hear_scale 折算成格数
    # （默认 1 保持实验室行为不变；M2/M3 用 6，使 境界0 的 1 → 6 格 > VISION=3 格）。
    scale = float(engine.cfg.get("comm", {}).get("hear_scale", 1.0) or 1.0)
    my_hr = engine.rt.hear_radius[engine.realm_arr_for(order)] * scale
    X[:, OFF_AUDIO + 11] = np.minimum(my_hr / 12.0, 1.0)
    heard = engine.heard  # list of (y, x, symbol, realm); filled by last tick's emissions
    if not heard:
        return
    W = engine.world
    if K > 0:
        hist = np.zeros((n, K))
    loud = np.zeros(n)
    sinv = np.zeros(n)
    cosv = np.zeros(n)
    rdiff = np.zeros(n)
    myrealm = engine.realm_arr_for(order)
    tag_self = engine.tag_arr_for(order) if hasattr(engine, "tag_arr_for") else None
    tagdiff = np.full(n, 1.0)
    loud_tag = np.zeros((n, 3))
    for row in heard:
        ey, ex, sym, srealm = row[0], row[1], row[2], row[3]
        stag = row[4] if len(row) > 4 else None
        dy = ey - ys
        dx = ex - xs
        if W.wrap:
            dy = (dy + W.h // 2) % W.h - W.h // 2
            dx = (dx + W.w // 2) % W.w - W.w // 2
        dist = np.maximum(np.abs(dy), np.abs(dx))
        ok = dist <= my_hr
        if not ok.any():
            continue
        wgt = np.where(ok, 1.0 / np.maximum(dist, 1.0), 0.0)
        if K > 0 and 0 <= sym < K:
            hist[:, sym] += wgt
        big = ok & (wgt > loud)
        if big.any():
            ady = np.abs(dy)
            adx = np.abs(dx)
            use_y = (ady >= adx)
            d = np.where(use_y, np.where(dy < 0, 0, 2), np.where(dx > 0, 1, 3))
            loud[big] = wgt[big]
            sinv[big] = DIR_SIN[d[big]]
            cosv[big] = DIR_COS[d[big]]
            rdiff[big] = srealm - myrealm[big]
            if stag is not None and tag_self is not None and len(stag) == 3:
                # 声纹距离：0 = 和自己一样，1 = 全然陌生
                tagdiff[big] = np.abs(np.asarray(stag, dtype=float) - tag_self[big]).sum(axis=1) / 3.0
                # D-039：最响来源的**身份向量**（tag 3 维）——听者可以分辨"是哪一个个体"
                loud_tag[big] = np.asarray(stag, dtype=float)
    if K > 0:
        kk = min(K, 8)
        X[:, OFF_AUDIO:OFF_AUDIO + kk] = hist[:, :kk]
    X[:, OFF_AUDIO + 8] = sinv
    X[:, OFF_AUDIO + 9] = cosv
    X[:, OFF_AUDIO + 12] = np.clip(tagdiff, 0.0, 1.0)   # 最响来源与自己的声纹距离
    X[:, OFF_AUDIO + 13:OFF_AUDIO + 16] = loud_tag      # 最响来源的身份向量（3 维）
    X[:, OFF_AUDIO + 10] = rdiff / 4.0
