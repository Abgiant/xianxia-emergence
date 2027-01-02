"""Entity-Centric local perception builder with Exponential Sense & Unified Scale.

Strict information-boundary discipline:
  - Agents ONLY perceive entities within their realm's `sense_radius` (exponentially
    scaled, e.g. 2 -> 4 -> 8 -> 16 -> 32).
  - Global unified distance normalization `inv_vis = 1 / max(sense_radius)` ensures
    1 grid cell has the exact same numeric encoding across all realms in the shared
    EntityCortexNet.
  - Other agents' internal hidden states (MP, private memory, genes) are NEVER exposed.
  - Vectorized O(N) pairwise agent query + precomputed resource score grid keeps
    radius-32 sensing fast on single GPU/CPU.
"""
from __future__ import annotations

import numpy as np

MAX_OTHERS = 8
MAX_RES = 4
MAX_ENTITIES = 1 + MAX_OTHERS + MAX_RES  # 13 tokens: 1 self + 8 others + 4 resources
ENTITY_DIM = 20


def build_entity_sense(engine, order, vis=None):
    """Build per-agent entity token tensors (N, MAX_ENTITIES, ENTITY_DIM) and
    boolean padding masks (N, MAX_ENTITIES) where True = PAD (ignored by attention).
    """
    W = engine.world
    h, w = W.h, W.w
    rt = engine.rt
    n = len(order)
    E = np.zeros((n, MAX_ENTITIES, ENTITY_DIM), dtype=np.float32)
    mask = np.ones((n, MAX_ENTITIES), dtype=np.bool_)
    if n == 0:
        return E, mask

    if vis is not None:
        r_arr = np.full(n, max(1, int(vis)), dtype=np.int64)
        norm_vis = float(max(1, int(vis)))
    else:
        norm_vis = float(max(1, int(np.max(rt.sense_radius))))
        r_arr = np.array([int(rt.sense_radius[engine.agents[aid].realm]) for aid in order], dtype=np.int64)
    inv_vis = 1.0 / norm_vis

    fq = W.free_qi
    st = W.stones
    vein = getattr(W, "vein_mask", None)
    mist = getattr(W, "mist_mask", None)
    ore = getattr(W, "ore_mask", None)
    hazard = getattr(W, "hazard_mask", None)
    arts_map = getattr(W, "artifacts", None) or {}
    wrap = bool(W.wrap)
    mist_self_f = float(engine.cfg.get("world", {}).get("mist_self_factor", 0.50))
    mist_tgt_f = float(engine.cfg.get("world", {}).get("mist_target_factor", 0.35))

    # Precompute resource score grid ONCE per tick (O(H*W) vectorized in NumPy)
    score_grid = fq * (1.0 / 200.0) + st * 0.5
    if vein is not None:
        score_grid = score_grid + (vein == 1) * 1.5
    if ore is not None:
        score_grid = score_grid + (ore == 1) * 1.2
    if arts_map:
        for apos, alst in arts_map.items():
            if alst:
                ay_a, ax_a = divmod(int(apos), w)
                score_grid[ay_a, ax_a] += 2.5
    if W.terrain is not None:
        score_grid = np.where(W.terrain == 0, score_grid, -1.0)

    # Gather agent arrays for O(N^2) vectorized pairwise visibility (N <= 200 -> <0.1ms!)
    ags = [engine.agents[aid] for aid in order]
    pos_arr = np.array([ag.pos for ag in ags], dtype=np.int64)
    ys = pos_arr // w
    xs = pos_arr % w
    realms = np.array([ag.realm for ag in ags], dtype=np.int64)
    vits = np.array([ag.vit / max(1.0, float(rt.vit_cap[ag.realm])) for ag in ags], dtype=np.float32)
    vits_q = np.floor(np.clip(vits, 0.0, 1.0) * 4.0) * 0.25
    has_st = np.array([1.0 if ag.stones > 0 else 0.0 for ag in ags], dtype=np.float32)
    chans = np.array([1.0 if ag.cycle is not None else 0.0 for ag in ags], dtype=np.float32)
    kauras = np.array([min(1.0, float(ag.kills) / 10.0) for ag in ags], dtype=np.float32)
    hurts = np.array([1.0 if ag.last_hurt else 0.0 for ag in ags], dtype=np.float32)
    shields = np.array([1.0 if getattr(ag, "shield_on", False) else 0.0 for ag in ags], dtype=np.float32)
    benevs = np.array([float(np.clip(getattr(ag, "benevolence", 0.0), 0.0, 1.0)) for ag in ags], dtype=np.float32)
    w_quals = np.array([float(ag.weapon["q"]) if getattr(ag, "weapon", None) is not None else 0.0 for ag in ags], dtype=np.float32)
    in_mist_arr = np.array([1 if (mist is not None and mist[ys[k], xs[k]] == 1) else 0 for k in range(n)], dtype=np.int8)
    tags = np.stack([ag.tag for ag in ags]).astype(np.float32)

    # Pairwise displacements (n, n): dy[i, j] = ys[j] - ys[i]
    dy_mat = ys[None, :] - ys[:, None]
    dx_mat = xs[None, :] - xs[:, None]
    if wrap:
        dy_mat = (dy_mat + h // 2) % h - h // 2
        dx_mat = (dx_mat + w // 2) % w - w // 2
    cheb_mat = np.maximum(np.abs(dy_mat), np.abs(dx_mat))
    l1_mat = np.abs(dy_mat) + np.abs(dx_mat)

    for i, ag in enumerate(ags):
        y, x = int(ys[i]), int(xs[i])
        r_eff = int(r_arr[i])
        if in_mist_arr[i] == 1:
            r_eff = max(2, int(round(r_eff * mist_self_f)))
        vc = max(1.0, float(rt.vit_cap[ag.realm]))
        mc = max(1.0, float(rt.mp_cap[ag.realm]))
        cc = max(1.0, float(rt.carry_cap[ag.realm]))
        life = max(1.0, float(rt.lifespan[ag.realm]))
        nxt_thr = float(rt.cult_threshold[ag.realm + 1]) if ag.realm < 4 else float(rt.cult_threshold[4])
        prog = min(1.0, ag.cult / max(1.0, nxt_thr))

        # --- Token 0: Self ---
        E[i, 0, 0] = 1.0
        E[i, 0, 1] = 1.0 if (ore is not None and ore[y, x] == 1) else (-1.0 if (hazard is not None and hazard[y, x] == 1) else 0.0)
        E[i, 0, 2] = w_quals[i]
        s0 = ag.skills[0]
        if ag.realm >= 4:
            gong_ready = 1.0
        elif s0.seq is not None and s0.seq[0] == s0.seq[-1]:
            need_len = int(rt.breakthrough_len[ag.realm + 1])
            gong_ready = 1.0 if (len(s0.seq) - 1) >= need_len else 0.0
        else:
            gong_ready = 0.0
        E[i, 0, 3] = gong_ready
        E[i, 0, 4] = float(np.clip(s0.proficiency, 0.0, 1.0)) if s0.seq is not None else 0.0
        E[i, 0, 5] = float(ag.realm) / 4.0
        E[i, 0, 6] = min(2.0, ag.vit / vc)
        E[i, 0, 7] = min(2.0, ag.mp / mc)
        E[i, 0, 8] = prog
        E[i, 0, 9] = min(2.0, ag.stones / cc)
        E[i, 0, 10] = chans[i]
        E[i, 0, 11] = kauras[i]
        E[i, 0, 12] = hurts[i]
        E[i, 0, 13] = min(2.0, float(fq[y, x]) / 200.0)
        E[i, 0, 14] = min(1.0, float(ag.age) / life)
        has_gong = 0.5 if s0.seq is not None else 0.0
        has_mifa = 0.5 if (ag.skills[1].seq is not None or ag.skills[2].seq is not None) else 0.0
        E[i, 0, 15] = has_gong + has_mifa
        E[i, 0, 16] = float(r_eff) * inv_vis
        E[i, 0, 17] = shields[i]
        # Local 4-neighbor qi gradient (strictly local, zero global cheating)
        q_c = float(fq[y, x])
        q_e = float(fq[y, (x + 1) % w]) if (wrap or x + 1 < w) else q_c
        q_w = float(fq[y, (x - 1) % w]) if (wrap or x - 1 >= 0) else q_c
        q_s = float(fq[(y + 1) % h, x]) if (wrap or y + 1 < h) else q_c
        q_n = float(fq[(y - 1) % h, x]) if (wrap or y - 1 >= 0) else q_c
        E[i, 0, 18] = float(np.tanh((q_e - q_w) / 100.0))
        E[i, 0, 19] = float(np.tanh((q_s - q_n) / 100.0))
        mask[i, 0] = False

        # --- Tokens 1..MAX_OTHERS: Visible neighbors (with mist attenuation) ---
        mist_cap = min(4, max(2, int(round(r_eff * mist_tgt_f))))
        eff_dist_lim = np.where(in_mist_arr == 1, mist_cap, r_eff)
        vis_idx = np.flatnonzero((cheb_mat[i] <= eff_dist_lim) & (cheb_mat[i] > 0))
        if vis_idx.size > 0:
            bonds = ag.bonds
            if vis_idx.size > MAX_OTHERS:
                d_l1 = l1_mat[i, vis_idx].astype(np.float32)
                b_arr = np.array([bonds.get(order[j], 0.0) for j in vis_idx], dtype=np.float32)
                sal = (2.0 / (1.0 + d_l1)
                       + 1.5 * (realms[vis_idx] > ag.realm)
                       + 1.0 * (b_arr > 0.2)
                       + 0.8 * kauras[vis_idx]
                       + 0.5 * chans[vis_idx])
                top_local = np.argpartition(sal, -MAX_OTHERS)[-MAX_OTHERS:]
                # Sort selected by ascending distance so slot 1 is always nearest high-salience neighbor
                sel = vis_idx[top_local]
                sel = sel[np.argsort(l1_mat[i, sel])]
            else:
                sel = vis_idx[np.argsort(l1_mat[i, vis_idx])]

            my_tag = tags[i]
            for k_idx, j in enumerate(sel):
                slot = 1 + k_idx
                E[i, slot, 1] = 1.0
                E[i, slot, 3] = float(dx_mat[i, j]) * inv_vis
                E[i, slot, 4] = float(dy_mat[i, j]) * inv_vis
                E[i, slot, 5] = float(realms[j] - ag.realm) / 4.0
                E[i, slot, 6] = vits_q[j]
                E[i, slot, 8] = w_quals[j]
                E[i, slot, 9] = has_st[j]
                E[i, slot, 10] = chans[j]
                E[i, slot, 11] = kauras[j]
                E[i, slot, 12] = hurts[j]
                E[i, slot, 13] = float(np.clip(bonds.get(order[j], 0.0), -1.0, 1.0))
                E[i, slot, 14] = float(np.abs(tags[j] - my_tag).mean())
                E[i, slot, 15] = 1.0 if realms[j] > ag.realm else (-1.0 if realms[j] < ag.realm else 0.0)
                E[i, slot, 16] = benevs[j]
                E[i, slot, 17] = shields[j]
                mask[i, slot] = False

        # --- Tokens 1+MAX_OTHERS..MAX_ENTITIES-1: Fast vectorized Top-4 resource cells ---
        step = 1 if r_eff <= 10 else 2
        offs = np.arange(-r_eff, r_eff + 1, step, dtype=np.int64)
        if wrap:
            yy_g = (y + offs) % h
            xx_g = (x + offs) % w
            dy_g = offs
            dx_g = offs
        else:
            vy = (y + offs >= 0) & (y + offs < h)
            vx = (x + offs >= 0) & (x + offs < w)
            dy_g = offs[vy]
            dx_g = offs[vx]
            yy_g = y + dy_g
            xx_g = x + dx_g
        if yy_g.size > 0 and xx_g.size > 0:
            sub = score_grid[np.ix_(yy_g, xx_g)]
            flat_sub = sub.ravel()
            k_res = min(MAX_RES, flat_sub.size)
            if k_res > 0:
                top_r = np.argpartition(flat_sub, -k_res)[-k_res:]
                top_r = top_r[np.argsort(-flat_sub[top_r])]
                ncols = xx_g.size
                r_out = 0
                for idx_r in top_r:
                    sc_val = float(flat_sub[idx_r])
                    if sc_val <= 0.0:
                        break
                    ry, rx = divmod(int(idx_r), ncols)
                    gy, gx = int(yy_g[ry]), int(xx_g[rx])
                    if gy == y and gx == x:
                        continue
                    slot = 1 + MAX_OTHERS + r_out
                    E[i, slot, 2] = 1.0
                    E[i, slot, 3] = float(dx_g[rx]) * inv_vis
                    E[i, slot, 4] = float(dy_g[ry]) * inv_vis
                    E[i, slot, 9] = min(2.0, float(st[gy, gx]) / 5.0)
                    E[i, slot, 13] = min(2.0, float(fq[gy, gx]) / 200.0)
                    E[i, slot, 14] = 1.0 if (vein is not None and vein[gy, gx] == 1) else 0.0
                    E[i, slot, 15] = 1.0 if (ore is not None and ore[gy, gx] == 1) else (-1.0 if (hazard is not None and hazard[gy, gx] == 1) else (0.5 if (mist is not None and mist[gy, gx] == 1) else 0.0))
                    E[i, slot, 16] = 1.0 if bool(arts_map.get(gy * w + gx)) else 0.0
                    mask[i, slot] = False
                    r_out += 1

    return E, mask
