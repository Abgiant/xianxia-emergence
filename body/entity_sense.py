"""Entity-Centric local perception builder for the Shared Entity-Transformer Cortex.

Strict information-boundary discipline:
  - Agents ONLY perceive entities within their local vision radius `vis`.
  - Other agents' internal hidden states (MP, private memory, genes) are NEVER exposed.
  - Only physically observable external cues are encoded for other agents:
      relative position, realm difference, coarse injury/HP appearance,
      carrying-stones indicator, channeling (closed-door) flag, kill-aura,
      hurt flag, social bond affinity, and lineage tag distance.
"""
from __future__ import annotations

import numpy as np

MAX_OTHERS = 6
MAX_RES = 3
MAX_ENTITIES = 1 + MAX_OTHERS + MAX_RES  # 10 tokens total: 1 self + 6 others + 3 resources
ENTITY_DIM = 16


def build_entity_sense(engine, order, vis=None):
    """Build per-agent entity token tensors (N, MAX_ENTITIES, ENTITY_DIM) and
    boolean padding masks (N, MAX_ENTITIES) where True = PAD (ignored by attention).
    """
    W = engine.world
    h, w = W.h, W.w
    rt = engine.rt
    n = len(order)
    E = np.zeros((n, MAX_ENTITIES, ENTITY_DIM), dtype=np.float32)
    mask = np.ones((n, MAX_ENTITIES), dtype=np.bool_)  # True = padded/invalid
    if n == 0:
        return E, mask

    if vis is None:
        vis = max(1, int(engine.cfg.get("world", {}).get("entity_vision",
                         engine.cfg.get("world", {}).get("vision", 4))))
    inv_vis = 1.0 / float(vis)
    occ = engine.occ_agent
    fq = W.free_qi
    st = W.stones
    vein = getattr(W, "vein_mask", None)
    wrap = bool(W.wrap)

    # Precompute neighbor offsets inside Manhattan/Chebyshev vision box (excluding (0,0))
    offsets = []
    for dy in range(-vis, vis + 1):
        for dx in range(-vis, vis + 1):
            if dy == 0 and dx == 0:
                continue
            offsets.append((dy, dx, abs(dy) + abs(dx)))
    offsets.sort(key=lambda t: t[2])  # nearest first

    for i, aid in enumerate(order):
        ag = engine.agents[aid]
        y, x = divmod(ag.pos, w)
        vc = max(1.0, float(rt.vit_cap[ag.realm]))
        mc = max(1.0, float(rt.mp_cap[ag.realm]))
        cc = max(1.0, float(rt.carry_cap[ag.realm]))
        life = max(1.0, float(rt.lifespan[ag.realm]))
        nxt_thr = float(rt.cult_threshold[ag.realm + 1]) if ag.realm < 4 else float(rt.cult_threshold[4])
        prog = min(1.0, ag.cult / max(1.0, nxt_thr))

        # --- Token 0: Self ---
        E[i, 0, 0] = 1.0  # is_self
        E[i, 0, 5] = float(ag.realm) / 4.0
        E[i, 0, 6] = min(2.0, ag.vit / vc)
        E[i, 0, 7] = min(2.0, ag.mp / mc)
        E[i, 0, 8] = prog
        E[i, 0, 9] = min(2.0, ag.stones / cc)
        E[i, 0, 10] = 1.0 if ag.cycle is not None else 0.0
        E[i, 0, 11] = min(1.0, float(ag.kills) / 10.0)
        E[i, 0, 12] = 1.0 if ag.last_hurt else 0.0
        E[i, 0, 13] = min(2.0, float(fq[y, x]) / 200.0)
        E[i, 0, 14] = min(1.0, float(ag.age) / life)
        has_gong = 0.5 if ag.skills[0].seq is not None else 0.0
        has_mifa = 0.5 if (ag.skills[1].seq is not None or ag.skills[2].seq is not None) else 0.0
        E[i, 0, 15] = has_gong + has_mifa
        mask[i, 0] = False

        # --- Scan local vision for other agents & top resource cells ---
        n_other = 0
        best_res = []  # (score, dy, dx, qi_val, st_val, is_vein)
        my_tag = ag.tag
        bonds = ag.bonds

        for dy, dx, _dist in offsets:
            yy = y + dy
            xx = x + dx
            if wrap:
                yy %= h
                xx %= w
            elif yy < 0 or yy >= h or xx < 0 or xx >= w:
                continue

            k = yy * w + xx
            oid = int(occ[k])
            if oid >= 0 and oid != aid and n_other < MAX_OTHERS:
                oag = engine.agents.get(oid)
                if oag is not None:
                    slot = 1 + n_other
                    ovc = max(1.0, float(rt.vit_cap[oag.realm]))
                    E[i, slot, 1] = 1.0  # is_other
                    E[i, slot, 3] = dx * inv_vis
                    E[i, slot, 4] = dy * inv_vis
                    E[i, slot, 5] = float(oag.realm - ag.realm) / 4.0
                    # Coarse observable injury appearance (quantized to 4 levels, no exact HP leak)
                    E[i, slot, 6] = np.floor(min(1.0, oag.vit / ovc) * 4.0) / 4.0
                    # Note: E[i, slot, 7] (MP) intentionally left 0.0 (hidden internal state)
                    E[i, slot, 9] = 1.0 if oag.stones > 0 else 0.0
                    E[i, slot, 10] = 1.0 if oag.cycle is not None else 0.0
                    E[i, slot, 11] = min(1.0, float(oag.kills) / 10.0)
                    E[i, slot, 12] = 1.0 if oag.last_hurt else 0.0
                    E[i, slot, 13] = float(np.clip(bonds.get(oid, 0.0), -1.0, 1.0))
                    # Lineage tag L1 distance normalized
                    E[i, slot, 14] = float(np.abs(oag.tag - my_tag).mean())
                    E[i, slot, 15] = 1.0 if oag.realm > ag.realm else (-1.0 if oag.realm < ag.realm else 0.0)
                    mask[i, slot] = False
                    n_other += 1

            # Track high-value local resource cells (stones, veins, or free_qi gradient)
            q_val = float(fq[yy, xx])
            s_val = float(st[yy, xx])
            v_flag = 1.0 if (vein is not None and vein[yy, xx] == 1) else 0.0
            score = q_val / 200.0 + s_val * 0.5 + v_flag * 1.5
            if score > 0.0:
                if len(best_res) < MAX_RES:
                    best_res.append((score, dy, dx, q_val, s_val, v_flag))
                    if len(best_res) == MAX_RES:
                        best_res.sort(key=lambda t: t[0])
                elif score > best_res[0][0]:
                    best_res[0] = (score, dy, dx, q_val, s_val, v_flag)
                    best_res.sort(key=lambda t: t[0])

        # Fill resource tokens (highest score first)
        for r_idx, (_sc, dy, dx, q_val, s_val, v_flag) in enumerate(reversed(best_res)):
            slot = 1 + MAX_OTHERS + r_idx
            E[i, slot, 2] = 1.0  # is_resource
            E[i, slot, 3] = dx * inv_vis
            E[i, slot, 4] = dy * inv_vis
            E[i, slot, 9] = min(2.0, s_val / 5.0)
            E[i, slot, 13] = min(2.0, q_val / 200.0)
            E[i, slot, 14] = v_flag
            mask[i, slot] = False

    return E, mask
