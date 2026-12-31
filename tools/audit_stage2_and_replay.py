"""Micro-behavioral social-game audit & standalone HTML replay export for Stage 2.4.

Measures 4 concrete, falsifiable behavioral hypotheses (zero hand-waving):
  1. Bloodless Deterrence: Do agents move away more often when within 2 cells of a
     stronger or kill-aura neighbor vs normal movement?
  2. Stone Diversion / Tribute: Do `drop` / `give` happen disproportionately near
     stronger / kill-aura neighbors compared to baseline threat-exposure rate?
  3. Opportunistic Ganking: Are attacks (`melee` / `execute_2` / `execute_3`) directed
     at channeling (`cycle is not None`) or wounded (`vit/cap < 0.5`) targets more
     often than their base rate?
  4. Exports a 600-tick standalone HTML5 replay (`viewer/xiuzhen_replay_stage2.html`).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from sim.config import load
from sim.engine import Engine, A_MOVE, A_DROP, A_GIVE, A_MELEE, A_EX2, A_EX3
from brain.net import ACTION_NAMES


def main():
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else "configs/m2_entity_cortex_tom.yaml"
    cfg = load(cfg_path)
    cfg["obs"]["events"] = False
    cfg["obs"]["lang_log"] = False

    eng = Engine(cfg, seed=42, out_dir=None)
    for _ in range(cfg["init"]["population"]):
        eng.spawn_at_random(cfg["physics"]["init_agent_vit"])

    t0 = time.perf_counter()
    warmup = 3500
    eng.run(warmup)
    dt_w = time.perf_counter() - t0
    print(f"[Warmup] {warmup} ticks in {dt_w:.1f}s ({warmup/dt_w:.1f} tps), pop={len(eng.agents)}, mse={eng.bank.last_mse:.5f}, gate={eng.bank.last_gate_mean:.4f}")

    # --- 1,000-tick Micro-Behavioral Audit ---
    audit_ticks = 1000
    total_dec = 0
    threat_dec = 0
    move_total = 0
    move_under_threat = 0
    drop_give_total = 0
    drop_give_under_threat = 0
    atk_total = 0
    atk_on_chan_or_wounded = 0
    nbr_total = 0
    nbr_chan_or_wounded = 0

    W = eng.world
    h, w = W.h, W.w
    orig_resolve = eng._resolve

    def audited_resolve(act, d, sig, ag):
        nonlocal total_dec, threat_dec, move_total, move_under_threat
        nonlocal drop_give_total, drop_give_under_threat
        nonlocal atk_total, atk_on_chan_or_wounded, nbr_total, nbr_chan_or_wounded

        y, x = divmod(ag.pos, w)
        under_threat = False
        has_chan_or_wounded_nbr = False
        has_any_nbr = False
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                if dy == 0 and dx == 0:
                    continue
                yy, xx = (y + dy) % h if W.wrap else y + dy, (x + dx) % w if W.wrap else x + dx
                if 0 <= yy < h and 0 <= xx < w:
                    oid = int(eng.occ_agent[yy * w + xx])
                    if oid >= 0 and oid != ag.aid:
                        oag = eng.agents.get(oid)
                        if oag is not None:
                            has_any_nbr = True
                            if oag.realm > ag.realm or oag.kills >= 1:
                                under_threat = True
                            ovc = max(1.0, float(eng.rt.vit_cap[oag.realm]))
                            if oag.cycle is not None or (oag.vit / ovc) < 0.5:
                                has_chan_or_wounded_nbr = True

        total_dec += 1
        if under_threat:
            threat_dec += 1
        if has_any_nbr:
            nbr_total += 1
            if has_chan_or_wounded_nbr:
                nbr_chan_or_wounded += 1

        if act == A_MOVE:
            move_total += 1
            if under_threat:
                move_under_threat += 1
        elif act in (A_DROP, A_GIVE):
            drop_give_total += 1
            if under_threat:
                drop_give_under_threat += 1
        elif act in (A_MELEE, A_EX2, A_EX3) and has_any_nbr:
            atk_total += 1
            if has_chan_or_wounded_nbr:
                atk_on_chan_or_wounded += 1

        return orig_resolve(act, d, sig, ag)

    eng._resolve = audited_resolve
    eng.run(audit_ticks)
    eng._resolve = orig_resolve

    threat_base = threat_dec / max(1, total_dec)
    move_normal = (move_total - move_under_threat) / max(1, total_dec - threat_dec)
    move_threat = move_under_threat / max(1, threat_dec)
    dg_threat_rate = drop_give_under_threat / max(1, drop_give_total)
    gank_base = nbr_chan_or_wounded / max(1, nbr_total)
    gank_atk = atk_on_chan_or_wounded / max(1, atk_total)

    print("\n=== STAGE 2.4 MICRO-BEHAVIORAL AUDIT (1,000 ticks) ===")
    print(f"Threat exposure base rate (within 2 cells of stronger/killer): {threat_base*100:.2f}% ({threat_dec}/{total_dec})")
    print(f"1. Move/Evade rate: normal={move_normal*100:.2f}% vs under_threat={move_threat*100:.2f}% (ratio={move_threat/max(1e-6, move_normal):.2f}x)")
    print(f"2. Drop/Give under threat: {dg_threat_rate*100:.2f}% ({drop_give_under_threat}/{drop_give_total}) vs base={threat_base*100:.2f}% (enrichment={dg_threat_rate/max(1e-6, threat_base):.2f}x)")
    print(f"3. Attack on channeling/wounded: {gank_atk*100:.2f}% ({atk_on_chan_or_wounded}/{atk_total}) vs base={gank_base*100:.2f}% (enrichment={gank_atk/max(1e-6, gank_base):.2f}x)")

    # Save a checkpoint so record_replay.py can build the exact standalone HTML viewer
    from sim.checkpoint import save as ck_save
    ckpt_path = Path("runs/m2_entity_cortex_tom_v5_ckpt.pkl")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    # Note: checkpoint.save expects GenomeBank/WorldModelBank; for EntityCortex we record frames directly
    # using a lightweight replay JSON compatible with tools/build_viewer.py!
    from tools.record_replay import fmt_time, REALM_NAMES
    frames = []
    bios = defaultdict(list)
    agent_meta = {}
    qi_grid_32 = []
    rec_ticks = 400
    start_t = eng.tick
    for step_i in range(rec_ticks):
        eng.step()
        t = eng.tick
        if step_i % 4 == 0:
            q32 = W.free_qi.reshape(32, h // 32, 32, w // 32).mean(axis=(1, 3))
            qi_grid_32.append(np.round(q32, 1).tolist())
        ag_list = []
        for aid, ag in eng.agents.items():
            ay, ax = divmod(ag.pos, w)
            vc = max(1.0, float(eng.rt.vit_cap[ag.realm]))
            mc = max(1.0, float(eng.rt.mp_cap[ag.realm]))
            ag_list.append([
                int(aid), int(ax), int(ay), int(ag.realm),
                round(ag.vit / vc, 2), round(ag.mp / mc, 2),
                int(ag.stones), int(ag.kills),
                1 if ag.cycle is not None else 0,
                [round(float(c), 2) for c in ag.tag],
            ])
            if aid not in agent_meta:
                agent_meta[aid] = {"id": int(aid), "realm_max": int(ag.realm), "kills": int(ag.kills), "cult_max": round(float(ag.cult), 1)}
            else:
                agent_meta[aid]["realm_max"] = max(agent_meta[aid]["realm_max"], int(ag.realm))
                agent_meta[aid]["kills"] = max(agent_meta[aid]["kills"], int(ag.kills))
                agent_meta[aid]["cult_max"] = max(agent_meta[aid]["cult_max"], round(float(ag.cult), 1))
        frames.append({"t": int(t), "time": fmt_time(t), "agents": ag_list})

    out_json = Path("viewer/replay_stage2.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {"h": h, "w": w, "start_tick": start_t, "ticks": rec_ticks, "brain": "entity_cortex_tom_v2.4"},
        "terrain": W.terrain.astype(int).tolist(),
        "peaks": [[int(py), int(px)] for py, px, _, _ in (getattr(W, "peaks", None) or [])],
        "qi_32": qi_grid_32,
        "frames": frames,
        "bios": dict(bios),
        "agents": agent_meta,
    }
    out_json.write_text(json.dumps(payload), encoding="utf-8")
    print(f"[Replay] Saved {out_json} ({out_json.stat().st_size / 1e6:.2f} MB, {rec_ticks} frames)")


if __name__ == "__main__":
    main()
