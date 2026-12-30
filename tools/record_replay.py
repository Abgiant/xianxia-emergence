"""Record a compact frame-by-frame replay + rich Chinese seasonal biographies.

Time alignment: 1 tick = 1 quarter (3 months), 4 ticks = 1 year (春/夏/秋/冬).
Supports 128x128 maps and 600-tick spans by downsampling qi to 32x32 every 4 ticks.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from sim.config import load
from sim.engine import Engine, DIRV
from sim.checkpoint import load as ck_load, apply as ck_apply
from meridian.util import kind_of

SEASONS = ["春", "夏", "秋", "冬"]
REALM_NAMES = ["凡人", "炼气期", "筑基期", "金丹期", "元婴期"]


def fmt_time(tick: int) -> str:
    year = tick // 4 + 1
    season = SEASONS[tick % 4]
    return f"第{year}年·{season}"


def record_replay(config_path: str, ckpt_path: str, ticks: int, out_json: str, qi_every: int = 4):
    cfg = load(config_path)
    ck = ck_load(ckpt_path)
    eng = Engine(cfg, ck["seed"], out_dir=None)
    ck_apply(eng, ck)

    W = eng.world
    h, w = W.h, W.w
    start_tick = eng.tick
    cy, cx = h // 2, w // 2

    bios = defaultdict(list)       # aid -> list of {t, time, type, text}
    agent_meta = {}                # aid -> summary dict
    entered_core = set()
    guarded_once = set()
    frames = []

    def _ensure_meta(ag):
        m = agent_meta.get(ag.aid)
        if m is None:
            trait = "自然演化"
            if getattr(eng, "_is_world_model", False) and ag.aid in eng.slot_of:
                dr = eng.bank.drives[eng.slot_of[ag.aid]]
                # Pure descriptive readout of evolved drives (zero effect on simulation)
                if dr[6] > 0.35:
                    trait = "杀伐掠夺型"
                elif dr[2] > 0.45 and dr[5] > 0.15:
                    trait = "稳健闭关型"
                elif dr[2] > 0.45:
                    trait = "苦修破境型"
                elif dr[7] > 0.45:
                    trait = "繁衍宗族型"
                elif dr[8] > 0.35:
                    trait = "游历探秘型"
                else:
                    trait = "平衡生存型"
            m = {
                "aid": ag.aid,
                "parent": ag.parent,
                "gen": ag.gen,
                "trait": trait,
                "tag": [round(float(x), 3) for x in ag.tag],
                "born_tick": int(ag.born_tick),
                "first_seen": int(eng.tick),
                "last_seen": int(eng.tick),
                "max_realm": int(ag.realm),
                "kills": int(ag.kills),
                "mi_casts": 0,
                "teaches": 0,
                "alive_end": True,
            }
            agent_meta[ag.aid] = m
        else:
            m["last_seen"] = int(eng.tick)
            if ag.realm > m["max_realm"]:
                m["max_realm"] = int(ag.realm)
            if ag.kills > m["kills"]:
                m["kills"] = int(ag.kills)
        return m

    for ag in eng.agents.values():
        _ensure_meta(ag)

    tick_fx = []

    orig_spray = eng._spray
    orig_melee = eng._act_melee
    orig_teach = eng._act_teach
    orig_bt = eng._check_breakthrough
    orig_death = eng.stats.on_death
    orig_repro = eng._act_reproduce
    orig_interrupt = eng._interrupt
    orig_pickup = eng._act_pickup
    orig_give = eng._act_give
    orig_consume = eng._act_consume
    orig_new_seq = eng.events.on_new_seq
    orig_complete = eng._complete_cycle
    orig_hurt = eng._hurt

    last_killer_of = {}

    def wrap_hurt(victim, amount, mode, killer=None):
        got = orig_hurt(victim, amount, mode, killer=killer)
        if got > 0 and killer is not None:
            last_killer_of[victim.aid] = int(killer)
        return got

    def wrap_spray(ag, slot, seq, d, L):
        m = _ensure_meta(ag)
        m["mi_casts"] += 1
        y, x = eng._cell(ag)
        dy, dx = DIRV[d]
        ny, nx = (y + dy) % h, (x + dx) % w
        last = seq[-1]
        base_R = eng.M.sprays_radius(last)
        P = eng.cfg["physics"]
        if bool(P.get("dynamic_spray_radius", False)):
            r_bonus = int(ag.realm * float(P.get("realm_radius_step", 0.5)))
            R_max = max(1, base_R + r_bonus)
            scale = 0.5 * (float(np.clip(ag.h[0], -1.0, 1.0)) + 1.0)
            R = 1 + int(round(scale * (R_max - 1)))
        else:
            R = base_R
        before_hurt = {k for k, v in eng.agents.items() if v.last_hurt}
        res = orig_spray(ag, slot, seq, d, L)
        after_hurt = {k for k, v in eng.agents.items() if v.last_hurt}
        n_hit = len(after_hurt - before_hurt)
        tick_fx.append({
            "kind": "mi", "aid": ag.aid, "y": y, "x": x,
            "ny": ny, "nx": nx, "R": int(R), "L": int(L), "hits": n_hit,
        })
        if L >= 5 or n_hit > 0:
            grade = "高品杀招" if L >= 6 else ("中品秘法" if L >= 4 else "低品秘法")
            bios[ag.aid].append({
                "t": eng.tick, "time": fmt_time(eng.tick), "type": "mi",
                "text": f"施展{grade}（{L}步，半径{R}），命中 {n_hit} 人",
            })
        return res

    def wrap_melee(ag, dy, dx):
        nc = eng._neighbor_cell(ag, dy, dx)
        tgt = int(eng._agent_at(*nc)) if nc is not None else -1
        res = orig_melee(ag, dy, dx)
        if tgt >= 0 and nc is not None and ag.last_action_ok:
            y, x = eng._cell(ag)
            tick_fx.append({
                "kind": "melee", "aid": ag.aid, "tgt": tgt,
                "y": y, "x": x, "ny": nc[0], "nx": nc[1],
            })
            if len(bios[ag.aid]) < 50:
                bios[ag.aid].append({
                    "t": eng.tick, "time": fmt_time(eng.tick), "type": "melee",
                    "text": f"与 #{tgt} 近身交锋",
                })
        return res

    def wrap_teach(ag, dy, dx):
        nc = eng._neighbor_cell(ag, dy, dx)
        tgt = int(eng._agent_at(*nc)) if nc is not None else -1
        res = orig_teach(ag, dy, dx)
        if ag.last_action_ok and tgt >= 0:
            _ensure_meta(ag)["teaches"] += 1
            bios[ag.aid].append({
                "t": eng.tick, "time": fmt_time(eng.tick), "type": "teach",
                "text": f"向 #{tgt} 传授功法",
            })
            if tgt in eng.agents:
                _ensure_meta(eng.agents[tgt])
                bios[tgt].append({
                    "t": eng.tick, "time": fmt_time(eng.tick), "type": "learn",
                    "text": f"得 #{ag.aid} 传道授艺",
                })
        return res

    def wrap_pickup(ag):
        res = orig_pickup(ag)
        if ag.last_action_ok:
            bios[ag.aid].append({
                "t": eng.tick, "time": fmt_time(eng.tick), "type": "stone",
                "text": "拾取灵石收入囊中",
            })
        return res

    def wrap_give(ag, dy, dx):
        nc = eng._neighbor_cell(ag, dy, dx)
        tgt = int(eng._agent_at(*nc)) if nc is not None else -1
        res = orig_give(ag, dy, dx)
        if ag.last_action_ok and tgt >= 0:
            bios[ag.aid].append({
                "t": eng.tick, "time": fmt_time(eng.tick), "type": "stone",
                "text": f"赠予 #{tgt} 灵石以结善缘",
            })
            if tgt in eng.agents:
                bios[tgt].append({
                    "t": eng.tick, "time": fmt_time(eng.tick), "type": "stone",
                    "text": f"获 #{ag.aid} 赠予灵石",
                })
        return res

    def wrap_consume(ag):
        res = orig_consume(ag)
        if ag.last_action_ok:
            bios[ag.aid].append({
                "t": eng.tick, "time": fmt_time(eng.tick), "type": "stone",
                "text": "炼化灵石补充灵力",
            })
        return res

    def wrap_new_seq(seq, ag):
        res = orig_new_seq(seq, ag)
        kind_str = "闭环功法" if kind_of(seq) == "inward" else "外放秘法"
        bios[ag.aid].append({
            "t": eng.tick, "time": fmt_time(eng.tick), "type": "insight",
            "text": f"悟出新{kind_str}（{len(seq)-1}步）",
        })
        return res

    def wrap_complete(ag, slot, seq, d, no_outward):
        res = orig_complete(ag, slot, seq, d, no_outward)
        if kind_of(seq) == "inward" and ag.aid not in guarded_once and ag.bonds:
            y, x = eng._cell(ag)
            for oaid, bv in ag.bonds.items():
                if bv > 0.2 and oaid in eng.agents:
                    oy, ox = eng._cell(eng.agents[oaid])
                    dy = min(abs(oy - y), h - abs(oy - y))
                    dx = min(abs(ox - x), w - abs(ox - x))
                    if max(dy, dx) <= 2:
                        guarded_once.add(ag.aid)
                        bios[ag.aid].append({
                            "t": eng.tick, "time": fmt_time(eng.tick), "type": "guard",
                            "text": f"在熟人 #{oaid} 护法下顺利闭关周天",
                        })
                        break
        return res

    def wrap_bt(ag, seq, slot=None):
        r0 = ag.realm
        res = orig_bt(ag, seq, slot=slot)
        if ag.realm > r0:
            _ensure_meta(ag)
            y, x = eng._cell(ag)
            tick_fx.append({"kind": "breakthrough", "aid": ag.aid, "y": y, "x": x, "realm": ag.realm})
            bios[ag.aid].append({
                "t": eng.tick, "time": fmt_time(eng.tick), "type": "breakthrough",
                "text": f"闭关破境！踏入【{REALM_NAMES[ag.realm]}】",
            })
        return res

    def wrap_interrupt(ag, penalty, slot, seq):
        was_chan = (ag.cycle is not None)
        res = orig_interrupt(ag, penalty, slot, seq)
        if was_chan and ag.last_hurt:
            bios[ag.aid].append({
                "t": eng.tick, "time": fmt_time(eng.tick), "type": "interrupt",
                "text": "闭关遭外敌打断，气血反噬受伤",
            })
        return res

    def wrap_death(ag, mode):
        m = _ensure_meta(ag)
        m["alive_end"] = False
        y, x = eng._cell(ag)
        tick_fx.append({"kind": "death", "aid": ag.aid, "y": y, "x": x, "mode": mode})
        killer = last_killer_of.get(ag.aid)
        if killer is not None and killer in agent_meta and mode in ("mi", "melee"):
            agent_meta[killer]["kills"] += 1
            k_tot = agent_meta[killer]["kills"]
            extra = f"【血煞宣告：已斩杀 {k_tot} 人！】" if k_tot >= 3 else ""
            bios[killer].append({
                "t": eng.tick, "time": fmt_time(eng.tick), "type": "kill",
                "text": f"出手斩杀 #{ag.aid}（{REALM_NAMES[ag.realm]}）{extra}",
            })
        reason = {"mi": "陨落于秘法杀招", "melee": "战死于近身搏杀",
                  "age": "寿元耗尽坐化", "skill": "行气走火入魔身亡"}.get(mode, f"陨落({mode})")
        bios[ag.aid].append({
            "t": eng.tick, "time": fmt_time(eng.tick), "type": "death",
            "text": f"在【{REALM_NAMES[ag.realm]}】{reason}（享年 {int(ag.age // 4)} 岁）",
        })
        return orig_death(ag, mode)

    def wrap_repro(ag):
        before = len(eng._pending_births)
        res = orig_repro(ag)
        if len(eng._pending_births) > before:
            child = eng._pending_births[-1]
            _ensure_meta(child)
            bios[ag.aid].append({
                "t": eng.tick, "time": fmt_time(eng.tick), "type": "birth",
                "text": f"诞下后代 #{child.aid}",
            })
            bios[child.aid].append({
                "t": eng.tick, "time": fmt_time(eng.tick), "type": "born",
                "text": f"诞生于世（父辈 #{ag.aid}，第 {child.gen} 代）",
            })
        return res

    eng._hurt = wrap_hurt
    eng._spray = wrap_spray
    eng._act_melee = wrap_melee
    eng._act_teach = wrap_teach
    eng._act_pickup = wrap_pickup
    eng._act_give = wrap_give
    eng._act_consume = wrap_consume
    eng.events.on_new_seq = wrap_new_seq
    eng._complete_cycle = wrap_complete
    eng._check_breakthrough = wrap_bt
    eng._interrupt = wrap_interrupt
    eng.stats.on_death = wrap_death
    eng._act_reproduce = wrap_repro

    # Downsample qi field to 32x32 every `qi_every` ticks
    qh, qw = 32, 32
    bh, bw = max(1, h // qh), max(1, w // qw)
    for step_i in range(ticks):
        tick_fx = []
        eng.step()
        agents_frame = []
        for ag in eng.agents.values():
            _ensure_meta(ag)
            y, x = eng._cell(ag)
            dy = min(abs(y - cy), h - abs(y - cy))
            dx = min(abs(x - cx), w - abs(x - cx))
            if max(dy, dx) <= 10 and ag.aid not in entered_core:
                entered_core.add(ag.aid)
                bios[ag.aid].append({
                    "t": eng.tick, "time": fmt_time(eng.tick), "type": "travel",
                    "text": "游历踏入世界中心主灵脉区",
                })
            vc = max(1.0, float(eng.rt.vit_cap[ag.realm]))
            mc = max(1.0, float(eng.rt.mp_cap[ag.realm]))
            s0 = ag.skills[0].seq
            g_len = (len(s0) - 1) if (s0 is not None and kind_of(s0) == "inward") else 0
            s1 = ag.skills[1].seq
            m_len = (len(s1) - 1) if (s1 is not None and kind_of(s1) != "inward") else 0
            agents_frame.append([
                ag.aid, y, x, ag.realm,
                round(ag.vit / vc, 2),
                round(ag.mp / mc, 2),
                1 if ag.cycle is not None else 0,
                int(ag.age),
                g_len,
                round(float(ag.tag[0]), 2),
                round(float(ag.tag[1]), 2),
                round(float(ag.tag[2]), 2),
                int(ag.kills),
                m_len,
                int(ag.stones),
            ])
        qi_flat = None
        if step_i % qi_every == 0:
            qi_ds = W.free_qi[:qh * bh, :qw * bw].reshape(qh, bh, qw, bw).mean(axis=(1, 3))
            qi_flat = [round(float(v), 1) for v in qi_ds.ravel()]
        frames.append({
            "t": eng.tick,
            "time": fmt_time(eng.tick),
            "qi": qi_flat,
            "agents": agents_frame,
            "fx": tick_fx,
        })

    # Rank interesting protagonists (agents with rich biography & long screen time)
    candidates = []
    for aid, m in agent_meta.items():
        ev_cnt = len(bios.get(aid, []))
        span = m["last_seen"] - m["first_seen"]
        if span >= 30 and ev_cnt >= 3:
            score = ev_cnt * 3 + m["max_realm"] * 20 + m["kills"] * 12 + m["mi_casts"] * 2 + span * 0.1
            candidates.append((score, aid))
    candidates.sort(reverse=True)
    featured = [aid for _, aid in candidates[:50]]

    bio_out = {str(aid): evs[:60] for aid, evs in bios.items() if evs}

    # Collect mountain wall coordinates & spiritual peak coordinates for map rendering
    wall_ys, wall_xs = np.nonzero(W.terrain != 0)
    walls = [[int(y), int(x)] for y, x in zip(wall_ys, wall_xs)]
    peaks = [[int(p[0]), int(p[1])] for p in (getattr(W, "peaks", None) or [])]

    payload = {
        "meta": {
            "h": h, "w": w, "qi_h": qh, "qi_w": qw,
            "start_tick": start_tick, "ticks": ticks,
            "center": [cy, cx],
            "peaks": peaks,
            "walls": walls,
            "realm_names": REALM_NAMES,
            "featured_aids": featured,
        },
        "agents_meta": {str(k): v for k, v in agent_meta.items()},
        "bios": bio_out,
        "frames": frames,
    }

    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    print(f"Saved replay ({len(frames)} frames, {len(agent_meta)} agents, "
          f"{len(featured)} featured protagonists) -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/m2_route_a.yaml")
    ap.add_argument("--ckpt", default="runs/m2_128_s1/final_2000.json.gz")
    ap.add_argument("--ticks", type=int, default=600)
    ap.add_argument("--out", default="viewer/replay_data.json")
    args = ap.parse_args()
    record_replay(args.config, args.ckpt, args.ticks, args.out)


if __name__ == "__main__":
    main()
