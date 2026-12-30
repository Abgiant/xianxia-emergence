"""Event detection -> JSONL stream (spec SSE 10.2)."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from meridian.util import canonical_cycle


class EventLog:
    def __init__(self, engine, out_dir=None):
        self.engine = engine
        self.out_dir = Path(out_dir) if out_dir else None
        if self.out_dir:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self.fh = open(self.out_dir / "events.jsonl", "w", encoding="utf-8")
        else:
            self.fh = None
        self.seen_gong = set()
        self.seen_mi = set()
        self.seen_flip = set()
        self.give_pairs = defaultdict(list)   # (a,b) -> [ticks]
        self.recent_deaths = []
        self._bigbattle_cooldown = 0               # (tick, y, x)
        self.max_realm = 0
        self.signal_by_realm = Counter()
        self.emit_hi_to_lo = 0
        self._gong_users = defaultdict(set)
        self._mi_users = defaultdict(set)

    def _write(self, ev):
        ev.setdefault("t", int(self.engine.tick))
        if self.fh:
            self.fh.write(json.dumps(ev, ensure_ascii=False) + "\n")

    # ---------------------------------------------------------------- emitters
    def on_gong_close(self, seq, A, ag):
        key = canonical_cycle(seq)
        self._gong_users[key].add(ag.aid)
        if key not in self.seen_gong:
            self.seen_gong.add(key)
            self._write({"type": "gong_first_close", "seq": list(seq),
                         "len": len(seq) - 1, "yield": A, "realm": ag.realm})

    def on_mi_first_damage(self, seq, ag, dealt):
        key = tuple(seq)
        self._mi_users[key].add(ag.aid)
        if key not in self.seen_mi:
            self.seen_mi.add(key)
            self._write({"type": "mi_first_damage", "seq": list(seq),
                         "damage": dealt, "realm": ag.realm})

    def on_flip(self, seq, ag, now_kind, mate=None, node=None):
        """SSE 10.2 / 9-M1b(c): the same sequence is a gongfa for A and a mifa for B.

        Because classification is pure topology (n_L == n_0, SSE 5.2), a single
        sequence can never be both.  What can flip is the *terminal node*: teach and
        birth copy with a p=0.05 single-node mutation (SSE 6.2 / 4.5), which is the
        only mechanism by which one holder's copy becomes an open path while the
        other's stays closed.  `mate` is that edit-distance-1 partner and `node`
        the terminal node that changed (D-014).

        `seq`/`now_kind` describe the newly observed sequence, `mate` the partner.
        """
        key = tuple(seq)
        tag = (key, now_kind) if mate is None else (tuple(sorted([key, tuple(mate)])), now_kind)
        if tag in self.seen_flip:
            return
        self.seen_flip.add(tag)
        rec = {"type": "seq_kind_flip", "seq": list(seq), "kind_now": now_kind,
               "aid": ag.aid if ag is not None else None}
        if mate is not None:
            rec["mate_seq"] = list(mate)
            rec["mate_kind"] = "mi" if now_kind == "gong" else "gong"
            rec["terminal_node"] = None if node is None else int(node)
            rec["reason"] = "terminal_node_edit_1"
        self._write(rec)

    def on_breakthrough(self, ag, realm):
        self.max_realm = max(self.max_realm, realm)
        self._write({"type": "breakthrough", "aid": ag.aid, "realm": realm,
                     "cult": ag.cult})

    def on_death(self, ag, mode, killer):
        self._write({"type": "death", "aid": ag.aid, "realm": ag.realm,
                     "mode": mode, "killer": killer, "age": ag.age,
                     "cult": ag.cult})
        W = self.engine.world
        y, x = divmod(ag.pos, W.w)
        self.recent_deaths.append((self.engine.tick, y, x))

    def on_damage(self, victim, attacker, mode, amount):
        if mode == "mi" and attacker is not None:
            # high realm hitting low realm crowd event is detected via spray stats
            pass

    def on_teach(self, a, b, seq):
        self._write({"type": "teach", "from": a.aid, "to": b.aid,
                     "seq": list(seq), "from_realm": a.realm})

    def on_give(self, a, b):
        key = (min(a.aid, b.aid), max(a.aid, b.aid))
        t = self.engine.tick
        self.give_pairs[key].append(t)
        lst = self.give_pairs[key]
        if len(lst) >= 2 and t - lst[0] <= 50:
            self._write({"type": "suspected_trade", "pair": list(key),
                         "ticks": [lst[0], t]})
            self.give_pairs[key] = []

    def on_new_seq(self, seq, ag):
        pass

    def on_surge(self, surges):
        """灵潮事件（D-034）：记录位置与总量，供"声音是否指向灵潮"分析。"""
        for (t0, y, x, amount, t1) in surges:
            self._write({"type": "surge", "tick": int(t0), "y": int(y), "x": int(x),
                         "amount": float(amount), "until": int(t1)})

    def on_intervention(self, n):
        self._write({"type": "extinction_guard", "n": int(n),
                     "intervention": True})

    def on_emit(self, ag, sym):
        pass

    def scan(self, tick):
        """Periodic detectors: 大战 / 氏族 / 末法 / 灵脉 / 灵石集中. """
        e = self.engine
        window = int(e.cfg["obs"].get("event_window", 50))
        # 大战: >=5 deaths within radius 5 in `window` ticks
        self.recent_deaths = [(t, y, x) for (t, y, x) in self.recent_deaths
                              if tick - t <= window]
        if len(self.recent_deaths) >= 5:
            # O(n) binning instead of the old O(n^2) pairwise scan: mass die-offs put
            # thousands of points in the window and the quadratic loop dominated the tick.
            pts = np.array([(y, x) for (_, y, x) in self.recent_deaths], dtype=np.int64)
            W = e.world
            bw = 5
            by = pts[:, 0] % max(W.h, 1) // bw
            bx = pts[:, 1] % max(W.w, 1) // bw
            nb_h = (W.h + bw - 1) // bw
            grid = np.zeros(nb_h * nb_h, dtype=np.int32)
            np.add.at(grid, by * nb_h + bx, 1)
            flagged = bool(grid.max() >= 5)
            if flagged:
                self._write({"type": "big_battle", "deaths": len(self.recent_deaths)})
                self.recent_deaths = []

        # 末法指数 > 0.8 handled in stats; here we check cheaply on census ticks
        every = int(e.cfg["obs"]["census_every"])
        if tick % every == 0 and e.stats.census_rows:
            last = e.stats.census_rows[-1]
            if last["mofa_index"] > 0.8:
                self._write({"type": "mofa_high", "index": last["mofa_index"]})
            # single holder >= 20% of all stones
            stones_on_map = float(e.world.stones.sum())
            holders = [(ag.aid, ag.stones) for ag in e.agents.values() if ag.stones > 0]
            total_stones = stones_on_map + sum(s for _, s in holders)
            if total_stones > 0 and holders:
                aid, s = max(holders, key=lambda t: t[1])
                if s / total_stones >= 0.2:
                    self._write({"type": "stone_hoard", "aid": aid,
                                 "share": s / total_stones})

        # 疑似交易 handled inline via give pairs.
        # 氏族成型：简化规则 -- 同 tag 聚类 >=8 个体且共同祖先 (gen 差 <= 3)（启发式）
        # 见 DECISIONS D-011。每若干普查检测一次。
        if tick % (every * 5) == 0:
            self._detect_clan(tick)

    def _detect_clan(self, tick):
        e = self.engine
        if len(e.agents) < 20:
            return
        parents = Counter()
        for ag in e.agents.values():
            if ag.parent >= 0:
                parents[ag.parent] += 1
        for p, c in parents.items():
            if c >= 8:
                self._write({"type": "clan_formed", "founder": p, "size": c})
                break

    def close(self):
        if self.fh:
            self.fh.close()
            self.fh = None
