"""Census + time-series aggregation (spec SSE 10.1).

Every metric in SSE 10.1 is produced here (see CENSUS_FIELDS). Values that are
expensive (Moran's I, DBSCAN) are computed every `heavy_every` censuses to keep
the run fast; they are marked *_sample in the CSV header comment.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from meridian.util import canonical_cycle, seq_str

CENSUS_FIELDS = [
    "tick", "pop", "realm0", "realm1", "realm2", "realm3", "realm4",
    "age_mean", "age_max", "births", "deaths_age", "deaths_melee", "deaths_mi",
    "atk_per_cap_melee", "atk_per_cap_mi",
    "mi_use_share", "mi_R0", "mi_R1", "mi_R2", "mi_D_mean",
    "stone_gini", "free_qi_total", "space_entropy",
    "mofa_index", "gong_species", "gong_top_share",
    "mi_species", "mi_R_mean", "mi_D_avg",
    "cycle_len_mean", "teach_count", "emit_rate",
    "sym0", "sym1", "sym2", "sym3", "sym4", "sym5", "sym6", "sym7",
    "emit_rate_r0", "emit_rate_r1", "emit_rate_r2", "emit_rate_r3", "emit_rate_r4",
    "audio_asym_index", "tag_clusters", "tag_morans_i",
]


class StatsAggregator:
    def __init__(self, engine, out_dir=None):
        self.engine = engine
        self.out_dir = Path(out_dir) if out_dir else None
        if self.out_dir:
            self.out_dir.mkdir(parents=True, exist_ok=True)
        self.census_rows = []
        # lifetime (cumulative) counters -- reports must never read only the last window
        self.cum = Counter()
        # bounded samples + aggregate counters (unbounded lists OOM'd long M2 runs)
        self.gong_closes_all = []
        self.mi_hits_all = []
        self.gong_by_len = Counter()
        self.gong_by_seq = Counter()
        self.mi_by_seq = Counter()
        self.mi_by_R = Counter()
        self._CAP = 20000
        self.sym_counts_all = Counter()
        self.emit_by_realm_all = Counter()
        self.death_by_realm_mode_all = Counter()
        self._reset_window()

    def _reset_window(self):
        self.births = 0
        self.deaths_age = 0
        self.deaths_melee = 0
        self.deaths_mi = 0
        self.melee_atk = 0
        self.mi_casts = 0
        self.teach_count = 0
        self.emit_count = 0
        self.sym_counts = Counter()
        self.emit_by_realm = Counter()
        self.pop_by_realm_ticks = Counter()
        self.gong_closes = []           # (seq, A, L, realm)
        self.mi_hits = []               # (seq, R, D)
        self.interrupts = 0
        self.spray_fails = 0
        self.seq_use = Counter()        # seq -> uses in window
        self.seq_kind_users = defaultdict(lambda: {"gong": 0, "mi": 0, "waste": 0})
        self.lang_rows = []             # (tick, sym, realm, local_qi, n_listeners)
        self._kind_now = getattr(self, "_kind_now", {})   # (len, prefix) -> {node: kind}
        self.audio_pairs = []           # (emitter_realm, listener_realm)
        self._death_by_realm_mode = Counter()

    # -------------------------------------------------------------- per-action
    def on_birth(self, child):
        self.births += 1
        self.cum["births"] += 1

    def on_death(self, ag, mode):
        if mode == "melee":
            self.deaths_melee += 1
        elif mode == "mi":
            self.deaths_mi += 1
        elif mode == "age":
            self.deaths_age += 1
        self._death_by_realm_mode[(ag.realm, mode)] += 1
        self.death_by_realm_mode_all[(ag.realm, mode)] += 1
        self.cum["deaths_" + str(mode)] += 1

    def on_reproduce(self, ag):
        pass

    def on_give(self, a, b):
        self.engine.events.on_give(a, b)

    def on_teach(self, a, b, seq):
        self.teach_count += 1
        self.cum["teach"] += 1

    def on_gong_close(self, ag, seq, A, L):
        self.gong_closes.append((tuple(seq), float(A), int(L), int(ag.realm)))
        self.cum["gong_closes"] += 1
        self.gong_by_len[int(L)] += 1
        self.gong_by_seq[tuple(seq)] += 1
        if len(self.gong_closes_all) < self._CAP:
            self.gong_closes_all.append((tuple(seq), float(A), int(L), int(ag.realm)))
        self.engine.events.on_gong_close(seq, A, ag)

    def on_mi_cast(self, ag, seq, R, dealt, valid, n_hit):
        self.mi_casts += 1
        self.mi_hits.append((tuple(seq), int(R), float(dealt)))
        self.cum["mi_casts"] += 1
        self.mi_by_seq[tuple(seq)] += 1
        self.mi_by_R[int(R)] += 1
        self.cum["mi_damage"] += float(dealt)
        if len(self.mi_hits_all) < self._CAP:
            self.mi_hits_all.append((tuple(seq), int(R), float(dealt)))
        self.seq_kind_users[tuple(seq)]["mi"] += 1

    def on_spray_fail(self):
        self.spray_fails += 1
        self.cum["spray_fail"] += 1

    def on_melee(self, ag, hit):
        self.melee_atk += 1
        self.cum["melee_atk"] += 1
        if hit:
            self.cum["melee_hit"] += 1

    def on_interrupt(self):
        self.interrupts += 1
        self.cum["interrupt"] += 1

    def on_emit(self, ag, sym, _ag_unused=None):
        self.emit_count += 1
        self.sym_counts[int(sym)] += 1
        self.emit_by_realm[int(ag.realm)] += 1
        self.sym_counts_all[int(sym)] += 1
        self.emit_by_realm_all[int(ag.realm)] += 1
        self.cum["emit"] += 1
        e = self.engine
        W = e.world
        y, x = divmod(ag.pos, W.w)
        # listeners within H_hear; record realm pairs for audio asymmetry index
        H = e.rt.hear_radius
        if (self.out_dir is not None and e.cfg["obs"].get("lang_log", True)
                and self.emit_count <= 20000):
            # D-034: 语境字段——发声音是否站在灵潮里、是否正在被打
            in_surge = 0
            for (t0, sy, sx, amt, t1) in getattr(e, "_surges", ()):
                dy = abs(sy - y); dx = abs(sx - x)
                if W.wrap:
                    dy = min(dy, W.h - dy); dx = min(dx, W.w - dx)
                if dy <= 3 and dx <= 3:
                    in_surge = 1
                    break
            self.lang_rows.append((int(e.tick), int(sym), int(ag.realm),
                                   float(W.free_qi[y, x]), int(len(e.agents) - 1),
                                   int(in_surge), int(bool(ag.last_hurt))))

    def on_seq_use(self, seq, gain, label, ag):
        s = tuple(seq)
        self.seq_use[s] += 1
        if label in ("gong", "mi", "outward", "inward", "waste"):
            k = "gong" if label in ("gong", "inward") else ("mi" if label in ("mi", "outward") else "waste")
            self.seq_kind_users[s][k] += 1
        # A/B flip detection (SSE 10.2, M1b-c): topology decides kind, so a flip can
        # only come from the terminal node -- i.e. an edit-distance-1 partner that
        # differs exactly at the last position and holds the opposite kind (D-014).
        kind = ("gong" if label in ("gong", "inward")
                else "mi" if label in ("mi", "outward") else None)
        if kind is not None:
            # index by (length, prefix-without-terminal) so the terminal-node partner
            # lookup is O(1) instead of scanning every sequence ever used (D-014).
            key = (len(s), s[:-1])
            slot = self._kind_now.get(key)
            if slot is None:
                slot = self._kind_now[key] = {}
            slot[int(s[-1])] = kind
            if len(self._kind_now) > 40000:      # keep the recent half
                self._kind_now = dict(list(self._kind_now.items())[20000:])
            self._detect_flip(s, kind, ag)

    def _detect_flip(self, seq, kind, ag):
        """Look for a terminal-node edit-1 partner of the opposite kind (D-014)."""
        slot = self._kind_now.get((len(seq), seq[:-1]))
        if not slot:
            return
        for node, okind in slot.items():
            if okind != kind:
                self.engine.events.on_flip(seq, ag, kind,
                                           mate=tuple(seq[:-1]) + (node,), node=seq[-1])
                return

    def on_breakthrough(self, ag, realm):
        pass

    # --------------------------------------------------------------- census
    def census(self, tick):
        e = self.engine
        W = e.world
        agents = e.agents
        pops = [0] * 5
        ages = []
        cults = []
        vits = []
        stones = []
        for ag in agents.values():
            pops[ag.realm] += 1
            ages.append(ag.age)
            cults.append(ag.cult)
            vits.append(ag.vit)
            stones.append(ag.stones)
        pop = sum(pops)

        # active skill usage this window (from main+explore/buffer executions tracked at use time)
        gong_species = Counter()
        mi_species = Counter()
        mi_Rc = Counter()
        mi_D = []
        gong_users = defaultdict(int)
        mi_users = defaultdict(int)
        for ag in agents.values():
            for i, s in enumerate(ag.skills):
                if s.seq is None:
                    continue
                kind = "gong" if s.seq[0] == s.seq[-1] else "mi"
                key = canonical_cycle(s.seq) if kind == "gong" else tuple(s.seq)
                if kind == "gong":
                    gong_species[key] += 1
                    gong_users[key] += 1
                else:
                    mi_species[key] += 1
                    mi_users[key] += 1
        for (seq, R, D) in self.mi_hits:
            mi_Rc[int(R)] += 1
            mi_D.append(D)
        for (seq, A, L, realm) in self.gong_closes:
            pass
        mi_share = self.mi_casts / max(1, self.melee_atk + self.mi_casts)

        # stone gini
        gini = _gini(np.array(stones) if stones else np.zeros(1))
        free_total = float(W.free_qi.sum())
        total_energy = free_total + sum(vits) + sum(cults) + float(W.stones.sum()) * W.stone_value
        mofa = (sum(vits) + sum(cults)) / max(total_energy, 1e-9)
        ent = _space_entropy(W.free_qi)

        # audio asymmetry: listeners per emitted symbol at their radius vs emitter radius
        asym = self._audio_asym_index()

        n_cycles = [len(s.seq) - 1 for ag in agents.values() for s in ag.skills[:3]
                    if s.seq is not None]
        row = {
            "tick": int(tick),
            "pop": pop,
            "realm0": pops[0], "realm1": pops[1], "realm2": pops[2],
            "realm3": pops[3], "realm4": pops[4],
            "age_mean": float(np.mean(ages)) if ages else 0.0,
            "age_max": float(np.max(ages)) if ages else 0.0,
            "births": self.births,
            "deaths_age": self.deaths_age,
            "deaths_melee": self.deaths_melee,
            "deaths_mi": self.deaths_mi,
            "atk_per_cap_melee": self.melee_atk / max(1, pop) / max(1, self._window_len(tick)),
            "atk_per_cap_mi": self.mi_casts / max(1, pop) / max(1, self._window_len(tick)),
            "mi_use_share": mi_share,
            "mi_R0": mi_Rc.get(0, 0), "mi_R1": mi_Rc.get(1, 0), "mi_R2": mi_Rc.get(2, 0),
            "mi_D_mean": float(np.mean(mi_D)) if mi_D else 0.0,
            "stone_gini": gini,
            "free_qi_total": free_total,
            "space_entropy": ent,
            "mofa_index": mofa,
            "gong_species": len(gong_species),
            "gong_top_share": (max(gong_species.values()) / max(1, pop)) if gong_species else 0.0,
            "mi_species": len(mi_species),
            "mi_R_mean": (sum(k * v for k, v in mi_Rc.items()) / max(1, sum(mi_Rc.values())))
                          if mi_Rc else 0.0,
            "mi_D_avg": float(np.mean(mi_D)) if mi_D else 0.0,
            "cycle_len_mean": float(np.mean(n_cycles)) if n_cycles else 0.0,
            "teach_count": self.teach_count,
            "emit_rate": self.emit_count / max(1, pop) / max(1, self._window_len(tick)),
            # ---- cumulative (lifetime) ledger ----
            "cum_births": self.cum["births"],
            "cum_deaths_age": self.cum["deaths_age"],
            "cum_deaths_melee": self.cum["deaths_melee"],
            "cum_deaths_mi": self.cum["deaths_mi"],
            "cum_melee_atk": self.cum["melee_atk"],
            "cum_mi_casts": self.cum["mi_casts"],
            "cum_teach": self.cum["teach"],
            "cum_emit": self.cum["emit"],
            "cum_interrupt": self.cum["interrupt"],
        }
        for k in range(8):
            row[f"sym{k}"] = self.sym_counts.get(k, 0)
        for r in range(5):
            row[f"emit_rate_r{r}"] = self.emit_by_realm.get(r, 0) / max(1, self._window_len(tick))
        row["audio_asym_index"] = asym
        row["tag_clusters"] = self._tag_clusters()
        row["tag_morans_i"] = self._morans_i()
        self.census_rows.append(row)
        if self.out_dir:
            self._flush_census()
        self._reset_window()

    def _window_len(self, tick):
        every = int(self.engine.cfg["obs"]["census_every"])
        return max(1, min(every, tick))

    def _audio_asym_index(self):
        """High-realm vs low-realm emission listener coverage ratio.

        Coverage = mean #listeners within emitter's H_emit that can *hear* at
        their own H_hear. Since H_hear == H_emit this equals the count of
        agents within the emitter's Chebyshev radius. We approximate it from
        the pop distribution: E[count within R] ~ pop * (2R+1)^2 / size.
        """
        e = self.engine
        W = e.world
        pops = Counter(ag.realm for ag in e.agents.values())
        pop = max(1, len(e.agents))
        if pop < 2:
            return 0.0
        cover = {}
        for r in range(5):
            R = float(e.rt.hear_radius[r])
            cover[r] = pop * ((2 * R + 1) ** 2) / W.size
        hi = [cover[r] for r in (3, 4) if r in pops]
        lo = [cover[r] for r in (0, 1) if r in pops]
        if not hi or not lo:
            return 0.0
        return float(np.mean(hi) / max(1e-9, np.mean(lo)))

    def _tag_clusters(self):
        e = self.engine
        if len(e.agents) < 5:
            return 0
        from sklearn.cluster import DBSCAN  # optional dep
        tags = np.stack([ag.tag for ag in e.agents.values()])
        if tags.shape[0] < 5:
            return 0
        db = DBSCAN(eps=0.15, min_samples=3).fit(tags)
        return int(len(set(db.labels_)) - (1 if -1 in db.labels_ else 0))

    def _morans_i(self):
        e = self.engine
        W = e.world
        if len(e.agents) < 10:
            return 0.0
        positions = {}
        for ag in e.agents.values():
            positions[ag.pos] = ag.tag[0]
        pos = list(positions.keys())
        x = np.array([positions[p] for p in pos])
        n = len(x)
        xm = x - x.mean()
        num = 0.0
        den = float((xm ** 2).sum())
        Wd = 0
        for i, p in enumerate(pos):
            y, xx = divmod(p, W.w)
            for dy, dx in [(-1, 0), (0, 1), (1, 0), (0, -1)]:
                yy, x2 = y + dy, xx + dx
                if W.wrap:
                    yy %= W.h
                    x2 %= W.w
                else:
                    if not (0 <= yy < W.h and 0 <= x2 < W.w):
                        continue
                q = yy * W.w + x2
                if q in positions:
                    num += xm[i] * (positions[q] - x.mean())
                    Wd += 1
        if den == 0 or Wd == 0:
            return 0.0
        return float(n / Wd * num / den)

    def _flush_census(self):
        path = self.out_dir / "census.csv"
        newfile = not path.exists()
        with open(path, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=CENSUS_FIELDS, extrasaction="ignore")
            wr.writeheader()
            for row in self.census_rows:
                wr.writerow(row)

    def lang_log(self, tick):
        """Append language rows to lang.jsonl every census (SSE 10.3 input)."""
        if not self.out_dir or not self.lang_rows:
            return
        if tick % int(self.engine.cfg["obs"]["census_every"]) != 0:
            self.lang_rows = self.lang_rows[-5000:]
            return
        # uniform stride keeps the corpus representative while bounding file size
        cap = int(self.engine.cfg["obs"].get("lang_rows_per_flush", 600))
        rows = self.lang_rows
        if len(rows) > cap:
            step = len(rows) / float(cap)
            rows = [rows[int(i * step)] for i in range(cap)]
        with open(self.out_dir / "lang.jsonl", "a", encoding="utf-8") as f:
            for row in rows:
                t, sym, realm, qi, nlist = row[:5]
                in_surge = row[5] if len(row) > 5 else 0
                hurt = row[6] if len(row) > 6 else 0
                f.write(json.dumps({"t": t, "sym": sym, "realm": realm, "qi": qi,
                                    "n": nlist, "surge": in_surge, "hurt": hurt}) + "\n")
        self.lang_rows = []

    def death_breakdown(self):
        """Near-melee vs mi death ratio per realm (SSE 9 M2e report)."""
        out = {}
        for (realm, mode), c in self.death_by_realm_mode_all.items():
            out.setdefault(f"r{realm}", {})[mode] = c
        return out

    def summary(self):
        if not self.census_rows:
            return {}
        last = self.census_rows[-1]
        return last


def _gini(x):
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2 * (idx * x).sum()) / (n * x.sum()) - (n + 1) / n)


def _space_entropy(fq):
    p = np.asarray(fq, dtype=np.float64).ravel()
    s = p.sum()
    if s <= 0:
        return 0.0
    p = p + 1e-12
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())
