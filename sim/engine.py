"""Simulation engine: tick pipeline (spec SSE 8), physics, actions, deaths, births.

Design notes (see DECISIONS.md):
  * Sense snapshot -> batched forward -> random-order settle on the same snapshot.
  * Every vit loss routes back to the grid cell (SSE 3.5); damage adds to the
    *victim's* cell (SSE 3.4).
  * A skill circulation advances ONE EDGE PER TICK (D-004): the perception vector
    requires persistent 行气 state/progress, and SSE 8 has an explicit
    "phase 6: interrupt check for agents hurt during this tick" which only makes
    sense for multi-tick circulations.
"""
from __future__ import annotations

import numpy as np

from body.sensing import build_sense, IN_DIM
from body.entity_sense import build_entity_sense
from brain.net import GenomeBank, ACTION_NAMES, softmax, sample_rows
from brain.world_model import WorldModelBank, N_OUTCOME
from brain.entity_cortex import EntityCortexBank
from meridian import graph as mgraph
from meridian.util import (kind_of, random_seq, mutate_single_node,
                           explore_mutate, explore_mutate_guided)
from sim.realmtable import RealmTable

A_MOVE, A_REST, A_EX1, A_EX2, A_EX3, A_EXPLORE, A_EBUF, A_MELEE, A_PICK, A_DROP, \
    A_GIVE, A_CONSUME, A_COMPRESS, A_REPRO, A_TEACH = range(15)

DIRV = [(-1, 0), (0, 1), (1, 0), (0, -1)]


class Engine:
    def __init__(self, cfg, seed, world=None, meridian=None, out_dir=None):
        self.cfg = cfg
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.rt = RealmTable(cfg)
        self.K = int(cfg["comm"]["K"])
        self.n_nodes = 12

        if world is None:
            from world.genesis import generate_world
            world = generate_world(cfg, self.rng)
        self.world = world
        if meridian is None:
            meridian = mgraph.generate(self.rng, n=self.n_nodes)
        self.meridian = meridian
        self.M = meridian

        self.agents = {}
        self.slot_of = {}
        self.occ_agent = np.full(world.size, -1, dtype=np.int64)
        self.realm_of_cell = np.full(world.size, -1, dtype=np.int8)
        self.tag_of_cell = np.zeros((world.size, 3), dtype=np.float64)
        self.kill_of_cell = np.zeros(world.size, dtype=np.float64)
        bcfg = cfg["brain"]
        btype = str(bcfg.get("type", "mlp"))
        self._is_entity_cortex = False
        if btype == "entity_cortex":
            self.bank = EntityCortexBank(
                self.K + 1,
                d_model=int(bcfg.get("d_model", 96)),
                nhead=int(bcfg.get("nhead", 4)),
                n_layers=int(bcfg.get("n_layers", 2)),
                d_mem=int(bcfg.get("d_mem", 64)),
                device=bcfg.get("device", "auto"),
                lr=float(bcfg.get("lr", 3e-4)),
                td_gamma=float(bcfg.get("td_gamma", 0.92)),
                causal_l1=float(bcfg.get("causal_l1", 0.01)),
                buffer_size=int(bcfg.get("buffer_size", 16384)),
                batch_size=int(bcfg.get("batch_size", 256)),
                train_every=int(bcfg.get("train_every", 4)),
                tom_enabled=bool(bcfg.get("tom_enabled", False)),
                tom_weight=float(bcfg.get("tom_weight", 0.35)),
                ucb_c=float(bcfg.get("ucb_c", 0.6)),
                rollout_k=int(bcfg.get("rollout_k", 0)),
                rollout_w=float(bcfg.get("rollout_w", 0.5)),
                cf_level=int(bcfg.get("cf_level", 0)),
                inv_vis=1.0 / float(max(1, int(np.max(self.rt.sense_radius)))),
                intent_period=int(bcfg.get("intent_period", 0)),
                intent_strength=float(bcfg.get("intent_strength", 0.18)),
            )
            self._is_world_model = False
            self._is_entity_cortex = True
        elif btype == "world_model":
            self.bank = WorldModelBank(
                IN_DIM, bcfg["hidden1"], self.K + 1,
                init_std=bcfg["init_std"],
                device=bcfg.get("device", "auto"),
                wm_lr=float(bcfg.get("wm_lr", 0.04)),
                td_gamma=float(bcfg.get("td_gamma", 0.92)),
                hysteresis=float(bcfg.get("hysteresis", 0.12)),
            )
            self._is_world_model = True
        else:
            self.bank = GenomeBank(IN_DIM, bcfg["hidden1"], bcfg["hidden2"],
                                   self.K + 1, param_cap=bcfg["param_cap"],
                                   init_std=bcfg["init_std"],
                                   device=bcfg.get("device", "auto"))
            self._is_world_model = False
        self._ec_prev = {}         # aid -> (E_row, mask_row, h_row, y_row, act, dir, p_b_atk)
        self._ec_cycle_start = {}  # aid -> (E_start, mask_start, h_start, y_start, act, dir, p_b_atk)
        self._ec_dead_transitions = []  # list of (slot, ep, mp, hp, pa, pd, dy_dead, pb)
        self._wm_prev = {}  # aid -> (X_row, y_row, act, dir)
        self._wm_cycle_start = {}  # aid -> (X_start, y_start, act_start, dir_start)
        self._hit_score = {}  # aid -> combat hit/kill score this tick
        self._repro_ok = set()  # aids that successfully reproduced this tick
        self.next_aid = 0
        self.tick = 0
        self.heard = []
        self._surges = []
        self.hall_of_fame = []
        self.interventions = 0
        self.dead_this_tick = []
        self._queued_deaths = set()
        self._pending_births = []
        self._cue_hurt = set()
        self._last_act = {}
        self._pred_cd = {}

        from obs.stats import StatsAggregator
        from obs.events import EventLog
        from obs.selfcheck import SelfCheck
        self.stats = StatsAggregator(self, out_dir)
        self.events = EventLog(self, out_dir)
        self.selfcheck = SelfCheck(self)

    # ------------------------------------------------------------------ basics
    def net_params_count(self):
        return self.bank.count_params()

    def realm_arr_for(self, order):
        return np.array([self.agents[a].realm for a in order], dtype=np.int64)

    def tag_arr_for(self, order):
        return np.array([self.agents[a].tag for a in order], dtype=np.float64)

    # ---------------------------------------------------------------- spawning
    def spawn(self, pos, vit, tag=None, parent=-1, gen=0, network_src=None,
              network_slot=None, skills=None, cult=0.0, realm=0):
        from body.agent import Agent
        aid = self.next_aid
        self.next_aid += 1
        ag = Agent(aid, pos, vit, cult=cult, realm=realm, tag=tag, parent=parent, gen=gen)
        if network_slot is None:
            if network_src is not None:
                network_slot = self.bank.clone_mutated(
                    network_src, self.rng, self.cfg["brain"]["mutate_p"],
                    self.cfg["brain"]["mutate_sigma"])
            else:
                network_slot = self.bank.new_random(self.rng)
        self.slot_of[aid] = network_slot
        if skills is not None:
            ag.skills = skills
        self.agents[aid] = ag
        W = self.world
        W.occ[pos] = aid
        self.occ_agent[pos] = aid
        self._cell_meta_update(ag)
        W.mark_active(*divmod(pos, W.w), self.tick)
        return ag

    def spawn_at_random(self, vit, prefer_qi=False, tag=None, network_src=None,
                        skills=None, cult=0.0, realm=0):
        W = self.world
        excl_r = float(self.cfg["world"].get("center_exclude_r", 0) or 0)
        cy, cx = W.h // 2, W.w // 2
        pos = None
        for _ in range(4000):
            if prefer_qi:
                best_q = -1.0
                for _ in range(20):
                    k = int(self.rng.integers(0, W.size))
                    if W.terrain.ravel()[k] == 0 and self.occ_agent[k] < 0:
                        if excl_r > 0:
                            yy, xx = divmod(k, W.w)
                            dy = min(abs(yy - cy), W.h - abs(yy - cy)) if W.wrap else abs(yy - cy)
                            dx = min(abs(xx - cx), W.w - abs(xx - cx)) if W.wrap else abs(xx - cx)
                            if max(dy, dx) <= excl_r:
                                continue
                        q = W.free_qi.ravel()[k]
                        if q > best_q:
                            best_q = q
                            pos = k
                if pos is not None:
                    break
            else:
                y = int(self.rng.integers(0, W.h))
                x = int(self.rng.integers(0, W.w))
                if excl_r > 0:
                    dy = min(abs(y - cy), W.h - abs(y - cy)) if W.wrap else abs(y - cy)
                    dx = min(abs(x - cx), W.w - abs(x - cx)) if W.wrap else abs(x - cx)
                    if max(dy, dx) <= excl_r:
                        continue
                k = y * W.w + x
                if W.terrain.ravel()[k] == 0 and self.occ_agent[k] < 0:
                    pos = k
                    break
        if pos is None:
            return None
        y, x = divmod(pos, W.w)
        take = min(vit, W.free_qi[y, x])
        W.free_qi[y, x] -= take
        return self.spawn(pos, take, tag=tag, network_src=network_src,
                          skills=skills, cult=cult, realm=realm)

    # -------------------------------------------------------------- tick driver
    def step(self):
        W = self.world
        P = self.cfg["physics"]

        # 1. environment
        # 灵脉涌出 (D-028): a declared source term, booked in the audit ledger.
        rate = float(self.cfg["world"].get("regen_per_tick", 0.0) or 0.0)
        if rate > 0.0:
            every = int(self.cfg["world"].get("regen_every", 1) or 1)
            if self.tick % every == 0:
                self.selfcheck.on_source(W.regen_source(rate * every))
        # 世界中心灵眼与外围盆地微弱灵眼（5 大山谷各自成一方势力，中心最富）
        eye_rate = float(self.cfg["world"].get("center_eye_rate", 0.0) or 0.0)
        if eye_rate > 0.0:
            cy, cx = W.h // 2, W.w // 2
            if W.terrain[cy, cx] == 0:
                W.free_qi[cy, cx] += eye_rate
                self.selfcheck.on_source(eye_rate)
        b_eye = float(self.cfg["world"].get("basin_eye_rate", 0.0) or 0.0)
        if b_eye > 0.0 and getattr(W, "peaks", None):
            cy, cx = W.h // 2, W.w // 2
            for py, px, _amp, _sig in W.peaks:
                if (py, px) != (cy, cx) and W.terrain[py, px] == 0:
                    W.free_qi[py, px] += b_eye
                    self.selfcheck.on_source(b_eye)
        # 捕食者/狂暴个体维持（24x24 恐惧语言实验用）
        if bool(self.cfg.get("predator", {}).get("enabled", False)):
            self._ensure_predators()
        # 灵潮 (D-034): every `surge_every` ticks a few ephemeral qi bursts appear.
        # This is what makes a *shout* worth anything: the good spot is temporary,
        # local, and invisible from far away (vision is 3 cells, sound is farther).
        sc = self.cfg["world"].get("surges") or {}
        every = int(sc.get("every", 0) or 0)
        if every > 0 and self.tick % every == 0:
            n = int(sc.get("count", 1))
            amt = float(sc.get("amount", 400.0))
            sig = float(sc.get("sigma", 2.0))
            life = int(sc.get("lifetime", every))
            for _ in range(n):
                k = int(self.rng.integers(0, W.size))
                if W.terrain.ravel()[k] != 0:
                    continue
                y, x = divmod(k, W.w)
                made = W.surge(y, x, amt, sig)
                if made > 0:
                    self.selfcheck.on_source(made)
                    self._surges.append((self.tick, y, x, made, self.tick + life))
            self._surges = [t for t in self._surges if t[4] > self.tick]
            self.events.on_surge(self._surges[-n:]) if n else None
        if W.regen_to is not None:
            every = int(W.regen_every or 1)
            if self.tick % every == 0:
                W.free_qi[:] = W.regen_to
        W.diffuse_step(alpha=P["alpha"])
        W.crystallize(t_crys=P["t_crys"], stone_value=P["stone_value"])

        # 2. sense snapshot (identical world state for all)
        #    The audio block reads last tick's emissions, so the buffer must be cleared
        #    only AFTER the snapshot is built (D-033). Clearing it at the end of the
        #    step -- as it was -- meant every snapshot saw an empty buffer: emitters
        #    paid emit_cost, receivers heard silence, and the channel had no effect.
        order = list(self.agents.keys())
        if self._is_entity_cortex:
            E, emask = build_entity_sense(self, order)
            self.heard = []
            slots_now = np.array([self.slot_of[a] for a in order], dtype=np.int64) if order else np.zeros(0, dtype=np.int64)
            h_before = self.bank.h_priv[slots_now].copy() if len(order) else np.zeros((0, self.bank.d_mem), dtype=np.float32)
            legal_now = self._compute_legal_mask(order)
            acts, dirs, sigs = self._decide_entity(order, E, emask, legal_now)
            pb_now = self.bank.last_p_b_atk[slots_now].copy() if len(order) else np.zeros(0, dtype=np.float32)
            y_now = self._outcome_matrix(order)
            self._hit_score.clear()
            self._repro_ok.clear()
            l_slots, l_ep, l_mp, l_hp, l_en, l_mn, l_hn, l_acts, l_dirs, l_dy, l_done, l_legn, l_pb = (
                [], [], [], [], [], [], [], [], [], [], [], [], []
            )
            next_prev = {}
            for i, aid in enumerate(order):
                ag = self.agents[aid]
                if ag.cycle is not None:
                    if aid not in self._ec_cycle_start and aid in self._ec_prev:
                        self._ec_cycle_start[aid] = self._ec_prev[aid]
                    continue
                if aid in self._ec_cycle_start:
                    ep, mp, hp, yp, pa, pd, pb_p = self._ec_cycle_start.pop(aid)
                    l_slots.append(self.slot_of[aid])
                    l_ep.append(ep); l_mp.append(mp); l_hp.append(hp)
                    l_en.append(E[i]); l_mn.append(emask[i]); l_hn.append(h_before[i])
                    l_acts.append(pa); l_dirs.append(pd)
                    dy_row = y_now[i] - yp
                    dy_row[5] = y_now[i, 5]; dy_row[6] = y_now[i, 6]; dy_row[7] = y_now[i, 7]
                    l_dy.append(dy_row)
                    l_done.append(0.0); l_legn.append(legal_now[i]); l_pb.append(pb_p)
                elif aid in self._ec_prev:
                    ep, mp, hp, yp, pa, pd, pb_p = self._ec_prev[aid]
                    l_slots.append(self.slot_of[aid])
                    l_ep.append(ep); l_mp.append(mp); l_hp.append(hp)
                    l_en.append(E[i]); l_mn.append(emask[i]); l_hn.append(h_before[i])
                    l_acts.append(pa); l_dirs.append(pd)
                    dy_row = y_now[i] - yp
                    dy_row[5] = y_now[i, 5]; dy_row[6] = y_now[i, 6]; dy_row[7] = y_now[i, 7]
                    l_dy.append(dy_row)
                    l_done.append(0.0); l_legn.append(legal_now[i]); l_pb.append(pb_p)
                next_prev[aid] = (E[i], emask[i], h_before[i], y_now[i], int(acts[i]), int(dirs[i]), float(pb_now[i]))
            # Include terminal death transitions from last tick so cortex learns fatal risks!
            if self._ec_dead_transitions:
                ones_leg = np.ones(15, dtype=np.bool_)
                for d_slot, ep, mp, hp, pa, pd, dy_dead, pb_p in self._ec_dead_transitions:
                    l_slots.append(d_slot)
                    l_ep.append(ep); l_mp.append(mp); l_hp.append(hp)
                    l_en.append(ep); l_mn.append(mp); l_hn.append(hp)
                    l_acts.append(pa); l_dirs.append(pd)
                    l_dy.append(dy_dead)
                    l_done.append(1.0); l_legn.append(ones_leg); l_pb.append(pb_p)
                self._ec_dead_transitions.clear()
            if l_slots:
                self.bank.learn_step(
                    np.array(l_slots, dtype=np.int64),
                    np.asarray(l_ep, dtype=np.float32),
                    np.asarray(l_mp, dtype=np.bool_),
                    np.asarray(l_hp, dtype=np.float32),
                    np.array(l_acts, dtype=np.int64),
                    np.array(l_dirs, dtype=np.int64),
                    np.asarray(l_dy, dtype=np.float32),
                    np.asarray(l_en, dtype=np.float32),
                    np.asarray(l_mn, dtype=np.bool_),
                    np.asarray(l_hn, dtype=np.float32),
                    done=np.asarray(l_done, dtype=np.float32),
                    next_legal=np.asarray(l_legn, dtype=np.bool_),
                    p_b_atk=np.asarray(l_pb, dtype=np.float32),
                )
            self._ec_prev = next_prev
        else:
            X = build_sense(self, order)
            self.heard = []

            # 3. batched forward + sampling
            acts, dirs, sigs = self._decide(order, X)

        # World Model lifetime online learning with delayed credit for multi-tick channeling
        if self._is_world_model:
            y_now = self._outcome_matrix(order)
            self._hit_score.clear()
            self._repro_ok.clear()
            l_slots, l_xp, l_xn, l_acts, l_dirs, l_dy = [], [], [], [], [], []
            next_prev = {}
            for i, aid in enumerate(order):
                ag = self.agents[aid]
                if ag.cycle is not None:
                    # Still mid-channeling: preserve the initiating decision for delayed credit
                    if aid not in self._wm_cycle_start and aid in self._wm_prev:
                        self._wm_cycle_start[aid] = self._wm_prev[aid]
                    continue
                # Channeling just finished or aborted -> credit the initiating action!
                if aid in self._wm_cycle_start:
                    xp, yp, pa, pd = self._wm_cycle_start.pop(aid)
                    l_slots.append(self.slot_of[aid])
                    l_xp.append(xp)
                    l_xn.append(X[i])
                    l_acts.append(pa)
                    l_dirs.append(pd)
                    dy_row = y_now[i] - yp
                    dy_row[5] = y_now[i, 5]  # instant hurt signal
                    dy_row[6] = y_now[i, 6]  # instant combat hit signal
                    dy_row[7] = y_now[i, 7]  # instant reproduction signal
                    l_dy.append(dy_row)
                elif aid in self._wm_prev:
                    xp, yp, pa, pd = self._wm_prev[aid]
                    l_slots.append(self.slot_of[aid])
                    l_xp.append(xp)
                    l_xn.append(X[i])
                    l_acts.append(pa)
                    l_dirs.append(pd)
                    dy_row = y_now[i] - yp
                    dy_row[5] = y_now[i, 5]
                    dy_row[6] = y_now[i, 6]
                    dy_row[7] = y_now[i, 7]
                    l_dy.append(dy_row)
                next_prev[aid] = (X[i].astype(np.float32), y_now[i], int(acts[i]), int(dirs[i]))
            if l_slots:
                self.bank.learn_step(
                    np.array(l_slots, dtype=np.int64),
                    np.asarray(l_xp, dtype=np.float32),
                    np.array(l_acts, dtype=np.int64),
                    np.array(l_dirs, dtype=np.int64),
                    np.asarray(l_dy, dtype=np.float32),
                    np.asarray(l_xn, dtype=np.float32),
                )
            self._wm_prev = next_prev

        # clear per-tick flags AFTER the snapshot read them
        self._cue_hurt.clear()
        for a in order:
            ag = self.agents[a]
            if ag.last_hurt:
                self._cue_hurt.add(a)
            ag.last_hurt = False
            ag.buffer_new = False

        # 4. random-order settle on the snapshot
        dead_ids = set()
        for p in self.rng.permutation(len(order)):
            aid = order[int(p)]
            ag = self.agents.get(aid)
            if ag is None:
                continue
            if aid in self._queued_deaths or ag.vit <= 1e-9:
                continue  # the dead do not act (prevents qi creation from over-dying)
            self._resolve(int(acts[p]), int(dirs[p]), int(sigs[p]), ag)

        # 5. metabolism
        self._metabolism()

        # 6. interrupt check: agents hurt this tick and mid-circulation (SSE 8.6)
        self._hurt_interrupts()

        # 7. deaths
        self._death_settle()
        # 8. births
        self._process_births()
        # 9. logs/events
        self.tick += 1
        if self.cfg["obs"].get("events", True):
            self.events.scan(self.tick)
        # flush the language rows BEFORE the census resets the window buffers
        if self.cfg["obs"].get("lang_log", True):
            self.stats.lang_log(self.tick)
        if self.tick % int(self.cfg["obs"]["census_every"]) == 0:
            self.stats.census(self.tick)
        self.selfcheck.maybe_check(self.tick)
        return self.tick

    def run(self, ticks, on_tick=None):
        for _ in range(int(ticks)):
            self.step()
            if on_tick is not None:
                on_tick(self)

    # ------------------------------------------------------------------ decide
    def _outcome_matrix(self, order):
        """Compact 7-dim physical state vector y_t for World Model causality learning:
        [vit/vit_cap, mp/mp_cap, cult_prog, local_qi/500, stones/carry_cap, -hurt, hit_score]."""
        n = len(order)
        Y = np.zeros((n, N_OUTCOME), dtype=np.float32)
        W = self.world
        rt = self.rt
        for i, aid in enumerate(order):
            ag = self.agents[aid]
            y, x = divmod(ag.pos, W.w)
            vc = max(1.0, float(rt.vit_cap[ag.realm]))
            mc = max(1.0, float(rt.mp_cap[ag.realm]))
            cc = max(1.0, float(rt.carry_cap[ag.realm]))
            nxt_thr = float(rt.cult_threshold[ag.realm + 1]) if ag.realm < 4 else float(rt.cult_threshold[4])
            v_ratio = min(2.0, ag.vit / vc)
            # Low-HP cellular urgency cliff when vit drops below 30%
            Y[i, 0] = v_ratio - (1.5 * max(0.0, 0.30 - v_ratio))
            Y[i, 1] = min(2.0, ag.mp / mc)
            Y[i, 2] = ag.cult / max(1.0, nxt_thr) + float(ag.realm)
            Y[i, 3] = min(2.0, float(W.free_qi[y, x]) / 500.0)
            Y[i, 4] = min(2.0, ag.stones / cc)
            Y[i, 5] = -1.0 if ag.last_hurt else 0.0
            Y[i, 6] = min(2.5, float(self._hit_score.get(aid, 0.0)))
            Y[i, 7] = 1.0 if aid in self._repro_ok else 0.0
        return Y

    def _compute_legal_mask(self, order):
        """Return (N, 15) boolean mask where True = physically legal action."""
        n = len(order)
        legal = np.ones((n, 15), dtype=np.bool_)
        if n == 0:
            return legal
        W = self.world
        P = self.cfg["physics"]
        repro_min = float(P["reproduce_min_vit"])
        comp_in = float(P["compress_in"])
        for i, aid in enumerate(order):
            ag = self.agents[aid]
            y, x = divmod(ag.pos, W.w)
            vc = float(self.rt.vit_cap[ag.realm])
            mc = float(self.rt.mp_cap[ag.realm])
            if ag.vit >= vc * 0.95 and (not bool(P.get("separate_mp", False)) or ag.mp >= mc * 0.95):
                legal[i, A_REST] = False
            if ag.skills[0].seq is None:
                legal[i, A_EX1] = False
            if ag.skills[1].seq is None:
                legal[i, A_EX2] = False
            if ag.skills[2].seq is None:
                legal[i, A_EX3] = False
            if ag.skills[4].seq is None:
                legal[i, A_EBUF] = False
            has_art = bool(W.artifacts.get(ag.pos)) and (
                ag.weapon is None or ag.spare_weapon is None
                or max(a["q"] for a in W.artifacts[ag.pos]) > ag.weapon["q"]
            )
            if (W.stones[y, x] <= 0 or ag.stones >= int(self.rt.carry_cap[ag.realm])) and not has_art:
                legal[i, A_PICK] = False
            if ag.stones <= 0:
                legal[i, A_DROP] = False
                if ag.spare_weapon is None:
                    legal[i, A_GIVE] = False
                legal[i, A_CONSUME] = False
            elif bool(P.get("separate_mp", False)) and ag.mp >= mc * 0.90:
                legal[i, A_CONSUME] = False
            # Dynamic compress/forge legality
            if bool(P.get("forging_enabled", False)) and W.ore_mask[y, x] == 1:
                e_art = float(P.get("artifact_energy", 80.0))
                ov = float(P.get("forge_overhead", 80.0)) * (1.0 - float(P.get("forge_max_saving", 0.75)) * ag.forge_prof)
                if W.free_qi[y, x] + ag.mp < e_art + ov:
                    legal[i, A_COMPRESS] = False
            else:
                s_val = float(P["stone_value"])
                c_save = float(P.get("compress_max_saving", 0.0))
                c_need = s_val + (comp_in - s_val) * (1.0 - c_save * ag.compress_prof)
                if W.free_qi[y, x] < c_need:
                    legal[i, A_COMPRESS] = False
            if ag.vit < repro_min:
                legal[i, A_REPRO] = False
            has_adj_agent = False
            has_adj_vein = False
            for dy, dx in DIRV:
                nc = self._neighbor_cell(ag, dy, dx)
                if nc is not None:
                    if self._agent_at(*nc) >= 0:
                        has_adj_agent = True
                    if W.vein_mask[nc[0], nc[1]] == 1:
                        has_adj_vein = True
            if not has_adj_agent:
                legal[i, A_GIVE] = False
                legal[i, A_TEACH] = False
                if not has_adj_vein:
                    legal[i, A_MELEE] = False
            elif ag.skills[0].seq is None:
                legal[i, A_TEACH] = False
        return legal

    def _affordance_mask(self, order, a_log):
        """Mask out physically impossible/empty no-op actions (e.g. empty skill slot,
        consuming 0 stones) so the World Model chooses among real physical actions."""
        legal = self._compute_legal_mask(order)
        a_log[~legal] = -1e9

    def _decide(self, order, X):
        n = len(order)
        if n == 0:
            z = np.zeros(0, dtype=np.int64)
            return z, z, z
        slots = np.array([self.slot_of[a] for a in order], dtype=np.int64)
        a_log, d_log, s_log, mem = self.bank.forward(slots, X.astype(np.float32))
        if self._is_world_model:
            self._affordance_mask(order, a_log)
        tau = float(self.cfg["brain"]["tau"])
        if bool(self.cfg["brain"].get("argmax", False)):
            acts = np.argmax(a_log, axis=1)
            dirs = np.argmax(d_log, axis=1)
            sigs = np.argmax(s_log, axis=1)
        else:
            acts = sample_rows(softmax(a_log / tau), self.rng)
            dirs = sample_rows(softmax(d_log / tau), self.rng)
            sigs = sample_rows(softmax(s_log / tau), self.rng)
        for i, a in enumerate(order):
            self.agents[a].h = mem[i].astype(np.float64)
        allowed = self.cfg["actions"].get("allowed")
        allowed_idx = {ACTION_NAMES.index(x) for x in allowed} if allowed else set(range(15))
        if not self.cfg["actions"].get("allow_melee", True):
            allowed_idx.discard(A_MELEE)
        for i in range(n):
            if int(acts[i]) not in allowed_idx:
                acts[i] = A_REST
        return acts, dirs, sigs

    def _decide_entity(self, order, E, emask, legal_mask=None):
        n = len(order)
        if n == 0:
            z = np.zeros(0, dtype=np.int64)
            return z, z, z
        slots = np.array([self.slot_of[a] for a in order], dtype=np.int64)
        if legal_mask is None:
            legal_mask = self._compute_legal_mask(order)
        a_log, d_log_move, s_log, mem = self.bank.forward_batch(slots, E, emask, legal_mask=legal_mask)
        d_log_int = getattr(self.bank, "last_d_log_int", d_log_move)
        st_log = getattr(self.bank, "last_stance_log", None)
        tau = float(self.cfg["brain"]["tau"])
        if bool(self.cfg["brain"].get("argmax", False)):
            acts = np.argmax(a_log, axis=1)
            d_eff = np.where((acts == A_MOVE)[:, None], d_log_move, d_log_int)
            dirs = np.argmax(d_eff, axis=1)
            sigs = np.argmax(s_log, axis=1)
            stances = np.argmax(st_log, axis=1) if (st_log is not None and len(st_log) == n) else np.zeros(n, dtype=np.int64)
        else:
            acts = sample_rows(softmax(a_log / tau), self.rng)
            d_eff = np.where((acts == A_MOVE)[:, None], d_log_move, d_log_int)
            dirs = sample_rows(softmax(d_eff / tau), self.rng)
            sigs = sample_rows(softmax(s_log / tau), self.rng)
            stances = sample_rows(softmax(st_log / max(tau, 0.15)), self.rng) if (st_log is not None and len(st_log) == n) else np.zeros(n, dtype=np.int64)
        use_shield = bool(self.cfg["physics"].get("active_shield_enabled", False))
        for i, a in enumerate(order):
            ag_i = self.agents[a]
            ag_i.h = mem[i].astype(np.float64)
            if use_shield:
                ag_i.shield_on = bool(stances[i] == 1 and ag_i.mp > 1e-9)
        allowed = self.cfg["actions"].get("allowed")
        allowed_idx = {ACTION_NAMES.index(x) for x in allowed} if allowed else set(range(15))
        if not self.cfg["actions"].get("allow_melee", True):
            allowed_idx.discard(A_MELEE)
        for i in range(n):
            if int(acts[i]) not in allowed_idx:
                acts[i] = A_REST
        return acts, dirs, sigs

    # --------------------------------------------------------------- resolving
    def _ensure_predators(self):
        pcfg = self.cfg.get("predator", {})
        want = int(pcfg.get("count", 1))
        cur = [ag for ag in self.agents.values() if ag.is_predator]
        for ag in cur:
            ag.age = 0.0
            cap = float(self.rt.vit_cap[ag.realm])
            if ag.vit < cap:
                add = cap - ag.vit
                ag.vit = cap
                self.selfcheck.on_source(add)
        while len(cur) < want:
            ag = self.spawn_at_random(float(self.rt.vit_cap[0]), tag=np.array([1.0, 0.0, 0.0]))
            if ag is None:
                break
            ag.is_predator = True
            ag.tag = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            self._cell_meta_update(ag)
            cur.append(ag)

    def _resolve_predator(self, ag):
        pcfg = self.cfg.get("predator", {})
        cd = int(self._pred_cd.get(ag.aid, 0))
        if cd > 0:
            self._pred_cd[ag.aid] = cd - 1
            return
        W = self.world
        y, x = self._cell(ag)
        best_d = 1e9
        best_dy, best_dx = 0, 0
        for other in self.agents.values():
            if other.is_predator or other.aid == ag.aid:
                continue
            oy, ox = self._cell(other)
            dy = oy - y
            dx = ox - x
            if W.wrap:
                if abs(dy) > W.h // 2:
                    dy = dy - np.sign(dy) * W.h
                if abs(dx) > W.w // 2:
                    dx = dx - np.sign(dx) * W.w
            dist = abs(dy) + abs(dx)
            if dist < best_d:
                best_d = dist
                best_dy, best_dx = dy, dx
        if best_d == 1:
            # 紧邻普通小人，直接挥刀/近战攻击
            for dd, (vdy, vdx) in enumerate(DIRV):
                if vdy == int(np.sign(best_dy)) and vdx == int(np.sign(best_dx)):
                    dmg = float(pcfg.get("melee_dmg", 45.0))
                    nc = self._neighbor_cell(ag, vdy, vdx)
                    if nc is not None:
                        tgt = int(self._agent_at(*nc))
                        if tgt >= 0 and tgt in self.agents:
                            target = self.agents[tgt]
                            rest_mult = float(pcfg.get("rest_vuln_mult", 1.0))
                            if rest_mult != 1.0 and self._last_act.get(target.aid, A_REST) == A_REST:
                                dmg *= rest_mult
                            herd_def = float(pcfg.get("herd_defense", 0.0))
                            if herd_def > 0.0:
                                allies = 0
                                for ady, adx in DIRV:
                                    anc = self._neighbor_cell(target, ady, adx)
                                    if anc is not None:
                                        aaid = int(self._agent_at(*anc))
                                        if aaid >= 0 and aaid in self.agents and not self.agents[aaid].is_predator:
                                            allies += 1
                                if allies > 0:
                                    dmg *= max(0.4, 1.0 - herd_def * allies)
                            got = self._hurt(target, dmg, "melee", killer=ag.aid)
                            if got > 0:
                                self.events.on_damage(target, ag, "melee", got)
                            self._pred_cd[ag.aid] = int(pcfg.get("attack_cooldown", 0))
                    return
        # 否则朝最近小人移动一格
        cands = []
        if abs(best_dy) >= abs(best_dx) and best_dy != 0:
            cands.append((int(np.sign(best_dy)), 0))
        if best_dx != 0:
            cands.append((0, int(np.sign(best_dx))))
        if best_dy != 0:
            cands.append((int(np.sign(best_dy)), 0))
        if not cands:
            cands = [DIRV[int(self.rng.integers(0, 4))]]
        for vdy, vdx in cands:
            nc = self._neighbor_cell(ag, vdy, vdx)
            if nc is not None and self._agent_at(*nc) < 0:
                self._act_move(ag, vdy, vdx)
                return

    def _resolve(self, a, d, s, ag):
        if ag.is_predator:
            self._resolve_predator(ag)
            return
        self._last_act[ag.aid] = a
        if ag.cycle is not None:
            # 闭关修炼中：身体不可移动或发起其他物理动作，继续引导周天
            ag.cycle["step"] += 1
            ag.last_action_ok = True
            if ag.cycle["step"] >= int(ag.cycle.get("total_ticks", 1)):
                cyc = ag.cycle
                ag.cycle = None
                no_outward = bool(self.cfg["actions"].get("no_outward", False))
                self._complete_cycle(ag, ag.skills[cyc["slot"]], cyc["seq"], d, no_outward)
            if ag.vit <= 1e-9:
                ag.vit = 0.0
                self._queue_death(ag.aid, "skill", None)
            if ag.vit > 0.0 and ag.aid not in self._queued_deaths:
                self._emit(ag, s)
            return
        dy, dx = DIRV[d]
        ag.last_action_ok = True
        if a == A_MOVE:
            self._act_move(ag, dy, dx)
        elif a == A_REST:
            self._act_rest(ag)
        elif a in (A_EX1, A_EX2, A_EX3):
            self._act_execute(ag, a - A_EX1, d)
        elif a == A_EXPLORE:
            self._act_execute(ag, 3, d)
        elif a == A_EBUF:
            self._act_execute(ag, 4, d)
        elif a == A_MELEE:
            self._act_melee(ag, dy, dx)
        elif a == A_PICK:
            self._act_pickup(ag)
        elif a == A_DROP:
            self._act_drop(ag)
        elif a == A_GIVE:
            self._act_give(ag, dy, dx)
        elif a == A_CONSUME:
            self._act_consume(ag)
        elif a == A_COMPRESS:
            self._act_compress(ag)
        elif a == A_REPRO:
            self._act_reproduce(ag)
        elif a == A_TEACH:
            self._act_teach(ag, dy, dx)
        if ag.vit <= 1e-9:
            ag.vit = 0.0
            self._queue_death(ag.aid, "skill", None)
        if ag.vit > 0.0 and ag.aid not in self._queued_deaths:
            if s == 0 and ag.aid in self._cue_hurt and self.K > 0:
                p_cue = float(self.cfg.get("comm", {}).get("pain_cue_prob", 0.0) or 0.0)
                if p_cue > 0.0 and self.rng.random() < p_cue:
                    s = 1 + (int(np.argmax(ag.tag)) % self.K)
            self._emit(ag, s)

    # ----------------------------------------------------------------- helpers
    def _cell_meta_update(self, ag):
        self.realm_of_cell[ag.pos] = ag.realm
        self.tag_of_cell[ag.pos] = ag.tag
        self.kill_of_cell[ag.pos] = min(1.0, float(ag.kills) / 4.0)

    def _cell(self, ag):
        return divmod(ag.pos, self.world.w)

    def _neighbor_cell(self, ag, dy, dx):
        W = self.world
        y, x = self._cell(ag)
        ny, nx = y + dy, x + dx
        if W.wrap:
            ny %= W.h
            nx %= W.w
        elif ny < 0 or ny >= W.h or nx < 0 or nx >= W.w:
            return None
        if W.terrain[ny, nx] != 0:
            return None
        return ny, nx

    def _agent_at(self, ny, nx):
        return self.occ_agent[ny * self.world.w + nx]

    def _qi_to_cell(self, ag, amount):
        if amount == 0:
            return
        y, x = self._cell(ag)
        self.world.free_qi[y, x] += amount

    def _vit_dec(self, ag, amount):
        amount = min(amount, max(ag.vit, 0.0))  # cannot spend what the body lacks
        ag.vit -= amount
        self._qi_to_cell(ag, amount)

    def _vit_inc(self, ag, amount):
        cap = self.rt.vit_cap[ag.realm]
        new = ag.vit + amount
        over = max(0.0, new - cap)
        ag.vit = min(new, cap)
        if over > 0:
            self._qi_to_cell(ag, over)
        return over

    def _mp_dec(self, ag, amount, to_cell=True):
        amount = min(amount, max(ag.mp, 0.0))
        ag.mp -= amount
        if to_cell:
            self._qi_to_cell(ag, amount)
        return amount

    def _mp_inc(self, ag, amount):
        cap = self.rt.mp_cap[ag.realm]
        new = ag.mp + amount
        over = max(0.0, new - cap)
        ag.mp = min(new, cap)
        if over > 0:
            self._qi_to_cell(ag, over)
        return over

    def _hurt(self, victim, amount, mode, killer=None):
        if amount <= 0:
            return 0.0
        P = self.cfg["physics"]
        vit_dmg = float(amount)
        shield_active = (
            bool(P.get("active_shield_enabled", False))
            and bool(getattr(victim, "shield_on", False))
            and victim.mp > 1e-9
            and mode in ("melee", "mi")
        )
        if shield_active:
            att = self.agents.get(killer) if killer is not None else None
            att_r = att.realm if att is not None else victim.realm
            dr = max(0, victim.realm - att_r)
            same_abs = float(P.get("shield_same_absorb", 0.70))
            leak = float(P.get("shield_leak", 0.30))
            max_abs = float(P.get("shield_max_absorb", 0.96))
            alpha = same_abs if dr == 0 else min(max_abs, 1.0 - (1.0 - same_abs) * (leak ** dr))
            d_block = vit_dmg * alpha
            mp_ratio = float(P.get("shield_mp_ratio", 0.80)) / (1.0 + 0.5 * dr)
            if victim.weapon is not None:
                mp_ratio *= max(0.55, 1.0 - 0.25 * min(1.5, float(victim.weapon["q"])))
                self._wear_weapon(victim, 1)
            c_mp = d_block * mp_ratio
            paid_mp = self._mp_dec(victim, c_mp, to_cell=True)
            actual_block = d_block * (paid_mp / c_mp) if c_mp > 1e-12 else 0.0
            vit_dmg = max(0.0, vit_dmg - actual_block)
            if victim.mp <= 1e-9:
                victim.shield_on = False
        vit_dmg = min(vit_dmg, max(victim.vit, 0.0))
        if vit_dmg > 0:
            victim.vit -= vit_dmg
            self._qi_to_cell(victim, vit_dmg)
        victim.last_hurt = True
        if victim.vit <= 1e-12:
            victim.vit = 0.0
            self._queue_death(victim.aid, mode, killer)
        if killer is not None and killer in victim.bonds:
            nb = victim.bonds[killer] - 0.5
            if nb <= 0:
                victim.bonds.pop(killer, None)
            else:
                victim.bonds[killer] = nb
            k_ag = self.agents.get(killer)
            if k_ag is not None and victim.aid in k_ag.bonds:
                kb = k_ag.bonds[victim.aid] - 0.5
                if kb <= 0:
                    k_ag.bonds.pop(victim.aid, None)
                else:
                    k_ag.bonds[victim.aid] = kb
        if victim.cycle is not None and victim.vit > 1e-9:
            int_frac = float(P.get("shield_interrupt_vit_frac", 0.03))
            should_int = (vit_dmg > 0) if not bool(P.get("active_shield_enabled", False)) else (
                (vit_dmg >= int_frac * float(self.rt.vit_cap[victim.realm])) or (victim.mp <= 1e-9)
            )
            if should_int:
                cyc = victim.cycle
                victim.cycle = None
                self._interrupt(victim, P["pen_hurt"],
                                victim.skills[cyc["slot"]], cyc["seq"])
        return vit_dmg if vit_dmg > 0 else (amount if shield_active else 0.0)

    def _queue_death(self, aid, mode, killer=None):
        if aid in self._queued_deaths:
            return
        self._queued_deaths.add(aid)
        self.dead_this_tick.append((aid, mode, killer))

    # ----------------------------------------------------------------- actions
    def _act_move(self, ag, dy, dx):
        P = self.cfg["physics"]
        ag.cycle = None  # mid-circulation move aborts the run (no extra penalty)
        nc = self._neighbor_cell(ag, dy, dx)
        ok = False
        if nc is not None and self._agent_at(*nc) < 0:
            W = self.world
            W.occ[ag.pos] = -1
            self.occ_agent[ag.pos] = -1
            self.kill_of_cell[ag.pos] = 0.0
            ag.pos = nc[0] * W.w + nc[1]
            W.occ[ag.pos] = ag.aid
            self.occ_agent[ag.pos] = ag.aid
            self._cell_meta_update(ag)
            ok = True
        self._vit_dec(ag, P["move_cost"])
        ag.last_action_ok = ok

    def _act_rest(self, ag):
        P = self.cfg["physics"]
        y, x = self._cell(ag)
        avail = self.world.free_qi[y, x]
        if bool(P.get("separate_mp", False)):
            full_ticks = max(1.0, float(P.get("mp_full_ticks", 10.0)))
            mp_cap = float(self.rt.mp_cap[ag.realm])
            vit_cap_r = float(self.rt.vit_cap[ag.realm])
            need_mp = max(0.0, mp_cap - ag.mp)
            mp_budget = avail * 0.40 if (bool(P.get("balanced_rest", False)) and ag.vit < vit_cap_r * 0.50) else avail
            mp_gain = min(need_mp, mp_cap / full_ticks, mp_budget)
            if mp_gain > 0:
                self.world.free_qi[y, x] -= mp_gain
                self._mp_inc(ag, mp_gain)
                avail = self.world.free_qi[y, x]
        vit_cap = float(self.rt.vit_cap[ag.realm])
        need_vit = max(0.0, vit_cap - ag.vit)
        rg = float(self.rt.rest_vit_gain[ag.realm])
        crowd_pen = float(P.get("crowd_qi_penalty", 0.0))
        if crowd_pen > 0.0:
            W = self.world
            rivals = 0
            for oy in range(-2, 3):
                for ox in range(-2, 3):
                    if oy == 0 and ox == 0:
                        continue
                    yy, xx = y + oy, x + ox
                    if not W.wrap and (yy < 0 or yy >= W.h or xx < 0 or xx >= W.w):
                        continue
                    yy %= W.h
                    xx %= W.w
                    oaid = int(self._agent_at(yy, xx))
                    if oaid >= 0 and ag.bonds.get(oaid, 0.0) <= 0.2:
                        rivals += 1
            if rivals > 0:
                rg /= (1.0 + 0.5 * crowd_pen * rivals)
        gain = min(rg, need_vit, avail)
        if gain > 0:
            self.world.free_qi[y, x] = avail - gain
            self._vit_inc(ag, gain)
        ag.last_action_ok = True

    def _drop_artifact(self, pos, art):
        if art is None:
            return
        W = self.world
        lst = W.artifacts.setdefault(int(pos), [])
        lst.append(dict(art))
        if len(lst) > 3:
            # Dissolve lowest-quality artifact back into free_qi (exact conservation)
            worst_i = min(range(len(lst)), key=lambda idx: lst[idx]["q"])
            old = lst.pop(worst_i)
            y, x = divmod(int(pos), W.w)
            W.free_qi[y, x] += float(old["e"])

    def _wear_weapon(self, ag, amt=1):
        if ag.weapon is None:
            return
        ag.weapon["dur"] = int(ag.weapon["dur"]) - int(amt)
        if ag.weapon["dur"] <= 0:
            y, x = self._cell(ag)
            self.world.free_qi[y, x] += float(ag.weapon["e"])
            ag.weapon = ag.spare_weapon
            ag.spare_weapon = None

    def _act_pickup(self, ag):
        W = self.world
        y, x = self._cell(ag)
        # Priority 1: Pick up artifact from ground if useful
        arts = W.artifacts.get(ag.pos)
        if arts:
            best_i = max(range(len(arts)), key=lambda idx: arts[idx]["q"])
            cand = arts[best_i]
            if ag.weapon is None:
                ag.weapon = arts.pop(best_i)
                if not arts:
                    W.artifacts.pop(ag.pos, None)
                ag.last_action_ok = True
                return
            elif cand["q"] > ag.weapon["q"]:
                old_w = ag.weapon
                ag.weapon = arts.pop(best_i)
                if ag.spare_weapon is None:
                    ag.spare_weapon = old_w
                else:
                    self._drop_artifact(ag.pos, old_w)
                if not arts:
                    W.artifacts.pop(ag.pos, None)
                ag.last_action_ok = True
                return
            elif ag.spare_weapon is None:
                ag.spare_weapon = arts.pop(best_i)
                if not arts:
                    W.artifacts.pop(ag.pos, None)
                ag.last_action_ok = True
                return
        n = min(self.cfg["physics"]["pick_amount"], int(self.world.stones[y, x]),
                int(self.rt.carry_cap[ag.realm]) - ag.stones)
        if n > 0:
            if bool(self.cfg["physics"].get("stone_tiers", False)):
                rem = n
                for t in (2, 1, 0):  # 优先拾取高品质灵石
                    take = min(rem, int(self.world.stone_tiers[y, x, t]))
                    if take > 0:
                        self.world.stone_tiers[y, x, t] -= take
                        ag.stone_tiers[t] += take
                        rem -= take
                    if rem <= 0:
                        break
                self.world.stones[y, x] = int(self.world.stone_tiers[y, x].sum())
                ag.stones = sum(ag.stone_tiers)
            else:
                self.world.stones[y, x] -= n
                ag.stones += n
            ag.last_action_ok = True
        else:
            ag.last_action_ok = False

    def _act_drop(self, ag):
        n = min(self.cfg["physics"]["drop_amount"], ag.stones)
        if n > 0:
            y, x = self._cell(ag)
            if bool(self.cfg["physics"].get("stone_tiers", False)):
                rem = n
                for t in (0, 1, 2):  # 优先丢弃低品质灵石
                    drop = min(rem, ag.stone_tiers[t])
                    if drop > 0:
                        ag.stone_tiers[t] -= drop
                        self.world.stone_tiers[y, x, t] += drop
                        rem -= drop
                    if rem <= 0:
                        break
                self.world.stones[y, x] = int(self.world.stone_tiers[y, x].sum())
                ag.stones = sum(ag.stone_tiers)
            else:
                self.world.stones[y, x] += n
                ag.stones -= n
            ag.last_action_ok = True
        else:
            ag.last_action_ok = False

    def _act_give(self, ag, dy, dx):
        P = self.cfg["physics"]
        nc = self._neighbor_cell(ag, dy, dx)
        if nc is None:
            ag.last_action_ok = False
            return
        tgt = self._agent_at(*nc)
        if tgt < 0:
            ag.last_action_ok = False
            return
        other = self.agents.get(int(tgt))
        if other is None:
            ag.last_action_ok = False
            return
        # Priority 1: Gift spare artifact to neighbor (enables blacksmith -> warrior transfer)
        if ag.spare_weapon is not None:
            art = ag.spare_weapon
            if other.weapon is None or art["q"] > other.weapon["q"]:
                old_o = other.weapon
                other.weapon = art
                ag.spare_weapon = None
                if old_o is not None:
                    if other.spare_weapon is None:
                        other.spare_weapon = old_o
                    else:
                        self._drop_artifact(other.pos, old_o)
                ag.bonds[other.aid] = min(1.0, ag.bonds.get(other.aid, 0.0) + 0.40)
                other.bonds[ag.aid] = min(1.0, other.bonds.get(ag.aid, 0.0) + 0.40)
                ag.benevolence = min(1.0, ag.benevolence + 0.30)
                self.stats.on_give(ag, other)
                ag.last_action_ok = True
                return
        n = min(P["give_amount"], ag.stones)
        if n <= 0:
            ag.last_action_ok = False
            return
        room = int(self.rt.carry_cap[other.realm]) - other.stones
        n = min(n, room)
        if n <= 0:
            ag.last_action_ok = False
            return
        if bool(P.get("stone_tiers", False)):
            rem = n
            for t in (0, 1, 2):
                mv = min(rem, ag.stone_tiers[t])
                if mv > 0:
                    ag.stone_tiers[t] -= mv
                    other.stone_tiers[t] += mv
                    rem -= mv
                if rem <= 0:
                    break
            ag.stones = sum(ag.stone_tiers)
            other.stones = sum(other.stone_tiers)
        else:
            ag.stones -= n
            other.stones += n
        ag.bonds[other.aid] = min(1.0, ag.bonds.get(other.aid, 0.0) + 0.2)
        other.bonds[ag.aid] = min(1.0, other.bonds.get(ag.aid, 0.0) + 0.2)
        ag.benevolence = min(1.0, ag.benevolence + 0.15)
        self.stats.on_give(ag, other)
        ag.last_action_ok = True

    def _act_consume(self, ag):
        P = self.cfg["physics"]
        if ag.stones <= 0:
            ag.last_action_ok = False
            return
        if bool(P.get("stone_tiers", False)):
            # 取消灵石回血，专职回蓝（分下/中/上品灵石，能量严格守恒）
            vals = P.get("stone_tier_values", [20.0, 60.0, 180.0])
            used_val = 0.0
            for t in (2, 1, 0):  # 优先炼化高品质灵石快速回蓝
                if ag.stone_tiers[t] > 0:
                    ag.stone_tiers[t] -= 1
                    used_val = float(vals[t])
                    break
            ag.stones = sum(ag.stone_tiers)
            if used_val > 0.0:
                self._mp_inc(ag, used_val)
                ag.last_action_ok = True
            else:
                ag.last_action_ok = False
            return
        n = min(P["consume_stone"], ag.stones)
        ag.stones -= n
        self._vit_inc(ag, n * P["stone_value"])
        ag.last_action_ok = True

    def _act_compress(self, ag):
        P = self.cfg["physics"]
        W = self.world
        y, x = self._cell(ag)
        # Contextual Forging on outer ore veins (zero new action IDs!)
        if bool(P.get("forging_enabled", False)) and W.ore_mask[y, x] == 1:
            e_art = float(P.get("artifact_energy", 80.0))
            ov = float(P.get("forge_overhead", 80.0)) * (1.0 - float(P.get("forge_max_saving", 0.75)) * ag.forge_prof)
            need = e_art + ov
            if W.free_qi[y, x] + ag.mp < need:
                ag.last_action_ok = False
                return
            take_cell = min(need, float(W.free_qi[y, x]))
            W.free_qi[y, x] -= take_cell
            rem = need - take_cell
            if rem > 1e-12:
                self._mp_dec(ag, rem, to_cell=False)
            self.selfcheck.on_dissipate(ov)
            q_val = round(0.25 + 1.25 * ag.forge_prof, 3)
            dur_val = int(round(15 + 35 * ag.forge_prof))
            art = {"q": q_val, "dur": dur_val, "e": e_art}
            if ag.weapon is None:
                ag.weapon = art
            elif q_val > ag.weapon["q"]:
                old_w = ag.weapon
                ag.weapon = art
                if ag.spare_weapon is None:
                    ag.spare_weapon = old_w
                else:
                    self._drop_artifact(ag.pos, old_w)
            elif ag.spare_weapon is None:
                ag.spare_weapon = art
            else:
                self._drop_artifact(ag.pos, art)
            f_lr = float(P.get("forge_prof_lr", 0.10))
            ag.forge_prof = min(1.0, ag.forge_prof + f_lr * (1.0 - ag.forge_prof))
            ag.last_action_ok = True
            return
        # Normal cell: stone compression with inalienable compress_prof mastery
        s_val = float(P["stone_value"])
        base_in = float(P["compress_in"])
        c_save = float(P.get("compress_max_saving", 0.0))
        need = s_val + (base_in - s_val) * (1.0 - c_save * ag.compress_prof)
        if W.free_qi[y, x] < need:
            ag.last_action_ok = False
            return
        W.free_qi[y, x] -= need
        if bool(P.get("compress_to_bag", False)) and ag.stones < int(self.rt.carry_cap[ag.realm]):
            ag.stones += 1
            ag.stone_tiers[0] += 1
        else:
            W.stones[y, x] += 1
            W.stone_tiers[y, x, 0] += 1
        self.selfcheck.on_dissipate(need - s_val)
        c_lr = float(P.get("compress_prof_lr", 0.08))
        if c_save > 0.0:
            ag.compress_prof = min(1.0, ag.compress_prof + c_lr * (1.0 - ag.compress_prof))
        ag.last_action_ok = True

    def _act_reproduce(self, ag):
        P = self.cfg["physics"]
        W = self.world
        if ag.vit < P["reproduce_min_vit"]:
            ag.last_action_ok = False
            return
        cand = []
        for dy, dx in DIRV:
            nc = self._neighbor_cell(ag, dy, dx)
            if nc is not None and self._agent_at(*nc) < 0:
                cand.append(nc)
        if not cand:
            ag.last_action_ok = False
            return
        nc = cand[int(self.rng.integers(0, len(cand)))]
        # the 50 vit is *transferred* into the child (no cell return): exact qi move
        ag.vit -= P["reproduce_cost"]
        child = self._make_child(ag, nc[0] * W.w + nc[1])
        self._pending_births.append(child)
        self._repro_ok.add(ag.aid)
        self.stats.on_reproduce(ag)
        ag.last_action_ok = True

    def _make_child(self, parent, pos):
        P = self.cfg["physics"]
        cfg = self.cfg
        from body.agent import Agent
        src = self.slot_of[parent.aid]
        child_slot = self.bank.clone_mutated(
            src, self.rng, cfg["brain"]["mutate_p"], cfg["brain"]["mutate_sigma"])
        tag = np.clip(parent.tag + self.rng.normal(0, cfg["brain"]["tag_sigma"], 3), 0, 1)
        aid = self.next_aid
        self.next_aid += 1
        child = Agent(aid, pos, P["child_vit"], tag=tag, parent=parent.aid,
                      gen=parent.gen + 1)
        child.bonds[parent.aid] = 0.5
        parent.bonds[child.aid] = 0.5
        self.slot_of[aid] = child_slot
        if bool(cfg.get("skills", {}).get("decouple_gong_mi", False)):
            # 功法与秘法彻底解耦：skills[0] 专职功法，skills[1..2] 专职秘法，互不挤占
            if parent.skills[0].seq is not None and kind_of(parent.skills[0].seq) == "inward":
                seq0 = parent.skills[0].seq
                if self.rng.random() < cfg["brain"]["birth_mutate_p"]:
                    seq0 = mutate_single_node(seq0, self.n_nodes, self.rng)
                child.skills[0].seq = seq0
            if parent.skills[1].seq is not None and kind_of(parent.skills[1].seq) != "inward":
                seq1 = parent.skills[1].seq
                if self.rng.random() < cfg["brain"]["birth_mutate_p"]:
                    seq1 = mutate_single_node(seq1, self.n_nodes, self.rng)
                child.skills[1].seq = seq1
            return child
        if bool(cfg["brain"].get("no_primary_bias", False)):
            src_slot = parent.skills[0]
        else:
            # 功法优先传承（秘法传承概率由 mi_inherit_p 控制，默认 1.0 保持兼容）
            inward_cands = [s for s in parent.skills[:3]
                            if s.seq is not None and kind_of(s.seq) == "inward"]
            if inward_cands:
                src_slot = max(inward_cands, key=lambda s: s.mean_yield)
            else:
                src_slot = parent.skills[0]
        if src_slot.seq is not None:
            inherit = True
            if kind_of(src_slot.seq) != "inward":
                mi_p = float(cfg["brain"].get("mi_inherit_p", 1.0))
                inherit = (self.rng.random() < mi_p)
            if inherit:
                seq = src_slot.seq
                if self.rng.random() < cfg["brain"]["birth_mutate_p"]:
                    seq = mutate_single_node(seq, self.n_nodes, self.rng)
                child.skills[0].seq = seq
        return child

    def _act_teach(self, ag, dy, dx):
        P = self.cfg["physics"]
        s1 = ag.skills[0]
        if s1.seq is None:
            ag.last_action_ok = True
            return
        nc = self._neighbor_cell(ag, dy, dx)
        if nc is None:
            ag.last_action_ok = False
            return
        tgt = self._agent_at(*nc)
        if tgt < 0 or int(tgt) not in self.agents:
            ag.last_action_ok = False
            return
        seq = s1.seq
        if self.rng.random() < self.cfg["brain"]["teach_mutate_p"]:
            seq = mutate_single_node(seq, self.n_nodes, self.rng)
        other = self.agents[int(tgt)]
        # 物理去重：对方已经掌握完全相同的序列时，重复传道无新效果（白耗气血）
        if any(sk.seq == seq for sk in (other.skills[0], other.skills[1], other.skills[2], other.skills[4])):
            self._vit_dec(ag, P["teach_cost"])
            ag.last_action_ok = False
            return
        other.skills[4].seq = seq
        other.skills[4].source_tag = (ag.tag + other.tag) * 0.5
        other.skills[4].mean_yield = 0.0
        other.skills[4].uses = 0
        other.buffer_new = True
        ag.bonds[other.aid] = min(1.0, ag.bonds.get(other.aid, 0.0) + 0.3)
        other.bonds[ag.aid] = min(1.0, other.bonds.get(ag.aid, 0.0) + 0.3)
        ag.benevolence = min(1.0, ag.benevolence + 0.25)
        other.tag = np.clip(0.9 * other.tag + 0.1 * ag.tag, 0.0, 1.0)
        self._cell_meta_update(other)
        self._vit_dec(ag, P["teach_cost"])
        self.stats.on_teach(ag, other, seq)
        self.events.on_teach(ag, other, seq)
        ag.last_action_ok = True

    # ------------------------------------------------------------- skill engine
    def _act_execute(self, ag, slot_idx, d):
        """Walk the WHOLE sequence inside this action resolution (SSE 5.2 / 8-4).

        One edge at a time, each step costing c_step*rho. The first violating
        condition aborts the run with its penalty; the closing node decides
        inward vs outward automatically (structural test only).
        """
        P = self.cfg["physics"]
        max_len = 12
        no_outward = bool(self.cfg["actions"].get("no_outward", False))
        if slot_idx == 3:  # explore trial (D-009): candidate kept in explore slot
            if bool(self.cfg.get("skills", {}).get("decouple_gong_mi", False)):
                # 解耦模式下，探索既可推演功法 (slot 0)，也可推演秘法 (slot 1)
                if self.rng.random() < 0.40:
                    s_base = ag.skills[1] if ag.skills[1].seq is not None else ag.skills[0]
                    base = s_base.seq if s_base.seq is not None else None
                    if base is None:
                        cand = random_seq(self.rng, self.n_nodes, 3)
                    else:
                        cand = explore_mutate(base, self.n_nodes, self.rng, max_len=max_len)
                else:
                    base = ag.skills[0].seq
                    if base is None:
                        cand = random_seq(self.rng, self.n_nodes, 3)
                    else:
                        gp = float(self.cfg.get("skills", {}).get("guided_explore_p", 0.0))
                        cand = (explore_mutate_guided(base, self.M, self.rng, max_len=max_len, guided_p=gp)
                                if gp > 0 else explore_mutate(base, self.n_nodes, self.rng, max_len=max_len))
            else:
                s1 = ag.skills[0]
                base = s1.seq if s1.seq is not None else None
                if base is None:
                    cand = random_seq(self.rng, self.n_nodes, 3)
                else:
                    gp = float(self.cfg.get("skills", {}).get("guided_explore_p", 0.0))
                    if gp > 0:
                        cand = explore_mutate_guided(base, self.M, self.rng,
                                                     max_len=max_len, guided_p=gp)
                    else:
                        cand = explore_mutate(base, self.n_nodes, self.rng, max_len=max_len)
            keep = bool(self.cfg.get("skills", {}).get("explore_keeps_slot1", True))
            if keep:
                # trial copy: slot 1 stays intact, judge the mutant on its own merits
                ag.skills[3].seq = cand
                ag.skills[3].uses = 0
                ag.skills[3].mean_yield = 0.0
            else:
                # spec-literal in-place variant (destroys slot 1 while exploring)
                s1.seq = cand
                s1.uses = 0
                s1.mean_yield = 0.0
                ag.skills[3].seq = None
            ag.cycle = None
        slot = ag.skills[slot_idx]
        if slot.seq is None:
            ag.last_action_ok = False
            return
        seq = slot.seq
        L = len(seq) - 1
        ok, at, penalty_key = self._walk(ag, seq, max_len)
        # SSE 8-6: damage received earlier this tick breaks the circulation
        if ok and ag.last_hurt:
            ok = False
            penalty_key = "pen_hurt"
        # perception: remember the last circulation attempt (D-004)
        ag.last_circ = {"len": L, "walked": at if not ok else L,
                        "ok": bool(ok)}
        if not ok:
            self._interrupt(ag, P[penalty_key], slot, seq)
            return
        ag.last_action_ok = True
        ch_coeff = float(P.get("cult_channel_ticks_per_edge", 0.0))
        if kind_of(seq) == "inward" and ch_coeff > 0.0:
            tot_ticks = max(1, int(round(L * ch_coeff)))
            if tot_ticks > 1:
                ag.cycle = {"slot": slot_idx, "seq": seq, "step": 1,
                            "total_ticks": tot_ticks, "start_tick": self.tick}
                return
        self._complete_cycle(ag, slot, seq, d, no_outward)

    def _walk(self, ag, seq, max_len):
        """Replay the sequence. Returns (ok, walked_edges, penalty_key).

        Step cost is charged for every edge the body actually attempts,
        including the failing one (the qi was pushed through the body).
        """
        P = self.cfg["physics"]
        if len(seq) > max_len:
            return False, 0, "pen_toolong"
        use_mp = bool(P.get("separate_mp", False))
        for i in range(len(seq) - 1):
            cur, nxt = seq[i], seq[i + 1]
            rho = self.M.rho[cur, nxt]
            step_cost = P["c_step"] * (float(rho) if np.isfinite(rho) else 1.0)
            if use_mp:
                if ag.mp >= step_cost:
                    self._mp_dec(ag, step_cost)
                elif kind_of(seq) == "inward":
                    # 蓝量不足时功法行气才少量透支气血（正常有蓝时不扣血！）
                    paid_mp = self._mp_dec(ag, ag.mp)
                    rem = step_cost - paid_mp
                    if rem > 1e-9:
                        self._vit_dec(ag, rem)
                        if ag.vit <= 1e-9:
                            ag.vit = max(ag.vit, 0.0)
                            self._queue_death(ag.aid, "skill", None)
                            return False, i, "pen_no_edge"
                else:
                    self._mp_dec(ag, step_cost)
                    if ag.mp <= 1e-9:
                        ag.mp = max(ag.mp, 0.0)
                        return False, i, "pen_no_edge"
            else:
                self._vit_dec(ag, step_cost)
                if ag.vit <= 1e-9:
                    ag.vit = max(ag.vit, 0.0)
                    self._queue_death(ag.aid, "skill", None)
                    return False, i, "pen_no_edge"                      # ran dry mid-walk
            if not np.isfinite(rho):
                return False, i, "pen_no_edge"                      # a)
            if self.M.dead[nxt]:
                return False, i, "pen_dead_node"                    # b)
            if i >= 1 and (self.M.polarity[seq[i - 1]] ==
                           self.M.polarity[cur] == self.M.polarity[nxt]):
                return False, i, "pen_polarity"                     # c)
            closing = (i + 1 == len(seq) - 1) and (nxt == seq[0])
            if nxt in seq[:i + 1] and not closing:
                return False, i, "pen_repeat"                       # d)
        return True, len(seq) - 1, None

    def _interrupt(self, ag, penalty, slot, seq):
        self._vit_dec(ag, penalty)
        ag.cycle = None
        ag.last_action_ok = False
        self.stats.on_interrupt()
        if ag.vit <= 1e-12:
            ag.vit = 0.0
            self._queue_death(ag.aid, "skill", None)

    def _hurt_interrupts(self):
        """SSE 8 phase 6 (kept as a no-op safety net under atomic execution)."""
        return

    def _complete_cycle(self, ag, slot, seq, d, no_outward):
        P = self.cfg["physics"]
        kind = kind_of(seq)  # structural only; there is no semantic label
        L = len(seq) - 1
        y, x = self._cell(ag)
        if kind == "inward":
            sumw = float(self.M.w[list(seq[:L])].sum())
            Y = (P["y_base"] * sumw * (L ** P["gamma"]) *
                 min(1.0, self.world.free_qi[y, x] / P["rho_ref"]))
            prof_lr = float(P.get("prof_lr", 0.0))
            if prof_lr > 0.0:
                Y *= (0.5 + 0.5 * float(np.clip(slot.proficiency, 0.0, 1.0)))
            res_bonus = float(P.get("bond_resonance_bonus", 0.0))
            protector = None
            max_b = 0.0
            if res_bonus > 0.0 and ag.bonds:
                W = self.world
                for oaid, bval in ag.bonds.items():
                    if bval <= 0.2:
                        continue
                    other = self.agents.get(oaid)
                    if other is None:
                        continue
                    oy, ox = divmod(other.pos, W.w)
                    dy_b, dx_b = abs(oy - y), abs(ox - x)
                    if W.wrap:
                        dy_b = min(dy_b, W.h - dy_b)
                        dx_b = min(dx_b, W.w - dx_b)
                    if max(dy_b, dx_b) <= 2 and bval > max_b:
                        max_b = bval
                        if other.cycle is None:
                            protector = other
                if max_b > 0.0:
                    Y *= (1.0 + res_bonus * max_b)
            crowd_pen = float(P.get("crowd_qi_penalty", 0.0))
            if crowd_pen > 0.0:
                W = self.world
                rivals = 0
                for oy in range(-2, 3):
                    for ox in range(-2, 3):
                        if oy == 0 and ox == 0:
                            continue
                        yy, xx = y + oy, x + ox
                        if not W.wrap and (yy < 0 or yy >= W.h or xx < 0 or xx >= W.w):
                            continue
                        yy %= W.h
                        xx %= W.w
                        oaid = int(self._agent_at(yy, xx))
                        if oaid >= 0 and ag.bonds.get(oaid, 0.0) <= 0.2:
                            rivals += 1
                if rivals > 0:
                    Y /= (1.0 + crowd_pen * rivals)
            A = min(Y, self.world.free_qi[y, x], self.rt.intake_cap[ag.realm])
            if A <= 0:
                self._record_skill(ag, slot, seq, 0.0, "gong")
                return
            self.world.free_qi[y, x] -= A
            prot_share = float(P.get("protector_share", 0.0))
            if bool(P.get("separate_mp", False)):
                if protector is not None and prot_share > 0.0 and max_b > 0.0:
                    share = A * prot_share * max_b
                    self._gain_cult(ag, A - share)
                    self._gain_cult(protector, share)
                    ag.bonds[protector.aid] = min(1.0, ag.bonds.get(protector.aid, 0.0) + 0.02)
                    protector.bonds[ag.aid] = min(1.0, protector.bonds.get(ag.aid, 0.0) + 0.02)
                else:
                    self._gain_cult(ag, A)
            else:
                self._gain_cult(ag, A * P["lam"])
                self._vit_inc(ag, A * (1 - P["lam"]))
            if prof_lr > 0.0:
                slot.proficiency = min(1.0, slot.proficiency + prof_lr * (1.0 - slot.proficiency))
            self._record_skill(ag, slot, seq, A, "gong")
            self.stats.on_gong_close(ag, seq, A, L)
            self._check_breakthrough(ag, seq, slot=slot)
        else:
            if no_outward:
                self._record_skill(ag, slot, seq, 0.0, "waste")
                return
            self._spray(ag, slot, seq, d, L)

    def _gain_cult(self, ag, amount):
        ag.cult += amount

    def _check_breakthrough(self, ag, seq, slot=None):
        nxt = ag.realm + 1
        if nxt > 4:
            return
        need = int(self.rt.breakthrough_len[nxt])
        min_prof = float(self.cfg["physics"].get("min_breakthrough_prof", 0.0))
        prof_ok = True if (slot is None or min_prof <= 0.0) else (slot.proficiency >= min_prof)
        if prof_ok and need >= 0 and ag.cult >= self.rt.cult_threshold[nxt] and (len(seq) - 1) >= need:
            ag.realm = nxt
            self.realm_of_cell[ag.pos] = nxt
            if bool(self.cfg["physics"].get("breakthrough_vit_surge", False)):
                y, x = self._cell(ag)
                surge_frac = float(self.cfg["physics"].get("breakthrough_surge_frac", 0.60))
                need_v = max(0.0, float(self.rt.vit_cap[nxt]) * surge_frac - ag.vit)
                cells = [(y, x)]
                for dy_s, dx_s in DIRV:
                    nc = self._neighbor_cell(ag, dy_s, dx_s)
                    if nc is not None:
                        cells.append(nc)
                for cy_s, cx_s in cells:
                    if need_v <= 1e-9:
                        break
                    take = min(need_v, float(self.world.free_qi[cy_s, cx_s]))
                    if take > 0.0:
                        self.world.free_qi[cy_s, cx_s] -= take
                        ag.vit += take
                        need_v -= take
            self.stats.on_breakthrough(ag, nxt)
            self.events.on_breakthrough(ag, nxt)

    def _spray(self, ag, slot, seq, d, L):
        P = self.cfg["physics"]
        W = self.world
        last = seq[-1]
        D_total = (self.rt.skill_base[ag.realm] * (L ** P["gamma_atk"]) *
                   float(self.M.w[last]) * float(P["charge_step_cap"]))
        prof_lr = float(P.get("prof_lr", 0.0))
        if prof_lr > 0.0:
            D_total *= (0.5 + 0.5 * float(np.clip(slot.proficiency, 0.0, 1.0)))
        if ag.weapon is not None:
            D_total *= (1.0 + 0.55 * float(ag.weapon["q"]))
            self._wear_weapon(ag, 1)
        dy, dx = DIRV[d]
        y, x = self._cell(ag)
        ny, nx = y + dy, x + dx
        valid = True
        if not W.wrap and (ny < 0 or ny >= W.h or nx < 0 or nx >= W.w):
            valid = False
        if valid:
            ny %= W.h
            nx %= W.w
            if W.terrain[ny, nx] != 0:
                valid = False
        base_R = self.M.sprays_radius(last)
        if bool(P.get("dynamic_spray_radius", False)):
            r_bonus = int(ag.realm * float(P.get("realm_radius_step", 0.5)))
            R_max = max(1, base_R + r_bonus)
            scale = 0.5 * (float(np.clip(ag.h[0], -1.0, 1.0)) + 1.0)
            R = 1 + int(round(scale * (R_max - 1)))
        else:
            R = base_R
        hits = []
        if valid:
            for oy in range(-R, R + 1):
                for ox in range(-R, R + 1):
                    yy, xx = ny + oy, nx + ox
                    if not W.wrap and (yy < 0 or yy >= W.h or xx < 0 or xx >= W.w):
                        continue
                    yy %= W.h
                    xx %= W.w
                    if yy == y and xx == x:
                        continue  # SSE 14-10: the caster is never hit
                    aid = int(self._agent_at(yy, xx))
                    if aid >= 0:
                        hits.append(aid)
        if bool(P.get("mi_pct_cost", False)):
            mp_cap = float(self.rt.mp_cap[ag.realm])
            frac = min(1.0, max(0.0, (L - 2) / 6.5))
            pct = 0.05 + 0.95 * (frac ** 1.2)
            if bool(P.get("dynamic_spray_radius", False)):
                pct *= (0.7 + 0.3 * (R / max(1, R_max)))
            cost = min(mp_cap, mp_cap * pct)
        else:
            cost = D_total * float(self.rt.spray_cost_coeff[ag.realm])
            cost_scale = float(P.get("mi_base_cost_scale", 1.0))
            grade_exp = float(P.get("mi_grade_cost_exp", 0.0))
            if cost_scale != 1.0 or grade_exp != 0.0:
                cost *= cost_scale * ((max(1, L) / 4.0) ** grade_exp)
            if bool(P.get("dynamic_spray_radius", False)):
                cost *= (R / max(1, base_R)) ** 1.1
        use_mp = bool(P.get("separate_mp", False))
        if use_mp:
            if ag.mp + 1e-9 < cost:
                self._mp_dec(ag, P["pen_spray_fail"])
                self._record_skill(ag, slot, seq, 0.0, "mi")
                self.stats.on_spray_fail()
                ag.last_action_ok = False
                return
            if not hits:
                # 空放秘法浪费灵力：蓝量散逸到周围大范围，但仍可微弱锻炼熟练度
                paid = self._mp_dec(ag, cost, to_cell=False)
                W.add_qi_scatter(y, x, paid, sigma=4.0, trunc=6.0)
                if prof_lr > 0.0:
                    miss_ratio = float(P.get("miss_prof_ratio", 0.25))
                    slot.proficiency = min(1.0, slot.proficiency + prof_lr * miss_ratio * (1.0 - slot.proficiency))
                self._record_skill(ag, slot, seq, 0.0, "mi")
                self.stats.on_mi_cast(ag, seq, R, 0.0, valid, 0)
                ag.last_action_ok = False
                return
            self._mp_dec(ag, cost)
        else:
            if ag.vit - cost <= 0:
                # SSE 5.2 (g): spray failure -> penalty only, zero damage
                self._vit_dec(ag, P["pen_spray_fail"])
                self._record_skill(ag, slot, seq, 0.0, "mi")
                self.stats.on_spray_fail()
                if ag.vit <= 1e-12:
                    ag.vit = 0.0
                    self._queue_death(ag.aid, "skill", None)
                return
            self._vit_dec(ag, cost)
        dealt = 0.0
        n_hit = 0
        for aid in hits:
            tgt = self.agents.get(aid)
            if tgt is None:
                continue
            if tgt.realm > ag.realm:
                D_hit = D_total * (P["spray_falloff"] ** (tgt.realm - ag.realm))
            else:
                D_hit = D_total
            got = self._hurt(tgt, D_hit, "mi", killer=ag.aid)
            if got > 0:
                n_hit += 1
                dealt += got
                self._hit_score[ag.aid] = self._hit_score.get(ag.aid, 0.0) + 1.0
                self.events.on_damage(tgt, ag, "mi", got)
        if prof_lr > 0.0 and n_hit > 0:
            slot.proficiency = min(1.0, slot.proficiency + prof_lr * (1.0 - slot.proficiency))
        self._record_skill(ag, slot, seq, dealt, "mi")
        self.stats.on_mi_cast(ag, seq, R, dealt, valid, n_hit)
        if n_hit > 0:
            self.events.on_mi_first_damage(seq, ag, dealt)

    # -------------------------------------------------------- library admission
    def _record_skill(self, ag, slot, seq, gain, label):
        """Slot bookkeeping + admission rules (SSE 5.5). `slot` is the SkillSlot used."""
        slot.uses += 1
        n = slot.uses
        slot.mean_yield += (gain - slot.mean_yield) / n
        self.stats.on_seq_use(seq, gain, label, ag)
        idx = ag.skills.index(slot) if slot in ag.skills else -1
        if idx in (0, 1, 2):
            return  # already in a main slot; stats are enough
        # executed from explore(3)/buffer(4): admission into main library
        success = gain > 0
        if not success:
            return
        mains = ag.skills[:3]
        is_mi = (kind_of(seq) != "inward")
        if bool(self.cfg.get("skills", {}).get("decouple_gong_mi", False)):
            # 功法专占 slot 0，秘法专占 slot 1..2，彻底解耦互不覆盖
            target_indices = [1, 2] if is_mi else [0]
            empty_t = [i for i in target_indices if mains[i].seq is None]
            if empty_t:
                d = ag.skills[empty_t[0]]
                d.seq = seq
                d.mean_yield = gain
                d.uses = 1
                d.proficiency = slot.proficiency
                if idx == 4:
                    d.source_tag = None if slot.source_tag is None else slot.source_tag.copy()
                self.events.on_new_seq(seq, ag)
                return
            worst_t = min(target_indices, key=lambda i: mains[i].mean_yield)
            if gain > mains[worst_t].mean_yield:
                d = ag.skills[worst_t]
                d.seq = seq
                d.mean_yield = gain
                d.uses = 1
                d.proficiency = slot.proficiency
                if idx == 4:
                    d.source_tag = None if slot.source_tag is None else slot.source_tag.copy()
                self.events.on_new_seq(seq, ag)
            return
        max_mi = self.cfg.get("skills", {}).get("max_mi_slots", None)
        if max_mi is not None and is_mi:
            mi_indices = [i for i, s in enumerate(mains)
                          if s.seq is not None and kind_of(s.seq) != "inward"]
            if len(mi_indices) >= int(max_mi):
                # 秘法槽位已满：只能替换同为秘法的最弱槽位，不挤占功法
                worst_mi = min(mi_indices, key=lambda i: mains[i].mean_yield)
                if gain > mains[worst_mi].mean_yield:
                    d = ag.skills[worst_mi]
                    d.seq = seq
                    d.mean_yield = gain
                    d.uses = 1
                    d.proficiency = slot.proficiency
                    if idx == 4:
                        d.source_tag = None if slot.source_tag is None else slot.source_tag.copy()
                    self.events.on_new_seq(seq, ag)
                return
        empty = [i for i, s in enumerate(mains) if s.seq is None]
        if empty:
            d = ag.skills[empty[0]]
            d.seq = seq
            d.mean_yield = gain
            d.uses = 1
            d.proficiency = slot.proficiency
            if idx == 4:
                d.source_tag = None if slot.source_tag is None else slot.source_tag.copy()
            self.events.on_new_seq(seq, ag)
            return
        worst = min(range(3), key=lambda i: mains[i].mean_yield)
        if gain > mains[worst].mean_yield:
            d = ag.skills[worst]
            d.seq = seq
            d.mean_yield = gain
            d.uses = 1
            d.proficiency = slot.proficiency
            if idx == 4:
                d.source_tag = None if slot.source_tag is None else slot.source_tag.copy()
            self.events.on_new_seq(seq, ag)

    # ------------------------------------------------------------------ melee
    def _act_melee(self, ag, dy, dx):
        P = self.cfg["physics"]
        nc = self._neighbor_cell(ag, dy, dx)
        # 灵脉矿点：攻击灵脉地块（含攻击站在灵脉上的目标）可震落分级灵石（能量守恒转换）
        if nc is not None and bool(P.get("vein_drop_stone", False)):
            ny, nx = nc
            if self.world.vein_mask[ny, nx] == 1:
                if bool(P.get("stone_tiers", False)):
                    vals = P.get("stone_tier_values", [20.0, 60.0, 180.0])
                    if self.rng.random() < float(P.get("vein_drop_p", 0.35)):
                        for t in (2, 1, 0):
                            if self.world.free_qi[ny, nx] >= vals[t]:
                                self.world.free_qi[ny, nx] -= vals[t]
                                self.world.stone_tiers[ny, nx, t] += 1
                                self.world.stones[ny, nx] = int(self.world.stone_tiers[ny, nx].sum())
                                break
                elif self.world.free_qi[ny, nx] >= P["stone_value"]:
                    if self.rng.random() < float(P.get("vein_drop_p", 0.35)):
                        self.world.free_qi[ny, nx] -= P["stone_value"]
                        self.world.stones[ny, nx] += 1
        tgt = int(self._agent_at(*nc)) if nc is not None else -1
        if tgt < 0 or tgt not in self.agents:
            self._vit_dec(ag, P["melee_whiff_cost"])
            ag.last_action_ok = False
            return
        target = self.agents[tgt]
        D = self.rt.melee_dmg[ag.realm] * (P["melee_falloff"] ** max(0, target.realm - ag.realm))
        if ag.weapon is not None:
            D *= (1.0 + 0.55 * float(ag.weapon["q"]))
            self._wear_weapon(ag, 1)
        dmg_ratio = float(P.get("melee_dmg_cost_ratio", 0.0) or 0.0)
        if dmg_ratio > 0.0:
            m_cost = max(float(P["melee_cost"]), D * dmg_ratio)
            if bool(P.get("separate_mp", False)) and ag.mp > 0.0:
                paid = self._mp_dec(ag, m_cost)
                rem = m_cost - paid
                if rem > 1e-9:
                    self._vit_dec(ag, rem)
            else:
                self._vit_dec(ag, m_cost)
        else:
            self._vit_dec(ag, P["melee_cost"])
        got = self._hurt(target, D, "melee", killer=ag.aid)
        self.stats.on_melee(ag, got > 0)
        if got > 0:
            self._hit_score[ag.aid] = self._hit_score.get(ag.aid, 0.0) + 1.0
            self.events.on_damage(target, ag, "melee", got)
        ag.last_action_ok = True

    # ------------------------------------------------------------------- emit
    def _emit(self, ag, s):
        P = self.cfg["physics"]
        if self.K <= 0 or s == 0:
            return
        if ag.vit <= 1e-9 or ag.aid in self._queued_deaths:
            return
        sym = s - 1
        self._vit_dec(ag, min(P["emit_cost"], ag.vit))
        y, x = self._cell(ag)
        # D-034: 声音带"声纹"（tag），听者才能分辨"是不是自己人"
        self.heard.append((y, x, sym, ag.realm, ag.tag))
        self.stats.on_emit(ag, sym, ag)
        if ag.vit <= 1e-12:
            ag.vit = 0.0
            self._queue_death(ag.aid, "skill", None)

    # ------------------------------------------------------------- metabolism
    def _metabolism(self):
        """Ambient breathing + upkeep + ageing, batched over the whole population.

        Same arithmetic as the per-agent loop (D-030): 每副身体先从脚下地块吸 amb，
        vit 溢出部分原路回地块，再按境界扣 upkeep（扣下的气同样回地块）。一次一人一格
        的占用保证了这些操作在格上是互不干扰的，因此可以整批做而结果逐位相同。
        """
        if not self.agents:
            return
        ages = [ag for ag in self.agents.values() if ag.aid not in self._queued_deaths]
        if not ages:
            return
        W = self.world
        flat = W.free_qi.reshape(-1)
        n = len(ages)
        pos = np.fromiter((ag.pos for ag in ages), dtype=np.int64, count=n)
        realm = np.fromiter((ag.realm for ag in ages), dtype=np.int64, count=n)
        vit = np.fromiter((ag.vit for ag in ages), dtype=np.float64, count=n)
        age = np.fromiter((ag.age for ag in ages), dtype=np.float64, count=n)
        cap = self.rt.vit_cap[realm]
        up = self.rt.upkeep[realm].astype(np.float64)
        life = self.rt.lifespan[realm].astype(np.float64)
        old = age > life
        if old.any():
            up = np.where(old, up * np.power(2.0, (age - life) / 100.0), up)

        amb = float(self.cfg["physics"].get("ambient_gain", 0.0) or 0.0)
        amb_ref = float(self.cfg["physics"].get("ambient_conc_ref", 0.0) or 0.0)
        amb_crowd = float(self.cfg["physics"].get("ambient_crowd_penalty", 0.0) or 0.0)
        cell_adj = np.zeros(n, dtype=np.float64)
        if amb > 0.0:
            if amb_ref > 0.0:
                amb_eff = amb * np.minimum(1.0, flat[pos] / amb_ref)
            else:
                amb_eff = np.full(n, amb, dtype=np.float64)
            if amb_crowd > 0.0 and n > 1:
                occ_2d = (self.occ_agent.reshape(W.h, W.w) >= 0).astype(np.int32)
                ys_m = pos // W.w
                xs_m = pos % W.w
                nearby = np.zeros(n, dtype=np.float64)
                for dy_c in range(-2, 3):
                    for dx_c in range(-2, 3):
                        if dy_c == 0 and dx_c == 0:
                            continue
                        yy_c = (ys_m + dy_c) % W.h if W.wrap else np.clip(ys_m + dy_c, 0, W.h - 1)
                        xx_c = (xs_m + dx_c) % W.w if W.wrap else np.clip(xs_m + dx_c, 0, W.w - 1)
                        nearby += occ_2d[yy_c, xx_c]
                amb_eff = amb_eff / (1.0 + amb_crowd * nearby)
            take = np.minimum(amb_eff, flat[pos])
            cell_adj -= take
            vit = vit + take
            over = np.maximum(vit - cap, 0.0)
            vit -= over
            cell_adj += over          # 溢出原路回地块

        # upkeep: vit -= up (clamped), the spent qi goes back to the ground
        spend = np.minimum(up, vit)
        vit -= spend
        cell_adj += spend

        if bool(self.cfg["physics"].get("separate_mp", False)):
            pmp_frac = float(self.cfg["physics"].get("passive_mp_frac", 0.0) or 0.0)
            if pmp_frac > 0.0:
                mp_arr = np.fromiter((ag.mp for ag in ages), dtype=np.float64, count=n)
                mp_cap_arr = self.rt.mp_cap[realm]
                need_mp = np.maximum(mp_cap_arr - mp_arr, 0.0)
                avail_after = np.maximum(flat[pos] + cell_adj, 0.0)
                mp_take = np.minimum(need_mp, np.minimum(mp_cap_arr * pmp_frac, avail_after))
                mp_arr += mp_take
                cell_adj -= mp_take
                for i, ag in enumerate(ages):
                    ag.mp = float(mp_arr[i])

        flat[pos] += cell_adj
        age += 1.0

        for i, ag in enumerate(ages):
            ag.vit = float(vit[i])
            ag.age = float(age[i])
            ag.benevolence *= 0.995
            if bool(self.cfg["physics"].get("qi_to_vit_enabled", False)) and bool(self.cfg["physics"].get("separate_mp", False)):
                vc_i = float(self.rt.vit_cap[ag.realm])
                mc_i = float(self.rt.mp_cap[ag.realm])
                thr_i = float(self.cfg["physics"].get("qi_to_vit_threshold", 0.45))
                rate_i = float(self.cfg["physics"].get("qi_to_vit_rate", 0.08))
                if ag.vit < vc_i and ag.mp > mc_i * thr_i:
                    conv = min(vc_i - ag.vit, ag.mp - mc_i * thr_i, vc_i * rate_i)
                    if conv > 0.0:
                        ag.mp -= conv
                        ag.vit += conv
            if bool(self.cfg["physics"].get("active_shield_enabled", False)) and ag.shield_on:
                mc_i = float(self.rt.mp_cap[ag.realm])
                s_up = mc_i * float(self.cfg["physics"].get("shield_upkeep_frac", 0.01))
                if ag.mp >= s_up and s_up > 0.0:
                    self._mp_dec(ag, s_up, to_cell=True)
                else:
                    ag.shield_on = False
            # Mist drain & extreme hazard terrain damage (100% conserved to cell)
            ay_m, ax_m = divmod(ag.pos, W.w)
            m_drain = float(self.cfg["world"].get("mist_mp_drain", 0.0) or 0.0)
            if m_drain > 0.0 and W.mist_mask[ay_m, ax_m] == 1:
                paid_m = self._mp_dec(ag, m_drain, to_cell=True)
                rem_m = m_drain - paid_m
                if rem_m > 1e-9:
                    self._vit_dec(ag, rem_m)
            h_dmg = float(self.cfg["world"].get("hazard_dmg", 0.0) or 0.0)
            if h_dmg > 0.0 and W.hazard_mask[ay_m, ax_m] == 1:
                if ag.shield_on and ag.mp > 1e-9:
                    h_ratio = 0.65
                    if ag.weapon is not None:
                        h_ratio *= max(0.55, 1.0 - 0.25 * min(1.5, float(ag.weapon["q"])))
                    paid_h = self._mp_dec(ag, h_dmg * h_ratio, to_cell=True)
                    rem_h = max(0.0, h_dmg - paid_h / max(h_ratio, 1e-6))
                    if rem_h > 1e-9:
                        self._vit_dec(ag, rem_h)
                    if ag.mp <= 1e-9:
                        ag.shield_on = False
                else:
                    self._vit_dec(ag, h_dmg)
            if ag.vit <= 1e-12:
                ag.vit = 0.0
                self._queue_death(ag.aid, "age", None)

    # ---------------------------------------------------------------- deaths
    def _death_settle(self):
        if not self.dead_this_tick:
            return
        seen = set()
        for aid, mode, killer in self.dead_this_tick:
            if aid in seen:
                continue
            seen.add(aid)
            ag = self.agents.get(aid)
            if ag is None:
                continue
            W = self.world
            y, x = self._cell(ag)
            E = max(ag.vit, 0.0) + max(getattr(ag, "mp", 0.0), 0.0) + ag.cult
            # 前辈道果遗泽：筑基期以上(realm>=2)陨落时，若残余灵气充足，凝结一枚上品灵石（能量严格守恒）
            if bool(self.cfg["physics"].get("stone_tiers", False)) and ag.realm >= 2:
                vals = self.cfg["physics"].get("stone_tier_values", [20.0, 60.0, 180.0])
                hi_val = float(vals[2])
                if E >= hi_val:
                    E -= hi_val
                    W.stone_tiers[y, x, 2] += 1
                    W.stones[y, x] = int(W.stone_tiers[y, x].sum())
            W.add_qi_scatter(y, x, E, sigma=self.cfg["physics"]["death_sigma"],
                             trunc=self.cfg["physics"]["death_trunc"])
            if ag.stones:
                if bool(self.cfg["physics"].get("stone_tiers", False)):
                    for t in range(3):
                        W.stone_tiers[y, x, t] += ag.stone_tiers[t]
                        ag.stone_tiers[t] = 0
                    W.stones[y, x] = int(W.stone_tiers[y, x].sum())
                else:
                    W.stones[y, x] += ag.stones
                ag.stones = 0
            if ag.weapon is not None:
                self._drop_artifact(ag.pos, ag.weapon)
                ag.weapon = None
            if ag.spare_weapon is not None:
                self._drop_artifact(ag.pos, ag.spare_weapon)
                ag.spare_weapon = None
            self.stats.on_death(ag, mode)
            self.events.on_death(ag, mode, killer)
            if killer is not None and mode in ("mi", "melee"):
                self._hit_score[killer] = self._hit_score.get(killer, 0.0) + 1.5
                k_ag = self.agents.get(killer)
                if k_ag is not None:
                    k_ag.kills += 1
                    k_ag.benevolence *= 0.3
                    self._cell_meta_update(k_ag)
            self._hall_update(ag)
            if self._is_entity_cortex:
                d_slot = self.slot_of.get(aid)
                rec = self._ec_cycle_start.pop(aid, None)
                if rec is None:
                    rec = self._ec_prev.pop(aid, None)
                else:
                    self._ec_prev.pop(aid, None)
                if d_slot is not None and rec is not None:
                    ep, mp, hp, yp, pa, pd, pb_p = rec
                    dy_dead = np.zeros(N_OUTCOME, dtype=np.float32)
                    dy_dead[0] = -float(yp[0]) - 1.5
                    dy_dead[1] = -float(yp[1])
                    dy_dead[2] = -min(1.5, float(yp[2]))
                    dy_dead[4] = -float(yp[4])
                    dy_dead[5] = -1.0 if mode in ("mi", "melee", "skill") else 0.0
                    self._ec_dead_transitions.append((int(d_slot), ep, mp, hp, pa, pd, dy_dead, pb_p))
            W.occ[ag.pos] = -1
            self.occ_agent[ag.pos] = -1
            self.realm_of_cell[ag.pos] = -1
            self.tag_of_cell[ag.pos] = 0.0
            self.kill_of_cell[ag.pos] = 0.0
            del self.agents[aid]
            slot = self.slot_of.pop(aid, None)
            self.bank.release(slot)      # free the dead brain instead of growing forever
        self.dead_this_tick = []
        self._queued_deaths = set()
        if len(self.agents) < int(self.cfg["evolution"]["guard_threshold"]):
            self._extinction_guard()

    def _hall_update(self, ag):
        hs = int(self.cfg["evolution"]["hall_size"])
        slot = self.slot_of.get(ag.aid)
        if slot is None:
            return
        seqs = [sk.seq for sk in ag.skills]
        self.hall_of_fame.append((float(ag.cult), self.bank.export(slot), seqs))
        self.hall_of_fame.sort(key=lambda t: -t[0])
        del self.hall_of_fame[hs:]

    def _extinction_guard(self):
        cfg = self.cfg["evolution"]
        n = min(int(cfg["respawn_count"]), len(self.hall_of_fame))
        if n == 0:
            return
        W = self.world
        placed = 0
        for i in range(n):
            _cult, net, seqs = self.hall_of_fame[i]
            pos = None
            best_qi = -1.0
            for _ in range(60):
                k = int(self.rng.integers(0, W.size))
                if W.terrain.ravel()[k] == 0 and self.occ_agent[k] < 0:
                    q = W.free_qi.ravel()[k]
                    if q > best_qi:
                        best_qi = q
                        pos = k
            if pos is None:
                continue
            slot = self.bank.new_random(self.rng)
            self.bank.import_(slot, net)
            self.bank.mutate_inplace(slot, self.rng, 0.05, 0.1)
            y, x = divmod(pos, W.w)
            vit = min(float(cfg["respawn_vit"]), W.free_qi[y, x])
            W.free_qi[y, x] -= vit
            ag = self.spawn(pos, vit, network_slot=slot, gen=999)
            # D-029: 英灵殿保存的不只是大脑，还有他记得的功法——否则守卫会亲手抹掉
            # 它本该保护的文化记忆（实测 M2 在 100 回合大饥荒后文化彻底断绝）。
            for k, sq in enumerate(seqs or []):
                if sq is not None and k < len(ag.skills):
                    ag.skills[k].seq = tuple(sq)
            placed += 1
        if placed:
            self.interventions += 1
            self.events.on_intervention(placed)

    # ----------------------------------------------------------------- births
    def _process_births(self):
        if not self._pending_births:
            return
        W = self.world
        maxpop = int(self.cfg["evolution"]["max_pop"])
        for child in self._pending_births:
            if len(self.agents) >= maxpop or self.occ_agent[child.pos] >= 0:
                # birth rejected: vit goes back to the cell and the genome slot is
                # recycled (otherwise slot_of grows without bound at the pop cap)
                y, x = divmod(child.pos, W.w)
                W.free_qi[y, x] += child.vit
                slot = self.slot_of.pop(child.aid, None)
                self.bank.release(slot)
                continue
            W.occ[child.pos] = child.aid
            self.occ_agent[child.pos] = child.aid
            self.realm_of_cell[child.pos] = child.realm
            self.tag_of_cell[child.pos] = child.tag
            self.agents[child.aid] = child
            self.stats.on_birth(child)
        self._pending_births = []

    # ---------------------------------------------------------------- restore
    def restore_agents(self, rows, nets):
        """Restore from checkpoint data supplied by sim/checkpoint.py."""
        from body.agent import Agent
        self.agents = {}
        self.slot_of = {}
        self.occ_agent[:] = -1
        self.world.occ[:] = -1
        # the vectorised sensing path reads these caches; a resume must rebuild them
        self.realm_of_cell[:] = -1
        self.tag_of_cell[:] = 0.0
        self.kill_of_cell[:] = 0.0
        self._wm_prev = {}
        self._wm_cycle_start = {}
        self._hit_score = {}
        self._repro_ok = set()
        self.heard = []
        self.dead_this_tick = []
        self._queued_deaths = set()
        self._pending_births = []
        self._cue_hurt = set()
        self._last_act = {}
        self._pred_cd = {}
        # slot allocation must not consume the world RNG stream, otherwise a resumed
        # run diverges from the uninterrupted one on its very next draw.
        rng_state = self.rng.bit_generator.state
        for d in rows:
            aid = int(d["aid"])
            ag = Agent.from_dict(d)
            slot = self.bank.new_random(self.rng)
            self.bank.import_(slot, {k: np.asarray(v, dtype=np.float32) for k, v in nets[str(aid)].items()})
            self.slot_of[aid] = slot
            self.agents[aid] = ag
            self.occ_agent[ag.pos] = aid
            self.world.occ[ag.pos] = aid
            self._cell_meta_update(ag)
        self.rng.bit_generator.state = rng_state
        self.next_aid = max(self.next_aid, max(self.agents) + 1 if self.agents else 0)
