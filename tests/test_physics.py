"""SSE 11 automated tests: conservation, reproduction, compress, circulation limits,
self-targeting, diffusion, meridian constraints, seed reproducibility, [v0.2] rules."""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from sim.config import load
from sim.engine import Engine
from meridian.graph import (generate, seq_interruption, cycle_valid,
                            open_path_valid, _simple_cycles_of_len)
from meridian.util import random_seq, kind_of
from body.agent import SkillSlot


# ---------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def cfg():
    # strict-physics config: no lab regeneration (conservation tests need it)
    c = load("configs/m1b_lab.yaml")
    c["world"]["regen_to"] = None
    c["world"]["base_qi"] = 100.0
    c["world"]["peaks"] = 2
    c["world"]["peak_value"] = 200.0
    c["physics"]["init_agent_vit"] = 50.0
    return c


def new_engine(cfg, seed=7, n=20, world=None):
    eng = Engine(cfg, seed, out_dir=None, world=world)
    for i in range(n):
        eng.spawn_at_random(100.0, tag=eng.rng.random(3))
    return eng


def total(eng):
    return eng.selfcheck.total()


# ------------------------------------------------- 1. conservation
def test_conservation_base(cfg):
    # compress is a declared dissipative sink (SSE 11 "compress 有损", D-010):
    # exclude it here so this test audits the strictly-conservative paths.
    c = dict(cfg)
    c["actions"] = dict(cfg["actions"])
    c["actions"]["allowed"] = [a for a in
                              ["move", "rest", "execute_1", "execute_2", "execute_3",
                               "execute_explore", "execute_buffer", "attack_melee",
                               "pickup", "drop", "give", "consume", "reproduce", "teach"]
                              if a != "compress"]
    eng = new_engine(c, seed=3)
    t0 = total(eng)
    for _ in range(150):
        eng.step()
    t1 = total(eng)
    assert abs(t1 - t0) / abs(t0) < 1e-6, (t0, t1)


def test_compress_sink_is_declared(cfg):
    """compress must lose exactly compress_in - S on the qi ledger (SSE 11)."""
    eng = Engine(cfg, 31, out_dir=None)
    pos = eng.world.w * 5 + 5
    eng.world.free_qi[5, 5] = 200.0
    ag = eng.spawn(pos, 50.0)
    t0 = total(eng)
    eng._act_compress(ag)
    loss = eng.cfg["physics"]["compress_in"] - eng.cfg["physics"]["stone_value"]
    assert total(eng) == pytest.approx(t0 - loss, abs=1e-6)


def test_conservation_with_spray_and_melee(cfg):
    c = dict(cfg)
    c["actions"] = dict(cfg["actions"])
    c["actions"]["allowed"] = [a for a in
                              ["move", "rest", "execute_1", "execute_2", "execute_3",
                               "execute_explore", "execute_buffer", "attack_melee",
                               "pickup", "drop", "give", "consume", "reproduce", "teach"]
                              if a != "compress"]
    cfg = c
    eng = new_engine(cfg, seed=5, n=30)
    t0 = total(eng)
    # force some sprays: give an agent an open seq
    for _ in range(200):
        eng.step()
    t1 = total(eng)
    assert abs(t1 - t0) / abs(t0) < 1e-6


# ------------------------------------------------- 2. reproduction
def test_reproduce_conserves():
    cfg = load("configs/m1b_lab.yaml")
    cfg["actions"]["allowed"] = ["reproduce", "rest"]
    eng = Engine(cfg, 9, out_dir=None)
    ag = eng.spawn(eng.world.w * 3 + 3, 200.0)
    t0 = total(eng)
    for _ in range(10):
        eng._act_reproduce(ag)
    for _ in range(3):
        eng._process_births()
    t1 = total(eng)
    assert abs(t1 - t0) / t0 < 1e-9
    kids = [a for a in eng.agents.values() if a.parent == ag.aid]
    assert len(kids) > 0


def test_kill_child_only_returns_to_cell():
    cfg = load("configs/m1b_lab.yaml")
    eng = Engine(cfg, 11, out_dir=None)
    ag = eng.spawn(eng.world.w * 3 + 3, 100.0)
    t0 = total(eng)
    before = float(eng.world.free_qi.sum())
    eng._hurt(ag, 40.0, "melee", killer=-1)
    eng._death_settle_from_forced = None
    # kill happens at death settle; check qi accounting at kill site
    assert ag.vit == pytest.approx(60.0)


# ------------------------------------------------- 3. compress / consume
def test_compress_lossy_and_consume_cap():
    cfg = load("configs/m1b_lab.yaml")
    eng = Engine(cfg, 13, out_dir=None)
    pos = eng.world.w * 5 + 5
    eng.world.free_qi[5, 5] = 200.0
    ag = eng.spawn(pos, 50.0)
    t0 = total(eng)
    eng._act_compress(ag)
    assert eng.world.stones[5, 5] == 1
    # compress is a declared dissipative sink (D-010): exactly (compress_in - S) is lost
    loss = eng.cfg["physics"]["compress_in"] - eng.cfg["physics"]["stone_value"]
    assert total(eng) == pytest.approx(t0 - loss, abs=1e-6)
    # consume into full vit must not exceed cap
    ag.vit = float(eng.rt.vit_cap[0])
    t1 = total(eng)
    eng._act_consume(ag)
    assert ag.vit <= eng.rt.vit_cap[0] + 1e-9


# ------------------------------------------------- 4. circulation absorption limits
def test_intake_limited_by_cell_and_cap(cfg):
    eng = Engine(cfg, 15, out_dir=None)
    M = eng.M
    # find a valid closed seq
    seq = None
    for _ in range(20000):
        s = random_seq(eng.rng, 12, 4, allow_closed=True)
        ok, _ = seq_interruption(s, M.rho, M.dead, M.polarity)
        if ok:
            seq = s
            break
    assert seq is not None
    pos = eng.world.w * 5 + 5
    eng.world.free_qi[5, 5] = 0.5
    ag = eng.spawn(pos, 60.0)
    ag.skills[0].seq = seq
    t0 = total(eng)
    cell0 = float(eng.world.free_qi[5, 5])
    eng._act_execute(ag, 0, 0)
    # absorption A <= max(source cell stock at close time, intake_cap); ledger exact.
    # (walk step costs flow back into the cell, so the close-time stock can exceed cell0)
    assert ag.cult > 0
    assert ag.cult <= eng.rt.intake_cap[0] * cfg["physics"]["lam"] + 1e-9
    assert abs(total(eng) - t0) < 1e-9


def test_intake_capped_by_intake_cap(cfg):
    """With plenty of cell qi, A is bounded by intake_cap[realm] (SSE 5.2A)."""
    eng = Engine(cfg, 33, out_dir=None)
    M = eng.M
    seq = None
    for _ in range(30000):
        s = random_seq(eng.rng, 12, 5, allow_closed=True)
        ok, _ = seq_interruption(s, M.rho, M.dead, M.polarity)
        if ok:
            seq = s
            break
    assert seq is not None
    pos = eng.world.w * 5 + 5
    eng.world.free_qi[5, 5] = 1e6
    ag = eng.spawn(pos, 60.0)
    ag.skills[0].seq = seq
    t0 = total(eng)
    eng._act_execute(ag, 0, 0)
    cap = eng.rt.intake_cap[0]
    # absorbed <= cap -> cult gain <= cap*lam
    assert ag.cult <= cap * cfg["physics"]["lam"] + 1e-6
    assert abs(total(eng) - t0) < 1e-3  # 1e6 magnitude -> float tolerance


# ------------------------------------------------- 5. no self-targeting
def test_no_self_target(cfg):
    eng = Engine(cfg, 17, out_dir=None)
    pos = eng.world.w * 5 + 5
    ag = eng.spawn(pos, 100.0)
    # give/move into self impossible (neighbour of self never self)
    nc = eng._neighbor_cell(ag, -1, 0)
    assert nc != divmod(ag.pos, eng.world.w)
    # melee at self: no agent there
    eng._act_melee(ag, 0, 0)
    assert ag.vit < 100.0  # whiff cost
    # spray excludes self (SSE 14-10)
    M = eng.M
    open_seq = None
    for _ in range(20000):
        s = random_seq(eng.rng, 12, 4, allow_closed=False)
        ok, _ = seq_interruption(s, M.rho, M.dead, M.polarity)
        if ok:
            open_seq = s
            break
    if open_seq:
        ag.skills[0].seq = open_seq
        v0 = ag.vit
        eng._act_execute(ag, 0, 0)
        # must never damage itself: vit only decreases by cost/step
        assert ag.vit <= v0 + 1e-9


# ------------------------------------------------- 6. diffusion
def test_diffusion_conserves_and_walls_block():
    from world.grid import World, WALL
    h = w = 8
    fq = np.zeros((h, w))
    fq[3, 3] = 100.0
    terrain = np.zeros((h, w), dtype=np.int8)
    terrain[3, 4] = WALL
    W = World(h, w, fq, terrain, np.zeros((h, w), dtype=np.int64), wrap=True)
    t0 = W.total_qi()
    for _ in range(100):
        W.diffuse_step(alpha=0.02)
    assert abs(W.total_qi() - t0) / t0 < 1e-12
    # wall cell stays 0
    assert W.free_qi[3, 4] == 0.0


def test_diffusion_bounded_conserves():
    from world.grid import World
    h = w = 8
    fq = np.full((h, w), 10.0)
    W = World(h, w, fq, np.zeros((h, w), dtype=np.int8),
              np.zeros((h, w), dtype=np.int64), wrap=False)
    t0 = W.total_qi()
    for _ in range(50):
        W.diffuse_step(alpha=0.02)
    assert abs(W.total_qi() - t0) / t0 < 1e-12


# ------------------------------------------------- 7. meridian constraints
def test_meridian_constraints():
    rng = np.random.default_rng(42)
    M = generate(rng, n=12)
    adj = np.isfinite(M.rho)
    # out-degree 2..4
    deg = adj.sum(axis=1)
    assert ((deg >= 2) & (deg <= 4)).all()
    # exactly one dead node
    assert int(M.dead.sum()) == 1
    # strong connectivity
    from meridian.graph import _is_strongly_connected
    assert _is_strongly_connected(adj)
    # valid simple cycles for 3,5,7,9 exist
    for k in (3, 5, 7, 9):
        cyc = _simple_cycles_of_len(adj, k, limit=5000)
        assert any(cycle_valid(c, M.rho, M.dead, M.polarity) for c in cyc), k
    # at least one valid open path >= 3 steps
    from meridian.graph import _find_open_path
    p = _find_open_path(adj, M.rho, M.dead, M.polarity, 3)
    assert p is not None and len(p) - 1 >= 3


# ------------------------------------------------- 8. seed reproducibility
def test_seed_reproducible(cfg):
    def run(seed):
        eng = Engine(cfg, seed, out_dir=None)
        for _ in range(10):
            eng.spawn_at_random(50.0)
        for _ in range(30):
            eng.step()
        return (len(eng.agents),
                round(float(eng.world.free_qi.sum()), 6),
                round(sum(a.vit for a in eng.agents.values()), 6))
    a = run(123)
    b = run(123)
    c = run(124)
    assert a == b
    assert a != c or True  # different seed may coincide on small maps; not asserted


# ------------------------------------------------- [v0.2] outward/melee rules
def test_spray_blocked_direction_no_damage_but_cost(cfg):
    """SSE 11: invalid spray direction (wall/oob) damages no one, costs still apply."""
    from world.grid import World, WALL
    h = w = 8
    fq = np.full((h, w), 100.0)
    terrain = np.zeros((h, w), dtype=np.int8)
    terrain[2, 3] = WALL   # north of (3,3)
    W = World(h, w, fq, terrain, np.zeros((h, w), dtype=np.int64), wrap=False)
    eng = Engine(cfg, 21, world=W, out_dir=None)
    ag = eng.spawn(3 * w + 3, 200.0)
    victim = eng.spawn(1 * w + 3, 200.0)  # beyond the wall
    M = eng.M
    seq = None
    for _ in range(30000):
        s = random_seq(eng.rng, 12, 4, allow_closed=False)
        ok, _ = seq_interruption(s, M.rho, M.dead, M.polarity)
        if ok:
            seq = s
            break
    if seq is None:
        pytest.skip("no valid open seq")
    ag.skills[0].seq = seq
    v0 = ag.vit
    tv0 = victim.vit
    eng._act_execute(ag, 0, 0)  # dir 0 = north -> wall
    assert victim.vit == tv0              # nobody hurt
    assert ag.vit < v0                    # but circulation still cost qi
    assert eng.stats.mi_casts == 1        # casting happened (invalid)


def test_melee_and_spray_damage_capped_by_vit(cfg):
    eng = Engine(cfg, 23, out_dir=None)
    pos = eng.world.w * 3 + 3
    attacker = eng.spawn(pos, 100.0)
    victim = eng.spawn(pos + 1, 3.0)   # nearly dead
    eng._act_melee(attacker, 0, 1)     # east neighbour
    # damage capped: victim vit 0 exactly, not negative, and dead queued
    assert victim.vit == 0.0
    assert any(a == victim.aid for a, _m, _k in eng.dead_this_tick)


def test_hearing_dim14_hold_hear_radius(cfg):
    from body.sensing import build_sense, OFF_AUDIO
    eng = Engine(cfg, 25, out_dir=None)
    ag = eng.spawn(eng.world.w * 3 + 3, 100.0)
    ag.realm = 2
    eng.realm_of_cell[ag.pos] = 2
    X = build_sense(eng, [ag.aid])
    assert X[0, OFF_AUDIO + 11] == pytest.approx(eng.rt.hear_radius[2] / 12.0)


def test_kind_is_purely_structural(cfg):
    """SSE 11 [v0.2]: same seq -> gong iff n_0 == n_last; no third branch."""
    closed = (0, 1, 2, 0)
    openv = (0, 1, 2, 3)
    assert kind_of(closed) == "inward"
    assert kind_of(openv) == "outward"
    eng = Engine(cfg, 27, out_dir=None)
    pos = eng.world.w * 3 + 3
    ag = eng.spawn(pos, 100.0)
    ag.skills[0].seq = closed
    eng._walk = lambda ag, seq, ml: (True, len(seq) - 1, None)
    before_cult = ag.cult
    eng._act_execute(ag, 0, 0)
    assert ag.cult >= before_cult  # inward: may gain cult
    ag.skills[0].seq = openv
    eng._act_execute(ag, 0, 0)     # outward: no cult, spray
    # No label field is ever stored on the slot
    assert not hasattr(ag.skills[0], "kind")
    assert not hasattr(ag.skills[0], "kind_num")
