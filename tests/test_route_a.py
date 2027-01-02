"""Tests for Route A mechanics: multi-tick channeling, bonds, guided explore,
inheritance balance, and optional CUDA GenomeBank parity."""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from sim.config import load
from sim.engine import Engine, A_MOVE, A_EX1, A_REST
from meridian.util import kind_of, explore_mutate_guided
from meridian.graph import cycle_valid, _simple_cycles_of_len
from brain.net import GenomeBank


def _route_a_cfg():
    c = load("configs/m2_route_a.yaml")
    c["world"]["regen_to"] = None
    c["world"]["base_qi"] = 100.0
    c["world"]["peaks"] = 2
    c["world"]["peak_value"] = 200.0
    c["physics"]["ambient_gain"] = 0.0
    return c


def _find_valid_cycle(eng, k=3):
    adj = np.isfinite(eng.M.rho)
    for c in _simple_cycles_of_len(adj, k, limit=5000):
        seq = tuple(c) + (c[0],)
        if cycle_valid(seq, eng.M.rho, eng.M.dead, eng.M.polarity):
            return seq
    return None


def test_channeling_immobility_and_interrupt():
    cfg = _route_a_cfg()
    eng = Engine(cfg, 11, out_dir=None)
    cyc = _find_valid_cycle(eng, 3) or _find_valid_cycle(eng, 4)
    if cyc is None:
        pytest.skip("no valid cycle found in meridian")
    pos = eng.world.w * 5 + 5
    eng.world.free_qi[5, 5] = 500.0
    ag = eng.spawn(pos, 100.0)
    ag.skills[0].seq = cyc
    t0 = eng.selfcheck.total()

    # Start channeling (L>=3 -> total_ticks >= 2)
    eng._resolve(A_EX1, 0, 0, ag)
    assert ag.cycle is not None
    start_pos = ag.pos
    cult_before = ag.cult

    # Attempting to move while channeling should not change position
    eng._resolve(A_MOVE, 1, 0, ag)
    assert ag.pos == start_pos

    # Finish remaining ticks if still channeling
    while ag.cycle is not None:
        eng._resolve(A_MOVE, 1, 0, ag)
    assert ag.cult > cult_before
    assert eng.selfcheck.total() == pytest.approx(t0, abs=1e-6)

    # Now test interruption by damage
    eng._resolve(A_EX1, 0, 0, ag)
    assert ag.cycle is not None
    attacker = eng.spawn(eng.world.w * 5 + 6, 100.0)
    vit_before = ag.vit
    eng._hurt(ag, 5.0, "melee", killer=attacker.aid)
    assert ag.cycle is None
    assert ag.vit < vit_before - 5.0  # pen_hurt also deducted
    assert eng.selfcheck.total() == pytest.approx(t0, abs=1e-6)


def test_bonds_and_resonance_conserve_qi():
    cfg = _route_a_cfg()
    eng = Engine(cfg, 17, out_dir=None)
    p = eng.spawn(eng.world.w * 6 + 6, 150.0)
    c = eng._make_child(p, eng.world.w * 6 + 7)
    assert c.bonds[p.aid] == pytest.approx(0.5)
    assert p.bonds[c.aid] == pytest.approx(0.5)

    # Teach strengthens bond
    p.skills[0].seq = (0, 1, 2, 0)
    eng.agents[c.aid] = c
    eng.occ_agent[c.pos] = c.aid
    eng._act_teach(p, 0, 1)
    assert p.bonds[c.aid] > 0.5

    # Attacking weakens bond
    eng._hurt(c, 5.0, "melee", killer=p.aid)
    assert c.bonds.get(p.aid, 0.0) < 0.5


def test_guided_explore_grows_valid_cycles():
    cfg = _route_a_cfg()
    eng = Engine(cfg, 23, out_dir=None)
    base = _find_valid_cycle(eng, 3) or _find_valid_cycle(eng, 4)
    if base is None:
        pytest.skip("no valid cycle")
    longer_valid = 0
    for _ in range(40):
        cand = explore_mutate_guided(base, eng.M, eng.rng, max_len=12, guided_p=1.0)
        if (kind_of(cand) == "inward" and len(cand) > len(base) and
                cycle_valid(cand, eng.M.rho, eng.M.dead, eng.M.polarity)):
            longer_valid += 1
    assert longer_valid > 0


def test_mi_inherit_preference():
    cfg = _route_a_cfg()
    cfg["skills"]["decouple_gong_mi"] = False
    cfg["brain"]["no_primary_bias"] = False
    cfg["brain"]["mi_inherit_p"] = 0.0
    eng = Engine(cfg, 29, out_dir=None)
    p = eng.spawn(eng.world.w * 4 + 4, 150.0)
    p.skills[0].seq = (0, 1, 2)       # outward (mi)
    p.skills[1].seq = (0, 1, 2, 0)    # inward (gong)
    p.skills[1].mean_yield = 10.0
    c = eng._make_child(p, eng.world.w * 4 + 5)
    assert kind_of(c.skills[0].seq) == "inward"


def test_gpu_cpu_forward_parity():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    rng = np.random.default_rng(42)
    b_cpu = GenomeBank(60, 32, 24, 9, device="cpu")
    b_gpu = GenomeBank(60, 32, 24, 9, device="cuda")
    slots = [b_cpu.new_random(rng) for _ in range(8)]
    for s in slots:
        d = b_cpu.export(s)
        s2 = b_gpu._take()
        b_gpu.import_(s2, d)
    X = rng.normal(0, 1, (8, 60)).astype(np.float32)
    a1, d1, s1, m1 = b_cpu.forward(np.array(slots), X)
    a2, d2, s2, m2 = b_gpu.forward(np.array(slots), X)
    assert np.allclose(a1, a2, atol=1e-5)
    assert np.allclose(d1, d2, atol=1e-5)
    assert np.allclose(s1, s2, atol=1e-5)
    assert np.allclose(m1, m2, atol=1e-5)


def test_separate_mp_and_10tick_rest():
    cfg = _route_a_cfg()
    eng = Engine(cfg, 31, out_dir=None)
    pos = eng.world.w * 5 + 5
    eng.world.free_qi[5, 5] = 1000.0
    ag = eng.spawn(pos, 100.0)
    t0 = eng.selfcheck.total()

    assert ag.mp == 0.0
    mp_cap = eng.rt.mp_cap[ag.realm]
    # 10 rest ticks should fill mp to mp_cap without adding cult
    for _ in range(10):
        eng._resolve(A_REST, 0, 0, ag)
    assert ag.mp == pytest.approx(mp_cap, abs=1e-6)
    assert ag.cult == 0.0
    assert eng.selfcheck.total() == pytest.approx(t0, abs=1e-6)

    # Casting mi into empty air wastes mp (not vit) and still conserves total qi
    ag.skills[0].seq = (0, 1, 2)
    vit_before = ag.vit
    eng._spray(ag, ag.skills[0], ag.skills[0].seq, 0, 2)
    assert ag.vit == pytest.approx(vit_before, abs=1e-9)
    assert ag.mp < mp_cap
    assert ag.last_action_ok is False
    assert eng.selfcheck.total() == pytest.approx(t0, abs=1e-6)


def test_proficiency_and_max_mi_slots():
    cfg = _route_a_cfg()
    cfg["skills"]["decouple_gong_mi"] = False
    cfg["skills"]["max_mi_slots"] = 1
    eng = Engine(cfg, 37, out_dir=None)
    ag = eng.spawn(eng.world.w * 5 + 5, 100.0)
    ag.skills[0].seq = (0, 1, 2, 0)
    ag.skills[0].mean_yield = 5.0
    ag.skills[1].seq = (0, 1, 2)  # already 1 mi slot
    ag.skills[1].mean_yield = 10.0

    # New mi with higher yield replaces slot 1 (existing mi), not slot 0 (gong)
    eng._record_skill(ag, ag.skills[3], (1, 2, 3), 50.0, "mi")
    assert kind_of(ag.skills[0].seq) == "inward"
    assert ag.skills[1].seq == (1, 2, 3)

    # Proficiency is bounded in [0, 1]
    eng.world.free_qi[5, 5] = 1000.0
    for _ in range(5):
        eng._complete_cycle(ag, ag.skills[0], ag.skills[0].seq, 0, False)
    assert 0.0 < ag.skills[0].proficiency <= 1.0


def test_center_peak_and_dynamic_miss_practice():
    cfg = load("configs/m2_route_a.yaml")
    eng = Engine(cfg, 43, out_dir=None)
    cy, cx = eng.world.h // 2, eng.world.w // 2
    center_qi = eng.world.free_qi[cy, cx]
    assert center_qi >= 499.0
    # All outer cells strictly below or equal to center maximum
    assert np.all(eng.world.free_qi <= center_qi + 1e-6)

    # Spawned agents must stay outside center_exclude_r
    for _ in range(15):
        ag = eng.spawn_at_random(50.0)
        assert ag is not None
        ay, ax = divmod(ag.pos, eng.world.w)
        dy = min(abs(ay - cy), eng.world.h - abs(ay - cy))
        dx = min(abs(ax - cx), eng.world.w - abs(ax - cx))
        assert max(dy, dx) > 8

    # Empty-cast mifa trains proficiency slightly and scales radius with realm/h[0]
    ag.realm = 4
    ag.mp = eng.rt.mp_cap[4]
    ag.h[0] = 1.0  # request max radius
    ag.skills[0].seq = (0, 1, 2)
    eng._spray(ag, ag.skills[0], ag.skills[0].seq, 0, 2)
    assert ag.skills[0].proficiency > 0.0


def test_vein_stone_drop_crowd_penalty_and_predator():
    cfg = load("configs/m2_route_a.yaml")
    eng = Engine(cfg, 51, out_dir=None)
    cy, cx = eng.world.h // 2, eng.world.w // 2
    assert eng.world.vein_mask[cy, cx] == 1

    # Melee on vein cell converts free_qi to stone conserving total qi
    eng.cfg["physics"]["vein_drop_p"] = 1.0
    eng.world.free_qi[cy, cx] = 500.0
    stones_before = int(eng.world.stones[cy, cx])
    ag = eng.spawn(cy * eng.world.w + (cx - 1), 100.0)
    t0 = eng.selfcheck.total()
    eng._act_melee(ag, 0, 1)  # strike East -> (cy, cx)
    assert eng.world.stones[cy, cx] == stones_before + 1
    assert eng.selfcheck.total() == pytest.approx(t0, abs=1e-6)

    # Predator mode spawns and hunts nearest prey
    pcfg = load("configs/lang_predator_24.yaml")
    peng = Engine(pcfg, 53, out_dir=None)
    for _ in range(5):
        peng.spawn_at_random(100.0)
    for _ in range(5):
        peng.step()
    preds = [a for a in peng.agents.values() if a.is_predator]
    assert len(preds) == pcfg["predator"]["count"]


def test_tiered_mifa_cost_and_damage():
    cfg = load("configs/m2_route_a.yaml")
    eng = Engine(cfg, 61, out_dir=None)
    ag_low = eng.spawn(eng.world.w * 2 + 2, 100.0)
    ag_ult = eng.spawn(eng.world.w * 2 + 10, 100.0)
    mp_cap = float(eng.rt.mp_cap[0])
    ag_low.mp = mp_cap
    ag_ult.mp = mp_cap
    ag_low.skills[0].seq = (0, 1, 2)                   # L=2 (低品质 ~5%)
    ag_ult.skills[0].seq = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)  # L=9 (满蓝 100% 绝招)

    eng._spray(ag_low, ag_low.skills[0], ag_low.skills[0].seq, 0, 2)
    cost_low = mp_cap - ag_low.mp
    eng._spray(ag_ult, ag_ult.skills[0], ag_ult.skills[0].seq, 0, 9)
    cost_ult = mp_cap - ag_ult.mp

    assert cost_low <= mp_cap * 0.15  # 低品质耗蓝极低，可频繁练习
    assert cost_ult >= mp_cap * 0.70  # 最高品级杀招耗蓝 70%~100%
    assert ag_ult.mp >= 0.0


def test_realm_hp_mp_passive_regen_and_lethality():
    cfg = load("configs/m2_route_a.yaml")
    eng = Engine(cfg, 67, out_dir=None)
    ag0 = eng.spawn(eng.world.w * 2 + 2, 20.0, realm=0)
    ag1 = eng.spawn(eng.world.w * 2 + 3, 100.0, realm=1)
    eng.world.free_qi[2, 2] = 500.0
    eng.world.free_qi[2, 3] = 500.0
    t0 = eng.selfcheck.total()

    # Passive MP regen scales with realm without channeling/resting
    eng._metabolism()
    assert ag0.mp == pytest.approx(eng.rt.mp_cap[0] * 0.015, abs=1e-6)
    assert ag1.mp == pytest.approx(eng.rt.mp_cap[1] * 0.015, abs=1e-6)
    assert eng.selfcheck.total() == pytest.approx(t0, abs=1e-6)

    # Low realm (凡人) rest heals slowly (0.55), higher realm (炼气期) heals faster (2.5)
    v0_before, v1_before = ag0.vit, ag1.vit
    eng._act_rest(ag0)
    eng._act_rest(ag1)
    assert ag0.vit - v0_before == pytest.approx(0.60 / (1.0 + 0.5 * 0.55), abs=1e-4)  # adjacent rival ag1 applies crowd penalty
    assert ag1.vit - v1_before == pytest.approx(2.5 / (1.0 + 0.5 * 0.55), abs=1e-4)

    # Crossing 1 realm (炼气期 -> 凡人) deals one-shot melee damage (45 >= 40 cap)
    ag0.vit = 40.0
    eng._act_melee(ag1, 0, -1)
    assert ag0.vit == pytest.approx(0.0, abs=1e-6)
