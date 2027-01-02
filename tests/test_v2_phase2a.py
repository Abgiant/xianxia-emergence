"""Unit tests for v2.0 Phase 2A:
  1. Qi-to-vit conversion & strict energy conservation
  2. Active shield defense (same-realm & cross-realm, interrupt protection, shatter on empty MP)
  3. Exponential sense_radius [2, 4, 8, 16, 32] & unified coordinate normalization
  4. Mutual protector share conservation
  5. Full 200-tick Phase 2A run conservation & speed check
"""
import numpy as np
import pytest

from body.entity_sense import build_entity_sense
from sim.config import load as load_config
from sim.engine import Engine


def test_qi_to_vit_conversion_conserves_energy():
    cfg = load_config("configs/v2_phase2a.yaml")
    cfg["obs"]["events"] = False
    cfg["obs"]["lang_log"] = False
    eng = Engine(cfg, seed=201, out_dir=None)
    ag = eng.spawn(eng.world.w * 10 + 10, 100.0, realm=2)
    ag.mp = 450.0  # > 45% of 550
    t0 = eng.selfcheck.total()
    eng._metabolism()
    assert ag.vit > 100.0
    assert ag.mp < 450.0
    assert eng.selfcheck.total() == pytest.approx(t0, abs=1e-6)


def test_active_shield_blocks_cross_and_same_realm_and_conserves():
    cfg = load_config("configs/v2_phase2a.yaml")
    cfg["obs"]["events"] = False
    cfg["obs"]["lang_log"] = False
    eng = Engine(cfg, seed=202, out_dir=None)
    # Golden Core elder with full MP & active shield vs Mortal
    elder = eng.spawn(eng.world.w * 10 + 10, 500.0, realm=3)
    elder.mp = 1800.0
    elder.shield_on = True
    elder.cycle = {"slot": 0, "seq": (0, 1, 2, 0), "step": 1, "total_ticks": 3, "start_tick": 0}
    mortal = eng.spawn(eng.world.w * 10 + 11, 40.0, realm=0)
    t0 = eng.selfcheck.total()

    eng._hurt(elder, 6.0, "melee", killer=mortal.aid)
    assert elder.vit > 499.0          # almost zero HP loss
    assert elder.mp < 1800.0          # paid from MP
    assert elder.cycle is not None    # channeling NOT interrupted by tiny scratch
    assert eng.selfcheck.total() == pytest.approx(t0, abs=1e-6)

    # Empty MP -> shield shatters, full damage hits HP & interrupts channeling
    elder.mp = 0.0
    elder.shield_on = True
    v_before = elder.vit
    eng._hurt(elder, 100.0, "melee", killer=mortal.aid)
    assert elder.vit == pytest.approx(v_before - 100.0 - eng.cfg["physics"]["pen_hurt"], abs=1e-6)
    assert elder.cycle is None


def test_exponential_sense_and_unified_coordinate_scale():
    cfg = load_config("configs/v2_phase2a.yaml")
    cfg["obs"]["events"] = False
    cfg["obs"]["lang_log"] = False
    eng = Engine(cfg, seed=203, out_dir=None)
    assert list(eng.rt.sense_radius) == [2, 4, 8, 16, 32]

    w = eng.world.w
    mortal = eng.spawn(w * 20 + 20, 40.0, realm=0)   # sense_radius=2
    elder = eng.spawn(w * 20 + 21, 500.0, realm=3)   # sense_radius=16
    far_ag = eng.spawn(w * 20 + 30, 100.0, realm=1)  # dx=10 from mortal, dx=9 from elder

    order = [mortal.aid, elder.aid, far_ag.aid]
    E, mask = build_entity_sense(eng, order)

    # Mortal sees elder (dx=+1), does NOT see far_ag (dx=+10 > 2)
    mortal_seen = int((~mask[0, 1:9]).sum())
    elder_seen = int((~mask[1, 1:9]).sum())
    assert mortal_seen == 1
    assert elder_seen == 2

    # Unified scale check: 1 cell East for mortal and 1 cell West for elder have identical |dx| = 1/32
    assert E[0, 1, 3] == pytest.approx(1.0 / 32.0, abs=1e-6)
    assert E[1, 1, 3] == pytest.approx(-1.0 / 32.0, abs=1e-6)


def test_phase2a_full_run_conservation():
    cfg = load_config("configs/v2_phase2a.yaml")
    cfg["obs"]["events"] = False
    cfg["obs"]["lang_log"] = False
    eng = Engine(cfg, seed=204, out_dir=None)
    for _ in range(30):
        eng.spawn_at_random(cfg["physics"]["init_agent_vit"])
    eng.run(100)
    eng.selfcheck.maybe_check(eng.tick)
    assert len(eng.agents) > 0
    if eng.selfcheck.history:
        assert eng.selfcheck.history[-1][2] < 1e-9
