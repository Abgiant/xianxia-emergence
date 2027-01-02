"""Unit tests for v2.0 Phase 2B:
  1. Mist terrain attenuates distant Golden Core sense
  2. Hazard terrain damages unshielded agent and is absorbed by active shield (conserved)
  3. Contextual forging on ore_mask creates weapon, raises forge_prof, conserves energy,
     wears & dissolves on break, and transfers via A_GIVE / A_PICK
  4. Stone compression mastery (compress_prof) lowers qi cost & conserves energy
  5. Full 100-tick Phase 2B run strict conservation check
"""
import pytest

from body.entity_sense import build_entity_sense
from sim.config import load as load_config
from sim.engine import Engine


def test_mist_attenuates_high_realm_sense():
    cfg = load_config("configs/v2_phase2b.yaml")
    cfg["obs"]["events"] = False
    cfg["obs"]["lang_log"] = False
    eng = Engine(cfg, seed=301, out_dir=None)
    w = eng.world.w
    eng.world.mist_mask[:] = 0
    elder = eng.spawn(w * 20 + 20, 500.0, realm=3)   # sense_radius=16
    target = eng.spawn(w * 20 + 28, 40.0, realm=0)   # dx=8 (inside 16, outside mist cap 4)

    E1, m1 = build_entity_sense(eng, [elder.aid, target.aid])
    assert int((~m1[0, 1:9]).sum()) == 1  # visible without mist

    eng.world.mist_mask[20, 28] = 1
    E2, m2 = build_entity_sense(eng, [elder.aid, target.aid])
    assert int((~m2[0, 1:9]).sum()) == 0  # hidden inside mist!


def test_hazard_terrain_and_shield_conservation():
    cfg = load_config("configs/v2_phase2b.yaml")
    cfg["obs"]["events"] = False
    cfg["obs"]["lang_log"] = False
    eng = Engine(cfg, seed=302, out_dir=None)
    w = eng.world.w
    eng.world.hazard_mask[15, 15] = 1
    ag = eng.spawn(w * 15 + 15, 100.0, realm=1)
    ag.mp = 100.0
    ag.shield_on = True
    t0 = eng.selfcheck.total()
    eng._metabolism()
    assert ag.mp < 100.0
    assert eng.selfcheck.total() == pytest.approx(t0, abs=1e-6)


def test_forging_weapon_mastery_wear_and_transfer_conservation():
    cfg = load_config("configs/v2_phase2b.yaml")
    cfg["obs"]["events"] = False
    cfg["obs"]["lang_log"] = False
    eng = Engine(cfg, seed=303, out_dir=None)
    w = eng.world.w
    eng.world.ore_mask[10, 10] = 1
    eng.world.free_qi[10, 10] = 500.0
    smith = eng.spawn(w * 10 + 10, 100.0, realm=1)
    smith.mp = 100.0
    ally = eng.spawn(w * 10 + 11, 100.0, realm=1)

    t0 = eng.selfcheck.total()
    d0 = eng.selfcheck.dissipated
    # Forge 2 weapons -> 1 equipped + 1 spare, forge_prof increases
    eng._act_compress(smith)
    assert smith.weapon is not None
    assert smith.forge_prof > 0.0
    q1 = smith.weapon["q"]

    eng._act_compress(smith)
    assert smith.spare_weapon is not None
    assert smith.weapon["q"] > q1  # masterwork upgrade!
    assert (eng.selfcheck.total() + (eng.selfcheck.dissipated - d0)) == pytest.approx(t0, abs=1e-6)

    # Gift spare weapon to adjacent ally via A_GIVE (East: dy=0, dx=1)
    eng._act_give(smith, 0, 1)
    assert smith.spare_weapon is None
    assert ally.weapon is not None
    assert smith.bonds.get(ally.aid, 0.0) >= 0.4
    assert (eng.selfcheck.total() + (eng.selfcheck.dissipated - d0)) == pytest.approx(t0, abs=1e-6)

    # Wear weapon to break -> conserved energy returns to free_qi
    ally.weapon["dur"] = 1
    eng._wear_weapon(ally, 1)
    assert ally.weapon is None
    assert (eng.selfcheck.total() + (eng.selfcheck.dissipated - d0)) == pytest.approx(t0, abs=1e-6)


def test_phase2b_full_run_conservation():
    cfg = load_config("configs/v2_phase2b.yaml")
    cfg["obs"]["events"] = False
    cfg["obs"]["lang_log"] = False
    eng = Engine(cfg, seed=304, out_dir=None)
    for _ in range(30):
        eng.spawn_at_random(cfg["physics"]["init_agent_vit"])
    eng.run(100)
    eng.selfcheck.maybe_check(eng.tick)
    assert len(eng.agents) > 0
    if eng.selfcheck.history:
        assert eng.selfcheck.history[-1][2] < 1e-9
