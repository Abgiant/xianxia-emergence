"""Tests for 3-tier MP-only spirit stones and GPU WorldModelBank lifetime learning."""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from sim.config import load
from sim.engine import Engine
from brain.world_model import WorldModelBank, N_OUTCOME


def test_tiered_stones_mp_only_and_conservation():
    cfg = load("configs/m2_route_a.yaml")
    eng = Engine(cfg, 71, out_dir=None)
    cy, cx = eng.world.h // 2, eng.world.w // 2
    eng.cfg["physics"]["vein_drop_p"] = 1.0
    eng.world.free_qi[cy, cx] = 500.0
    ag = eng.spawn(cy * eng.world.w + (cx - 1), 80.0)
    t0 = eng.selfcheck.total()

    # Strike rich vein cell -> drops tier-2 (180 qi) high-grade stone
    eng._act_melee(ag, 0, 1)
    assert eng.world.stone_tiers[cy, cx, 2] >= 1
    assert eng.selfcheck.total() == pytest.approx(t0, abs=1e-6)

    # Move onto center, pick up high-grade stone, consume -> restores MP (NOT vit)
    ag.pos = cy * eng.world.w + cx
    eng._act_pickup(ag)
    assert ag.stone_tiers[2] == 1
    vit_before = ag.vit
    ag.mp = 0.0
    # Adjust t0 for mp=0? ag.mp was already 0.0 on spawn!
    eng._act_consume(ag)
    assert ag.vit == pytest.approx(vit_before, abs=1e-9)   # 灵石不再回血
    assert ag.mp == pytest.approx(eng.rt.mp_cap[ag.realm], abs=1e-6)  # 专职回蓝，溢出回地块
    assert eng.selfcheck.total() == pytest.approx(t0, abs=1e-6)


def test_world_model_lifetime_learning_prefers_rewarding_action():
    rng = np.random.default_rng(7)
    bank = WorldModelBank(in_dim=60, h1=32, k_sig=9, wm_lr=0.08, hysteresis=0.0, device="auto")
    slot = bank.new_random(rng)
    # Fix a positive cult/vit drive in this unit test to verify online MSE prediction learning
    bank.drives[slot] = np.array([1.0, 0.5, 1.0, 0.5, 0.5, 1.0, 0.5, 0.5, 0.0], dtype=np.float32)
    bank._gpu_dirty = True
    slots = np.array([slot], dtype=np.int64)
    X = rng.normal(0, 0.5, (1, 60)).astype(np.float32)

    # Teach online: action 2 (execute_1) gives +0.5 cult; action 5 (explore) gives -0.5 vit
    dy_good = np.array([[0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    dy_bad = np.array([[-0.5, 0.0, 0.0, 0.0, 0.0, -0.5, 0.0, 0.0]], dtype=np.float32)
    for _ in range(25):
        bank.learn_step(slots, X, np.array([2]), np.array([0]), dy_good, X)
        bank.learn_step(slots, X, np.array([5]), np.array([0]), dy_bad, X)

    a_logits, _, _, _ = bank.forward(slots, X)
    assert a_logits[0, 2] > a_logits[0, 5] + 0.3


def test_world_model_engine_smoke_and_conservation():
    cfg = load("configs/m2_route_a.yaml")
    cfg["world"]["h"] = 32
    cfg["world"]["w"] = 32
    cfg["world"]["center_eye_rate"] = 0.0
    cfg["world"]["surges"] = None
    eng = Engine(cfg, 73, out_dir=None)
    for _ in range(15):
        eng.spawn_at_random(50.0)
    t0 = eng.selfcheck.total()
    for _ in range(30):
        eng.step()
    assert eng._is_world_model is True
    adj_total = eng.selfcheck.total() + eng.selfcheck.dissipated - eng.selfcheck.sourced
    assert abs(adj_total - t0) / abs(t0) < 1e-9
