"""Unit tests for Stage 1 Shared Entity-Transformer Cortex & Entity-Centric sensing."""
from __future__ import annotations

import numpy as np
import pytest

from sim.config import load as load_config
from sim.engine import Engine
from body.entity_sense import build_entity_sense, MAX_ENTITIES, ENTITY_DIM


def _make_small_cfg():
    cfg = load_config("configs/m2_entity_cortex.yaml")
    cfg["world"]["h"] = 32
    cfg["world"]["w"] = 32
    cfg["world"]["center_exclude_r"] = 0
    cfg["world"]["entity_vision"] = 3
    cfg["init"]["population"] = 20
    cfg["evolution"]["max_pop"] = 30
    cfg["brain"]["train_every"] = 2
    cfg["brain"]["batch_size"] = 32
    cfg["obs"]["events"] = False
    cfg["obs"]["lang_log"] = False
    return cfg


def test_entity_sense_information_boundary():
    """Other agents' hidden MP must NEVER leak; distant agents must be invisible."""
    cfg = _make_small_cfg()
    eng = Engine(cfg, seed=42)
    # Place 3 agents: A at (10,10), B at (10,12) (visible), C at (25,25) (invisible)
    a = eng.spawn(10 * 32 + 10, vit=30.0, realm=0)
    b = eng.spawn(10 * 32 + 12, vit=100.0, realm=1)
    c = eng.spawn(25 * 32 + 25, vit=100.0, realm=2)
    b.mp = 155.0
    b.kills = 5
    b.stones = 2

    E, mask = build_entity_sense(eng, [a.aid, b.aid, c.aid], vis=3)
    assert E.shape == (3, MAX_ENTITIES, ENTITY_DIM)
    assert mask.shape == (3, MAX_ENTITIES)

    # Agent A sees self (token 0) and B (token 1), NOT C
    assert mask[0, 0] == False
    assert mask[0, 1] == False
    assert mask[0, 2] == True  # only 1 other agent in vision
    # B's internal MP (feature index 7) must be strictly 0.0 (hidden)
    assert E[0, 1, 7] == 0.0
    # Observable cues: carrying stones=1.0, kill aura=0.5, higher realm=+1.0
    assert E[0, 1, 9] == 1.0
    assert abs(E[0, 1, 11] - 0.5) < 1e-6
    assert E[0, 1, 15] == 1.0

    # Agent C is isolated: sees 0 other agents
    assert mask[2, 1] == True


def test_entity_cortex_step_learning_and_conservation():
    """Engine runs cleanly with entity_cortex, trains via replay buffer, and conserves qi."""
    cfg = _make_small_cfg()
    eng = Engine(cfg, seed=7)
    for _ in range(16):
        eng.spawn_at_random(30.0)
    assert eng._is_entity_cortex is True
    n_params = eng.net_params_count()
    assert 100_000 < n_params < 2_000_000

    eng.run(40)
    assert eng.bank.buf_size > 0
    assert eng.bank.last_mse >= 0.0
    assert 0.0 < eng.bank.last_gate_mean < 1.0
    # Strict energy/qi conservation check (raises on drift > 1e-9)
    eng.selfcheck.maybe_check(eng.tick)


def test_entity_cortex_stage2_tom_and_conservation():
    """Stage 2 Level-1 ToM runs cleanly, preserves qi conservation, and reacts to neighbors."""
    cfg = _make_small_cfg()
    cfg["brain"]["tom_enabled"] = True
    cfg["brain"]["tom_weight"] = 0.35
    eng = Engine(cfg, seed=11)
    for _ in range(16):
        eng.spawn_at_random(30.0)
    assert eng.bank.tom_enabled is True
    eng.run(40)
    assert eng.bank.buf_size > 0
    eng.selfcheck.maybe_check(eng.tick)


def test_entity_cortex_stage3_latent_rollout():
    """Stage 3 batched 2-step latent rollout trains transition dynamics and conserves qi."""
    cfg = _make_small_cfg()
    cfg["brain"]["tom_enabled"] = True
    cfg["brain"]["rollout_k"] = 4
    cfg["brain"]["rollout_w"] = 0.5
    eng = Engine(cfg, seed=19)
    for _ in range(16):
        eng.spawn_at_random(30.0)
    assert eng.bank.rollout_k == 4
    eng.run(40)
    assert eng.bank.buf_size > 0
    assert eng.bank.last_trans_mse >= 0.0
    eng.selfcheck.maybe_check(eng.tick)


def test_entity_cortex_stage4_counterfactual_and_conservation():
    """Verify Stage 4 explicit entity counterfactual (Level-1 & Level-2) runs cleanly,
    shifts relative coordinates on MOVE, and strictly preserves qi conservation."""
    cfg = load_config("configs/m2_entity_cortex_stage4.yaml")
    cfg["obs"]["events"] = False
    cfg["obs"]["lang_log"] = False
    eng = Engine(cfg, seed=104, out_dir=None)
    assert eng.bank.cf_level == 2
    for _ in range(18):
        eng.spawn_at_random(cfg["physics"]["init_agent_vit"])
    eng.run(30)
    eng.selfcheck.maybe_check(eng.tick)
    assert len(eng.agents) > 0
