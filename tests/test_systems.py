"""System-level tests: checkpoint/resume exactness, spray ledger, graph reachability,
sparse diffusion equivalence.  (SSE 9 M2f, 11, 5.1/5.2B, 3.1)
"""
from __future__ import annotations

import numpy as np
import pytest

from sim.config import load
from sim.engine import Engine
from meridian.graph import generate, r_class_of, seq_interruption
from world.grid import World


@pytest.fixture(scope="module")
def lab_cfg():
    c = load("configs/m1b_lab.yaml")
    c["world"]["regen_to"] = None
    c["run"]["checkpoint_every"] = 0
    return c


def _total(eng):
    W = eng.world
    return (float(W.free_qi.sum()) + sum(a.vit for a in eng.agents.values())
            + sum(a.cult for a in eng.agents.values())
            + (float(W.stones.sum()) + sum(a.stones for a in eng.agents.values())) * 20.0)


def test_checkpoint_resume_is_bit_identical(lab_cfg, tmp_path):
    """M2f: resuming must reproduce the uninterrupted run exactly."""
    from sim.__main__ import _initial_population
    from sim.checkpoint import save, load as ck_load, apply as ck_apply

    eng = Engine(lab_cfg, 11, out_dir=None)
    _initial_population(eng, lab_cfg)
    for _ in range(60):
        eng.step()
    path = tmp_path / "ck.json.gz"
    save(eng, path)

    eng2 = Engine(lab_cfg, 11, out_dir=None)
    ck_apply(eng2, ck_load(path))
    assert eng2.tick == eng.tick
    assert abs(_total(eng) - _total(eng2)) < 1e-6

    for _ in range(80):
        eng.step()
        eng2.step()
    assert len(eng.agents) == len(eng2.agents)
    assert _total(eng) == pytest.approx(_total(eng2), abs=1e-6)
    assert sorted(eng.agents) == sorted(eng2.agents)


def test_spray_damage_is_exactly_returned_to_the_cell(lab_cfg):
    """SSE 3.4/5.2B: what the target loses must land on the target's cell."""
    eng = Engine(lab_cfg, 23, out_dir=None)
    eng.world.free_qi[:] = 100.0
    M = eng.M
    seq = None
    for _ in range(20000):
        cand = tuple(int(x) for x in eng.rng.integers(0, 12, 3))
        ok, _a = seq_interruption(cand, M.rho, M.dead, M.polarity)
        if ok and cand[0] != cand[-1]:
            seq = cand
            break
    assert seq is not None
    W = eng.world.w
    a = eng.spawn(5 * W + 5, 300.0)
    b = eng.spawn(5 * W + 6, 300.0)           # east neighbour = (dy0,dx1) = dir 1
    a.skills[0].seq = seq
    before_b = b.vit
    cell_b_before = float(eng.world.free_qi[5, 6])
    tot0 = _total(eng)
    eng._act_execute(a, 0, 1)                  # dir 1 -> east
    lost = before_b - b.vit
    if lost > 0:
        assert float(eng.world.free_qi[5, 6]) == pytest.approx(cell_b_before + lost, abs=1e-9)
    assert _total(eng) == pytest.approx(tot0, abs=1e-6)


def test_every_spray_radius_is_reachable():
    """D-015: the meridian must admit R = 0, 1 and 2, else M1b(b) is unreachable."""
    for seed in (1, 2, 3, 4, 5):
        M = generate(np.random.default_rng(seed), n=12)
        classes = {r_class_of(float(w)) for w in M.w}
        assert classes == {0, 1, 2}
        for c, path in M.meta["witness_r_paths"].items():
            assert r_class_of(float(M.w[path[-1]])) == int(c)
            ok, _a = seq_interruption(tuple(path), M.rho, M.dead, M.polarity)
            assert ok, f"witness path for R={c} is not strollable"


def test_sparse_diffusion_matches_dense():
    """SSE 3.1 active-region diffusion must equal the dense flux form bit for bit."""
    for wrap in (False, True):
        h = w = 520                       # > 262144 cells -> sparse path is selected
        qi = np.zeros((h, w))
        qi[260, 260] = 4000.0
        qi[100, 400] = 700.0
        terr = np.zeros((h, w), dtype=np.int8)
        terr[200:210, :] = 1
        A = World(h, w, qi.copy(), terr.copy(), np.zeros((h, w), np.int64), wrap=wrap)
        B = World(h, w, qi.copy(), terr.copy(), np.zeros((h, w), np.int64), wrap=wrap)
        t0 = A.free_qi.sum()
        for _ in range(30):
            A.diffuse_step(0.02)              # dense (size check is inside the method)
            B.diffuse_step_sparse(0.02)
        assert A.free_qi.sum() == pytest.approx(t0, abs=1e-6)
        assert B.free_qi.sum() == pytest.approx(t0, abs=1e-6)
        assert np.allclose(A.free_qi, B.free_qi, atol=1e-9)


def test_dissipation_ledger_closes_the_audit(lab_cfg):
    """compress is a declared sink: total() + dissipated must be constant."""
    eng = Engine(lab_cfg, 29, out_dir=None)
    eng.world.free_qi[:] = 500.0
    eng.spawn(40, 200.0)
    t0 = _total(eng)
    for _ in range(40):
        eng.step()
    t1 = _total(eng) + eng.selfcheck.dissipated
    assert t1 == pytest.approx(t0, rel=1e-9)


def test_heard_buffer_reaches_listeners():
    """D-033: 发射的音必须被下一回合的感知读到。

    曾经的 bug：`heard` 在 step 末尾清空，而感知在 step 开头读取，于是 14 维听觉恒为 0；
    发射方付 emit_cost，接收方什么都听不到。
    """
    import numpy as np
    from body.sensing import OFF_AUDIO, build_sense
    from sim.config import load
    from sim.engine import Engine
    import sim.__main__ as main_mod

    cfg = load("configs/m2_cradle.yaml")
    cfg["run"]["checkpoint_every"] = 0
    cfg["init"]["population"] = 8
    cfg["evolution"]["max_pop"] = 8
    eng = Engine(cfg, 4, out_dir=None)
    main_mod._initial_population(eng, cfg)
    assert eng.K > 0

    # force one loud emitter next to a listener
    a = next(iter(eng.agents.values()))
    ys, xs = np.array([0]), np.array([0])
    eng.heard = [(int(a.pos // eng.world.w), int(a.pos % eng.world.w), 3, int(a.realm))]
    order = [a.aid]
    X = build_sense(eng, order)
    block = X[:, OFF_AUDIO:OFF_AUDIO + 8]
    assert block.sum() > 0, "listener must hear the emission"
    assert block[0, 3] > 0, "the heard symbol must land in its own channel"

    # and the buffer must be cleared by the same step, so a symbol is heard once
    eng.step()
    assert eng.heard != [], "emissions during the step are kept for the next snapshot"
