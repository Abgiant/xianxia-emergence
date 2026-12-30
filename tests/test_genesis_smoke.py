import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from sim.config import load
from sim.engine import Engine

def test_meridian_generates():
    from meridian.graph import generate
    import numpy as np
    rng = np.random.default_rng(0)
    m = generate(rng, n=12)
    assert m.rho.shape == (12, 12)
    assert int(m.dead.sum()) == 1

def test_engine_smoke():
    cfg = load("configs/m1a_lab.yaml")
    eng = Engine(cfg, 1, out_dir=None)
    for _ in range(3):
        eng.step()
    assert eng.tick == 3
