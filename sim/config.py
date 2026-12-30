"""Configuration loader: deep-merge YAML files, validate, expose dict-like access.

All numeric parameters live in configs/*.yaml (spec SSE 12). No physics constants
are hardcoded in engine code.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import yaml

REQUIRED_REALM_COLS = [
    "cult_threshold", "vit_cap", "upkeep", "lifespan", "carry_cap",
    "intake_cap", "breakthrough_len", "hear_radius", "melee_dmg",
    "skill_base", "spray_cost_coeff",
]


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load(path, overrides=None) -> dict:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base_path = cfg.pop("_base", None)
    if base_path:
        bp = Path(base_path)
        if not bp.is_absolute():
            bp = path.parent / bp
        base = load(bp)
        cfg = deep_merge(base, cfg)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    validate(cfg)
    return cfg


def validate(cfg):
    r = cfg["realms"]
    assert len(r) == 5, "realms table must have 5 rows (realm 0..4)"
    for row in r:
        for col in REQUIRED_REALM_COLS:
            assert col in row, f"realm table missing column {col}"
    assert cfg["world"]["h"] > 2 and cfg["world"]["w"] > 2
    assert cfg["brain"]["hidden1"] > 0 and cfg["brain"]["hidden2"] > 0
    assert cfg["comm"]["K"] >= 0


def realm_arrays(cfg):
    import numpy as np
    r = cfg["realms"]
    out = {}
    for col in REQUIRED_REALM_COLS:
        vals = [row[col] for row in r]
        if col == "breakthrough_len":
            out[col] = np.array([(-1 if v is None else int(v)) for v in vals], dtype=np.int64)
        else:
            out[col] = np.array(vals, dtype=np.float64)
    return out


def dump(cfg, path):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def to_jsonable(cfg):
    return json.loads(json.dumps(cfg))
