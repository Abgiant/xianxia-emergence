"""Realm table wrapper around YAML values (spec SSE 4.2)."""
from __future__ import annotations

import numpy as np


class RealmTable:
    def __init__(self, cfg):
        r = cfg["realms"]
        self.cult_threshold = np.array([row["cult_threshold"] for row in r], dtype=np.float64)
        self.vit_cap = np.array([row["vit_cap"] for row in r], dtype=np.float64)
        self.mp_cap = np.array([row.get("mp_cap", row["vit_cap"]) for row in r], dtype=np.float64)
        self.rest_vit_gain = np.array(
            [row.get("rest_vit_gain", cfg["physics"]["rest_gain"]) for row in r],
            dtype=np.float64)
        self.upkeep = np.array([row["upkeep"] for row in r], dtype=np.float64)
        self.lifespan = np.array([row["lifespan"] for row in r], dtype=np.float64)
        self.carry_cap = np.array([row["carry_cap"] for row in r], dtype=np.int64)
        self.intake_cap = np.array([row["intake_cap"] for row in r], dtype=np.float64)
        bl = [row["breakthrough_len"] for row in r]
        self.breakthrough_len = np.array([(-1 if v is None else int(v)) for v in bl],
                                         dtype=np.int64)
        self.hear_radius = np.array([row["hear_radius"] for row in r], dtype=np.float64)
        default_vis = int(cfg.get("world", {}).get("entity_vision",
                          cfg.get("world", {}).get("vision", 4)))
        self.sense_radius = np.array([int(row.get("sense_radius", default_vis)) for row in r],
                                     dtype=np.int64)
        self.melee_dmg = np.array([row["melee_dmg"] for row in r], dtype=np.float64)
        self.skill_base = np.array([row["skill_base"] for row in r], dtype=np.float64)
        self.spray_cost_coeff = np.array([row["spray_cost_coeff"] for row in r],
                                         dtype=np.float64)
        self.beta = float(cfg.get("physics", {}).get("power_beta", 2.5))

    def power(self, realm):
        return self.beta ** realm
