"""Individual body state (spec SSE 4)."""
from __future__ import annotations

import numpy as np


class SkillSlot:
    """One skill slot. NOTE: no 功/秘 label is stored ($13 v0.2 forbids it).
    Only sequence + measured performance + (buffer) source tag vector."""

    __slots__ = ("seq", "mean_yield", "uses", "source_tag", "proficiency")

    def __init__(self, seq=None, mean_yield=0.0, uses=0, source_tag=None, proficiency=0.0):
        self.seq = seq                  # tuple[int] or None
        self.mean_yield = float(mean_yield)
        self.uses = int(uses)
        self.source_tag = None if source_tag is None else np.asarray(source_tag, dtype=np.float64)
        self.proficiency = float(proficiency)

    def copy(self):
        st = None if self.source_tag is None else self.source_tag.copy()
        return SkillSlot(self.seq, self.mean_yield, self.uses, st, self.proficiency)

    def reset(self):
        self.mean_yield = 0.0
        self.uses = 0
        self.proficiency = 0.0

    def to_dict(self):
        return {"seq": None if self.seq is None else list(self.seq),
                "mean_yield": self.mean_yield, "uses": self.uses,
                "proficiency": self.proficiency,
                "source_tag": None if self.source_tag is None else self.source_tag.tolist()}

    @staticmethod
    def from_dict(d):
        st = d.get("source_tag")
        return SkillSlot(None if d["seq"] is None else tuple(int(x) for x in d["seq"]),
                         d.get("mean_yield", 0.0), d.get("uses", 0),
                         None if st is None else np.asarray(st, dtype=np.float64),
                         d.get("proficiency", 0.0))


class Agent:
    __slots__ = (
        "aid", "pos", "vit", "mp", "cult", "realm", "age", "stones",
        "w_in1", "b1", "w_in2", "b2", "w_cat", "b_cat",
        "h", "skills", "cycle", "last_circ", "tag", "last_action_ok", "last_hurt",
        "buffer_new", "born_tick", "parent", "gen", "bonds", "is_predator", "stone_tiers", "kills",
        "shield_on", "benevolence", "weapon", "spare_weapon", "forge_prof", "compress_prof",
    )

    def __init__(self, aid, pos, vit, cult=0.0, realm=0, age=0.0, stones=0,
                 tag=None, parent=-1, gen=0, mp=0.0, is_predator=False, stone_tiers=None, kills=0,
                 shield_on=False, benevolence=0.0, weapon=None, spare_weapon=None,
                 forge_prof=0.0, compress_prof=0.0):
        self.aid = int(aid)
        self.pos = int(pos)
        self.vit = float(vit)
        self.mp = float(mp)
        self.cult = float(cult)
        self.realm = int(realm)
        self.age = float(age)
        self.stones = int(stones)
        self.h = np.zeros(8, dtype=np.float64)
        self.skills = [SkillSlot() for _ in range(5)]   # 0,1,2 main; 3 explore; 4 buffer
        self.cycle = None
        self.last_circ = None
        self.tag = np.zeros(3) if tag is None else np.asarray(tag, dtype=np.float64).copy()
        self.last_action_ok = True
        self.last_hurt = False
        self.buffer_new = False
        self.born_tick = 0
        self.parent = int(parent)
        self.gen = int(gen)
        self.bonds = {}  # aid -> float bond strength in [0, 1]
        self.is_predator = bool(is_predator)
        self.stone_tiers = [int(stones), 0, 0] if stone_tiers is None else [int(x) for x in stone_tiers]
        self.kills = int(kills)
        self.shield_on = bool(shield_on)
        self.benevolence = float(benevolence)
        # Artifact dict: {"q": quality in [0.2, 1.5], "dur": int, "e": conserved_qi} or None
        self.weapon = None if weapon is None else dict(weapon)
        self.spare_weapon = None if spare_weapon is None else dict(spare_weapon)
        # Inalienable human capital (never inherited at birth, never dropped on death)
        self.forge_prof = float(forge_prof)
        self.compress_prof = float(compress_prof)

    def net_tuple(self):
        return (self.w_in1, self.b1, self.w_in2, self.b2, self.w_cat, self.b_cat)

    # --------------------------------------------------------------- serialise
    def to_dict(self):
        return {
            "aid": self.aid, "pos": self.pos, "vit": self.vit, "mp": self.mp,
            "cult": self.cult,
            "realm": self.realm, "age": self.age, "stones": self.stones,
            "tag": self.tag.tolist(), "h": self.h.tolist(),
            "skills": [s.to_dict() for s in self.skills],
            "cycle": None if self.cycle is None else {
                "slot": self.cycle["slot"], "seq": list(self.cycle["seq"]),
                "step": self.cycle["step"], "start_tick": self.cycle["start_tick"],
                "total_ticks": int(self.cycle.get("total_ticks", 1))},
            "born_tick": self.born_tick, "parent": self.parent, "gen": self.gen,
            "is_predator": bool(self.is_predator),
            "stone_tiers": list(self.stone_tiers),
            "kills": int(self.kills),
            "shield_on": bool(self.shield_on),
            "benevolence": float(self.benevolence),
            "weapon": None if self.weapon is None else dict(self.weapon),
            "spare_weapon": None if self.spare_weapon is None else dict(self.spare_weapon),
            "forge_prof": float(self.forge_prof),
            "compress_prof": float(self.compress_prof),
            "bonds": {str(k): float(v) for k, v in self.bonds.items()},
            # these feed the 57-dim perception, so a resume must restore them too
            "last_action_ok": bool(self.last_action_ok),
            "last_hurt": bool(self.last_hurt),
            "buffer_new": bool(self.buffer_new),
            "last_circ": None if self.last_circ is None else dict(self.last_circ),
        }

    @staticmethod
    def from_dict(d):
        a = Agent(d["aid"], d["pos"], d["vit"], d["cult"], d["realm"],
                  d["age"], d["stones"], d["tag"], d["parent"], d["gen"],
                  mp=d.get("mp", 0.0), is_predator=d.get("is_predator", False),
                  stone_tiers=d.get("stone_tiers"), kills=d.get("kills", 0),
                  shield_on=d.get("shield_on", False), benevolence=d.get("benevolence", 0.0),
                  weapon=d.get("weapon"), spare_weapon=d.get("spare_weapon"),
                  forge_prof=d.get("forge_prof", 0.0), compress_prof=d.get("compress_prof", 0.0))
        a.h = np.asarray(d["h"], dtype=np.float64)
        a.skills = [SkillSlot.from_dict(x) for x in d["skills"]]
        cyc = d.get("cycle")
        a.cycle = None if cyc is None else {
            "slot": int(cyc["slot"]), "seq": tuple(int(x) for x in cyc["seq"]),
            "step": int(cyc["step"]), "start_tick": int(cyc["start_tick"]),
            "total_ticks": int(cyc.get("total_ticks", 1))}
        a.bonds = {int(k): float(v) for k, v in d.get("bonds", {}).items()}
        a.born_tick = int(d.get("born_tick", 0))
        a.last_action_ok = bool(d.get("last_action_ok", True))
        a.last_hurt = bool(d.get("last_hurt", False))
        a.buffer_new = bool(d.get("buffer_new", False))
        lc = d.get("last_circ")
        a.last_circ = None if lc is None else dict(lc)
        return a
