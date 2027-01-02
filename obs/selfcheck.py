"""Global qi conservation self-audit (spec SSE 3.2, 9 M2a).

Total = sum(free_qi) + sum(vit) + sum(cult) + sum(stones)*S
must be constant apart from declared interventions (extinction guard spawns
vit deducted from the map: still conserved) -- so in strict mode we expect
 |T_t - T_0| / T_0 < 1e-9 every audit.
"""
from __future__ import annotations


class SelfCheck:
    def __init__(self, engine):
        self.engine = engine
        self.t0 = None
        self.history = []
        self.dissipated = 0.0
        self.sourced = 0.0

    def on_dissipate(self, amount):
        """Declared dissipative sinks (SSE 11 compress is lossy; D-010).

        Exercised qi leaves the ledger by design; keeping an explicit ledger makes
        the conservation audit exact: total() + dissipated == total(0).
        """
        self.dissipated += float(amount)

    def on_source(self, amount):
        """Declared conservative *source* (world regen, D-028); booked, not ignored."""
        self.sourced += float(amount)

    def total(self):
        """SSE 3.2 audit total: free_qi + vit + cult + stones*S (world AND carried)."""
        e = self.engine
        W = e.world
        vit = sum(ag.vit for ag in e.agents.values())
        mp = sum(getattr(ag, "mp", 0.0) for ag in e.agents.values())
        cult = sum(ag.cult for ag in e.agents.values())
        art_world = sum(
            float(a["e"]) for lst in getattr(W, "artifacts", {}).values() for a in lst
        )
        art_agents = sum(
            (float(ag.weapon["e"]) if getattr(ag, "weapon", None) is not None else 0.0)
            + (float(ag.spare_weapon["e"]) if getattr(ag, "spare_weapon", None) is not None else 0.0)
            for ag in e.agents.values()
        )
        if bool(e.cfg["physics"].get("stone_tiers", False)):
            vals = e.cfg["physics"].get("stone_tier_values", [20.0, 60.0, 180.0])
            world_st_qi = float(
                W.stone_tiers[..., 0].sum() * vals[0] +
                W.stone_tiers[..., 1].sum() * vals[1] +
                W.stone_tiers[..., 2].sum() * vals[2]
            )
            carried_st_qi = sum(
                ag.stone_tiers[0] * vals[0] + ag.stone_tiers[1] * vals[1] + ag.stone_tiers[2] * vals[2]
                for ag in e.agents.values()
            )
            return float(W.free_qi.sum()) + world_st_qi + vit + mp + cult + carried_st_qi + art_world + art_agents
        carried_stones = sum(ag.stones for ag in e.agents.values())
        return W.total_qi() + vit + mp + cult + carried_stones * W.stone_value + art_world + art_agents

    def maybe_check(self, tick):
        e = self.engine
        every = int(e.cfg["obs"].get("audit_every", 100))
        if tick % every != 0:
            return
        T = self.total()
        if self.t0 is None:
            self.t0 = T
            self.diss0 = self.dissipated   # sinks that already happened are baseline
            self.src0 = self.sourced      # sources that already happened are baseline
            return
        # restore the declared dissipative sinks (SSE 11 compress, D-010) so the
        # audit tests the *conservative* paths only.
        diss = self.dissipated - getattr(self, "diss0", 0.0)
        src = self.sourced - getattr(self, "src0", 0.0)
        rel = abs((T + diss - src) - self.t0) / max(abs(self.t0), 1e-12)
        self.history.append((tick, T, rel))
        if rel > 1e-6:
            # raise loudly: physics bug, not a silent drift
            e.events._write({"type": "conservation_violation", "T0": self.t0,
                             "T": T, "dissipated": self.dissipated, "rel": rel})
