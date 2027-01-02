"""Stage 4: Structured Entity-Level Counterfactual Dynamics & Perspective Flipping.

Strictly zero-cheating, zero human moral priors, zero LLM, 100% vectorized PyTorch:
  - Operates exclusively on an agent's own observable entity tensor `E` (B, 10, 16)
    and padding mask `mask` (B, 10). Never accesses any other agent's hidden MP,
    memory, or genes.
  - Provides:
      1. `apply_entity_action`: Explicit kinematic & learned-WM transition E_0 -> E_1
         for any candidate (act, dir), updating self vit/mp/cult/qi/stones, shifting
         all visible tokens on MOVE, and resolving observable combat effects on ATTACK.
      2. `flip_perspective`: Zero-cheating perspective transform from A's view E to
         neighbor slot `j`'s estimated observable view E_j, enabling true Level-1
         (victim predicts attacker) and Level-2 (attacker predicts bystander flee)
         recursive counterfactual rollouts.
"""
from __future__ import annotations

import torch

from body.entity_sense import ENTITY_DIM, MAX_ENTITIES, MAX_OTHERS

# Cardinal direction vectors (dx, dy) matching sim.engine.DIRV = [(-1,0),(0,1),(1,0),(0,-1)]
# Note: DIRV is (dy, dx): 0=N(-1,0), 1=E(0,+1), 2=S(+1,0), 3=W(0,-1)
_DIR_DX = (0.0, 1.0, 0.0, -1.0)
_DIR_DY = (-1.0, 0.0, 1.0, 0.0)


def apply_entity_action(ent, mask, act_idx, dir_idx, dy_pred, inv_vis=0.25):
    """Apply candidate (act_idx, dir_idx) + learned WM self delta `dy_pred` to explicit
    entity tensor `(ent, mask)` of shape `(B, MAX_ENTITIES, ENTITY_DIM)`.

    Returns `(ent_next, mask_next, killed_any)` where `killed_any` is (B,) bool.
    """
    B = ent.shape[0]
    dev = ent.device
    e_n = ent.clone()
    m_n = mask.clone()

    # 1. Self physical state update from learned causal WM dy_pred (B, 8)
    e_n[:, 0, 6] = torch.clamp(e_n[:, 0, 6] + dy_pred[:, 0], 0.0, 2.0)         # vit_ratio
    e_n[:, 0, 7] = torch.clamp(e_n[:, 0, 7] + dy_pred[:, 1], 0.0, 2.0)         # mp_ratio
    e_n[:, 0, 8] = torch.clamp(e_n[:, 0, 8] + dy_pred[:, 2], 0.0, 1.0)         # cult_prog
    e_n[:, 0, 13] = torch.clamp(e_n[:, 0, 13] + dy_pred[:, 3] * 2.5, 0.0, 2.0) # local_qi
    e_n[:, 0, 9] = torch.clamp(e_n[:, 0, 9] + dy_pred[:, 4], 0.0, 2.0)         # stones
    e_n[:, 0, 12] = (dy_pred[:, 5] < -0.3).float()                             # hurt flag

    # 2. Exact spatial kinematics on MOVE (act == 0): shift all visible tokens by (-dx, -dy)
    is_move = (act_idx == 0)
    if is_move.any():
        dx_lut = torch.tensor(_DIR_DX, device=dev, dtype=ent.dtype)
        dy_lut = torch.tensor(_DIR_DY, device=dev, dtype=ent.dtype)
        sdx = (dx_lut[dir_idx] * inv_vis).view(B, 1)  # (B, 1)
        sdy = (dy_lut[dir_idx] * inv_vis).view(B, 1)
        mv_f = is_move.float().view(B, 1)
        # Shift tokens 1..MAX_ENTITIES-1
        e_n[:, 1:, 3] = e_n[:, 1:, 3] - mv_f * sdx
        e_n[:, 1:, 4] = e_n[:, 1:, 4] - mv_f * sdy
        # Tokens pushed outside this agent's effective vision box become padded
        eff_lim = torch.where(e_n[:, 0, 16] > 1e-4, e_n[:, 0, 16], torch.ones(B, device=dev, dtype=ent.dtype)).view(B, 1)
        oob = (e_n[:, 1:, 3].abs() > eff_lim + 1e-3) | (e_n[:, 1:, 4].abs() > eff_lim + 1e-3)
        oob_active = oob & (~m_n[:, 1:]) & is_move.view(B, 1)
        if oob_active.any():
            m_n[:, 1:] = m_n[:, 1:] | oob_active
            e_n[:, 1:][oob_active] = 0.0

    # 3. Explicit observable combat kinematics on ATTACK (MELEE=7, EX2=3, EX3=4)
    is_melee = (act_idx == 7)
    is_mifa = (act_idx == 3) | (act_idx == 4)
    is_atk = is_melee | is_mifa
    killed_any = torch.zeros(B, dtype=torch.bool, device=dev)
    if is_atk.any():
        dx_lut = torch.tensor(_DIR_DX, device=dev, dtype=ent.dtype)
        dy_lut = torch.tensor(_DIR_DY, device=dev, dtype=ent.dtype)
        adx = dx_lut[dir_idx].view(B, 1)
        ady = dy_lut[dir_idx].view(B, 1)

        # Neighbor tokens are slots 1..MAX_OTHERS
        nbr_valid = ~m_n[:, 1:1 + MAX_OTHERS]  # (B, 6)
        ndx = e_n[:, 1:1 + MAX_OTHERS, 3]
        ndy = e_n[:, 1:1 + MAX_OTHERS, 4]
        dist_l1 = (ndx.abs() + ndy.abs()) / max(inv_vis, 1e-4)  # Manhattan cells
        # Direction alignment (dot product > 0)
        aligned = (ndx * adx + ndy * ady) > 0.0

        max_r = torch.where(is_melee, torch.full((B,), 1.05, device=dev),
                            torch.full((B,), 2.55, device=dev)).view(B, 1)
        in_strike = nbr_valid & aligned & (dist_l1 <= max_r) & is_atk.view(B, 1)

        if in_strike.any():
            # Realm diff E[:, j, 5] = (other.realm - self.realm) / 4.0
            # Stronger attacker (nbr_realm_diff < 0) or wounded target -> lethal elimination
            nbr_rdiff = e_n[:, 1:1 + MAX_OTHERS, 5]
            nbr_vit = e_n[:, 1:1 + MAX_OTHERS, 6]
            nbr_shield = e_n[:, 1:1 + MAX_OTHERS, 17]
            # Higher-realm shielded target cannot be one-shot by weaker attacker
            lethal = in_strike & ((nbr_rdiff < -0.05) | ((nbr_vit <= 0.5) & (nbr_shield < 0.5)))
            non_lethal = in_strike & (~lethal)

            if non_lethal.any():
                sub_v = e_n[:, 1:1 + MAX_OTHERS, 6]
                e_n[:, 1:1 + MAX_OTHERS, 6] = torch.where(
                    non_lethal, torch.clamp(sub_v - 0.5, 0.0, 1.0), sub_v
                )
                sub_h = e_n[:, 1:1 + MAX_OTHERS, 12]
                e_n[:, 1:1 + MAX_OTHERS, 12] = torch.where(non_lethal, torch.ones_like(sub_h), sub_h)

            if lethal.any():
                m_n[:, 1:1 + MAX_OTHERS] = m_n[:, 1:1 + MAX_OTHERS] | lethal
                e_n[:, 1:1 + MAX_OTHERS][lethal] = 0.0
                killed_any = lethal.any(dim=-1)
                # Attacker's observable kill-aura rises on kill!
                e_n[:, 0, 11] = torch.where(
                    killed_any,
                    torch.clamp(e_n[:, 0, 11] + 0.10, 0.0, 1.0),
                    e_n[:, 0, 11],
                )

    return e_n, m_n, killed_any


def flip_perspective(ent, mask, nbr_slot=1):
    """Zero-cheating perspective transform from agent A's entity tensor `(ent, mask)`
    to neighbor `nbr_slot` (1..MAX_OTHERS)'s estimated observable view.

    Returns `(est_ent, est_mask, valid)` where `valid` is `(B,)` bool indicating
    whether `nbr_slot` is present in `ent`.
    """
    B = ent.shape[0]
    dev = ent.device
    valid = ~mask[:, nbr_slot]
    est_ent = torch.zeros((B, MAX_ENTITIES, ENTITY_DIM), device=dev, dtype=ent.dtype)
    est_mask = torch.ones((B, MAX_ENTITIES), dtype=torch.bool, device=dev)

    if not valid.any():
        return est_ent, est_mask, valid

    self_tok = ent[:, 0, :]
    nbr_tok = ent[:, nbr_slot, :]

    # Token 0: Neighbor B's self token (strictly observable cues)
    est_ent[:, 0, 0] = 1.0
    est_ent[:, 0, 5] = torch.clamp(self_tok[:, 5] + nbr_tok[:, 5], 0.0, 1.0)
    est_ent[:, 0, 6] = nbr_tok[:, 6]      # coarse observable vit
    est_ent[:, 0, 7] = 0.5                # neutral assumed MP (hidden)
    est_ent[:, 0, 9] = nbr_tok[:, 9]      # carrying stones
    est_ent[:, 0, 10] = nbr_tok[:, 10]    # channeling flag
    est_ent[:, 0, 11] = nbr_tok[:, 11]    # kill aura
    est_ent[:, 0, 12] = nbr_tok[:, 12]    # hurt flag
    est_ent[:, 0, 13] = self_tok[:, 13]   # approx local qi
    est_ent[:, 0, 15] = 1.0
    est_ent[:, 0, 16] = self_tok[:, 16]
    est_ent[:, 0, 17] = nbr_tok[:, 17]
    est_mask[:, 0] = ~valid

    # Token 1: Agent A as seen from Neighbor B's perspective
    est_ent[:, 1, 1] = 1.0
    est_ent[:, 1, 3] = -nbr_tok[:, 3]
    est_ent[:, 1, 4] = -nbr_tok[:, 4]
    est_ent[:, 1, 5] = -nbr_tok[:, 5]
    est_ent[:, 1, 6] = torch.clamp(torch.floor(torch.clamp(self_tok[:, 6], 0.0, 1.0) * 4.0) / 4.0, 0.0, 1.0)
    est_ent[:, 1, 9] = (self_tok[:, 9] > 0.0).float()
    est_ent[:, 1, 10] = self_tok[:, 10]
    est_ent[:, 1, 11] = self_tok[:, 11]
    est_ent[:, 1, 12] = self_tok[:, 12]
    est_ent[:, 1, 15] = -nbr_tok[:, 15]
    est_ent[:, 1, 17] = self_tok[:, 17]
    est_mask[:, 1] = ~valid

    return est_ent, est_mask, valid
