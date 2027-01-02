"""Shared Entity-Transformer Cortex with Causal Residual WM, ToM & Latent Rollout.

Architecture (Zero human moral priors, zero LLM, strict per-agent information isolation):
  1. Shared Physical/Relational Cortex (~0.35M params on GPU/CPU):
       - Entity-Centric Self-Attention (2 Transformer layers over local visible tokens:
         self + up to 6 visible agents + up to 3 local resource hotspots).
       - Per-agent private episodic memory GRU (64-dim) updated strictly from each
         agent's own observations.
  2. Causal Residual World Model (pure self-supervised MSE + L1 gate sparsity):
       y_hat(z_t, a) = f_env(z_t) + m(z_t, a) * f_act(z_t, a)
       - Directional head f_dir/q_dir trained strictly on direction-dependent actions.
  3. Baldwin-Effect Dual Learning (Evolvable Gene Vector g^i + Shared Cortex Gradients):
       - Includes terminal death transitions (done=1) and Polyak-averaged Target Q
         network with legal-action masking so fatal risks are genuinely learned.
  4. Unified System 2 (Level-1 ToM + Action/Direction-Conditioned Latent Rollout):
       - Zero-cheating Level-1 ToM estimates nearest neighbor B's attack probability
         p_b_atk purely from observable cues.
       - Latent transition z_{t+1} = LayerNorm(z_t + f_trans(z_t, a, d, p_b_atk))
         unifies ToM and 2-step lookahead over LEGAL Top-K actions with zero hardcoded
         behavioral biases.
"""
from __future__ import annotations

import copy
import numpy as np

from body.entity_sense import ENTITY_DIM, MAX_ENTITIES, MAX_OTHERS
from brain.counterfactual import apply_entity_action, flip_perspective
from brain.net import N_ACTIONS
from brain.world_model import N_OUTCOME, N_DRIVES

# Actions whose physical outcome depends on cardinal direction `d`:
# Split into MOVE (0) vs INTERACT (3=EX2, 4=EX3, 7=MELEE, 10=GIVE, 14=TEACH)
# 6 physical macro-intent modes for slow-timescale goal persistence (Stage 5):
# 0=RECOVER, 1=CULTIVATE, 2=SEEK_DAO, 3=FORAGE, 4=EVADE_MIGRATE, 5=CONTEST
_INTENT_ACTION_MASK = (
    (1, 11),           # 0: RECOVER (rest, consume)
    (2, 1),            # 1: CULTIVATE (execute_1, rest)
    (5, 6, 14, 0),     # 2: SEEK_DAO (explore, execute_buffer, teach, move)
    (8, 12, 0),        # 3: FORAGE (pickup, compress, move)
    (0, 9, 10),        # 4: EVADE_MIGRATE (move, drop, give)
    (7, 3, 4, 0),      # 5: CONTEST (melee, execute_2, execute_3, move)
)
N_INTENTS = len(_INTENT_ACTION_MASK)

MOVE_ACTION_ID = 0
INT_DIR_ACTION_IDS = (3, 4, 7, 10, 14)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:
    torch = None
    nn = None
    F = None


if nn is not None:
    class EntityCortexNet(nn.Module):
        def __init__(self, entity_dim=ENTITY_DIM, d_model=96, nhead=4,
                     n_layers=2, d_mem=64, k_sig=9):
            super().__init__()
            self.d_model = d_model
            self.d_mem = d_mem
            self.k_sig = k_sig

            self.entity_in = nn.Sequential(
                nn.Linear(entity_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 2,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                enc_layer, num_layers=n_layers, enable_nested_tensor=False
            )

            # Private episodic memory update
            self.gru = nn.GRUCell(d_model, d_mem)
            self.fuse = nn.Sequential(
                nn.Linear(d_model + d_mem, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )

            # Causal Residual World Model: y_hat = f_env(z) + m(z, a) * f_act(z, a)
            self.f_env = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, N_OUTCOME),
            )
            self.f_act = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, N_ACTIONS * N_OUTCOME),
            )
            self.m_gate = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, N_ACTIONS * N_OUTCOME),
            )
            # Split directional world models: MOVE (evade/navigate) vs INTERACT (attack/teach/give)
            self.f_dir_move = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 4 * N_OUTCOME),
            )
            self.f_dir_int = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 4 * N_OUTCOME),
            )

            # Gene-conditioned FiLM -> long-term Q_act, Q_dir_move, Q_dir_int, and signal heads
            self.gene_film = nn.Sequential(
                nn.Linear(N_DRIVES, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model * 2),
            )
            self.q_act = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, N_ACTIONS),
            )
            self.q_dir_move = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 4),
            )
            self.q_dir_int = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 4),
            )
            # Parallel 2-way active shield stance head (0=OFF/attack, 1=ON/defend)
            self.q_stance = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 2),
            )
            self.sig_head = nn.Linear(d_model, k_sig)

            # Action + Direction + Opponent-ToM conditioned latent transition:
            # z_{t+1} = LayerNorm(z_t + f_trans(z_t, a_oh, d_oh, p_b_atk))
            self.f_trans = nn.Sequential(
                nn.Linear(d_model + N_ACTIONS + 4 + 1, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            self.trans_norm = nn.LayerNorm(d_model)

        def encode(self, ent, mask, h_prev):
            x = self.entity_in(ent)
            x = self.transformer(x, src_key_padding_mask=mask)
            z_self = x[:, 0, :]
            h_new = self.gru(z_self, h_prev)
            z = self.fuse(torch.cat([z_self, h_new], dim=-1))
            return z, h_new

        def predict_wm(self, z):
            n = z.shape[0]
            env_dy = self.f_env(z)
            act_dy = self.f_act(z).view(n, N_ACTIONS, N_OUTCOME)
            gate = torch.sigmoid(self.m_gate(z).view(n, N_ACTIONS, N_OUTCOME))
            pred_act = env_dy.unsqueeze(1) + gate * act_dy
            pred_dir_move = self.f_dir_move(z).view(n, 4, N_OUTCOME)
            pred_dir_int = self.f_dir_int(z).view(n, 4, N_OUTCOME)
            return pred_act, pred_dir_move, pred_dir_int, gate, env_dy

        def predict_q(self, z, genes):
            film = self.gene_film(genes)
            scale, shift = film.chunk(2, dim=-1)
            z_cond = z * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * shift
            return self.q_act(z_cond), self.q_dir_move(z_cond), self.q_dir_int(z_cond), self.sig_head(z_cond)

        def predict_stance(self, z, genes):
            film = self.gene_film(genes)
            scale, shift = film.chunk(2, dim=-1)
            z_cond = z * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * shift
            return self.q_stance(z_cond)

        def step_latent(self, z, act_idx, dir_idx, p_b_atk=None):
            a_oh = F.one_hot(act_idx, num_classes=N_ACTIONS).float()
            d_oh = F.one_hot(dir_idx, num_classes=4).float()
            if p_b_atk is None:
                p_b = torch.zeros((z.shape[0], 1), device=z.device, dtype=z.dtype)
            else:
                p_b = p_b_atk.view(-1, 1).to(dtype=z.dtype)
            dz = self.f_trans(torch.cat([z, a_oh, d_oh, p_b], dim=-1))
            return self.trans_norm(z + dz)


class EntityCortexBank:
    """Manages per-agent private memory & evolvable genes + shared GPU EntityCortexNet."""

    def __init__(self, k_sig, d_model=96, nhead=4, n_layers=2, d_mem=64,
                 cap=64, device="auto", lr=3e-4, td_gamma=0.92,
                 causal_l1=0.01, buffer_size=16384, batch_size=256, train_every=4,
                 tom_enabled=False, tom_weight=0.35, ucb_c=0.6,
                 rollout_k=0, rollout_w=0.5, target_ema=0.02,
                 cf_level=0, inv_vis=0.25,
                 intent_period=0, intent_strength=0.18):
        if torch is None:
            raise RuntimeError("EntityCortexBank requires PyTorch")
        self.k_sig = int(k_sig)
        self.d_model = int(d_model)
        self.d_mem = int(d_mem)
        self.cap = max(int(cap), 16)
        self.td_gamma = float(td_gamma)
        self.causal_l1 = float(causal_l1)
        self.batch_size = int(batch_size)
        self.train_every = max(1, int(train_every))
        self.tom_enabled = bool(tom_enabled)
        self.tom_weight = float(tom_weight)
        self.ucb_c = float(ucb_c)
        self.rollout_k = int(rollout_k)
        self.rollout_w = float(rollout_w)
        self.target_ema = float(target_ema)
        self.cf_level = int(cf_level)
        self.inv_vis = float(inv_vis)
        self.intent_period = int(intent_period)
        self.intent_strength = float(intent_strength)
        self.last_trans_mse = 0.0
        self.n = 0
        self.free = []
        self.last_mse = 0.0
        self.last_gate_mean = 0.5
        self._step_counter = 0

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(str(device))

        self.net = EntityCortexNet(
            entity_dim=ENTITY_DIM, d_model=self.d_model, nhead=int(nhead),
            n_layers=int(n_layers), d_mem=self.d_mem, k_sig=self.k_sig,
        ).to(self.device)
        self.target_net = copy.deepcopy(self.net).to(self.device)
        self.target_net.eval()
        for p in self.target_net.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=float(lr), weight_decay=1e-4)

        self._int_dir_mask = torch.zeros(N_ACTIONS, dtype=torch.bool, device=self.device)
        for aid_d in INT_DIR_ACTION_IDS:
            self._int_dir_mask[aid_d] = True
        self.last_d_log_int = np.zeros((0, 4), dtype=np.float32)
        self.last_stance_log = np.zeros((0, 2), dtype=np.float32)

        # Per-agent private state (strictly isolated)
        self.drives = np.zeros((self.cap, N_DRIVES), dtype=np.float32)
        self.h_priv = np.zeros((self.cap, self.d_mem), dtype=np.float32)
        self.act_err_ema = np.full((self.cap, N_ACTIONS), 0.25, dtype=np.float32)
        self.act_counts = np.zeros((self.cap, N_ACTIONS), dtype=np.float32)
        self.last_p_b_atk = np.zeros(self.cap, dtype=np.float32)
        self.intent_id = np.zeros(self.cap, dtype=np.int64)
        self.intent_timer = np.zeros(self.cap, dtype=np.int64)
        self._intent_mat = torch.zeros((N_INTENTS, N_ACTIONS), dtype=torch.float32, device=self.device)
        for iid, aids in enumerate(_INTENT_ACTION_MASK):
            for aid_i in aids:
                self._intent_mat[iid, aid_i] = 1.0

        # Ring replay buffer (now includes done flag, next_legal mask, and opponent ToM prob)
        self.buf_cap = int(buffer_size)
        self.buf_size = 0
        self.buf_ptr = 0
        self.buf_ent = np.zeros((self.buf_cap, MAX_ENTITIES, ENTITY_DIM), dtype=np.float32)
        self.buf_mask = np.ones((self.buf_cap, MAX_ENTITIES), dtype=np.bool_)
        self.buf_h = np.zeros((self.buf_cap, self.d_mem), dtype=np.float32)
        self.buf_g = np.zeros((self.buf_cap, N_DRIVES), dtype=np.float32)
        self.buf_act = np.zeros(self.buf_cap, dtype=np.int64)
        self.buf_dir = np.zeros(self.buf_cap, dtype=np.int64)
        self.buf_dy = np.zeros((self.buf_cap, N_OUTCOME), dtype=np.float32)
        self.buf_ent_n = np.zeros((self.buf_cap, MAX_ENTITIES, ENTITY_DIM), dtype=np.float32)
        self.buf_mask_n = np.ones((self.buf_cap, MAX_ENTITIES), dtype=np.bool_)
        self.buf_h_n = np.zeros((self.buf_cap, self.d_mem), dtype=np.float32)
        self.buf_done = np.zeros(self.buf_cap, dtype=np.float32)
        self.buf_legal_n = np.ones((self.buf_cap, N_ACTIONS), dtype=np.bool_)
        self.buf_pb = np.zeros(self.buf_cap, dtype=np.float32)
        self.buf_stance = np.zeros(self.buf_cap, dtype=np.int64)

    def _grow(self, need):
        if need <= self.cap:
            return
        new_cap = max(need, int(self.cap * 1.5) + 16)
        old = self.cap
        self.cap = new_cap
        for name, fill in (("drives", 0.0), ("h_priv", 0.0), ("act_err_ema", 0.25),
                           ("act_counts", 0.0), ("last_p_b_atk", 0.0)):
            arr = getattr(self, name)
            new = np.full((new_cap,) + arr.shape[1:], fill, dtype=np.float32)
            new[:old] = arr
            setattr(self, name, new)
        for name in ("intent_id", "intent_timer"):
            arr = getattr(self, name)
            new = np.zeros(new_cap, dtype=np.int64)
            new[:old] = arr
            setattr(self, name, new)

    def _take(self):
        if self.free:
            return self.free.pop()
        if self.n >= self.cap:
            self._grow(self.n + 1)
        s = self.n
        self.n += 1
        return s

    def release(self, slot):
        if slot is None:
            return
        self.free.append(int(slot))

    def new_random(self, rng):
        s = self._take()
        dr = rng.normal(0.0, 0.5, size=N_DRIVES).astype(np.float32)
        dr[0] = max(0.05, abs(dr[0]))          # cellular HP homeostasis
        dr[8] = abs(dr[8]) * 0.5               # non-negative curiosity
        self.drives[s] = dr
        self.h_priv[s] = 0.0
        self.act_err_ema[s] = 0.25
        self.act_counts[s] = 0.0
        self.last_p_b_atk[s] = 0.0
        return s

    def clone_mutated(self, src, rng, mutate_p, mutate_sigma):
        s = self._take()
        dr = self.drives[src].copy()
        m = rng.random(N_DRIVES) < mutate_p
        dr[m] += rng.normal(0.0, mutate_sigma, size=int(m.sum())).astype(np.float32)
        dr[0] = max(0.05, dr[0])
        dr[8] = max(0.0, dr[8])
        self.drives[s] = dr
        self.h_priv[s] = 0.0
        self.act_err_ema[s] = 0.25
        self.act_counts[s] = 0.0
        self.last_p_b_atk[s] = 0.0
        return s

    def count_params(self):
        return sum(p.numel() for p in self.net.parameters())

    def export(self, slot):
        return {"drives": self.drives[int(slot)].copy()}

    def import_(self, slot, blob):
        s = int(slot)
        if isinstance(blob, dict) and "drives" in blob:
            self.drives[s] = np.asarray(blob["drives"], dtype=np.float32).copy()
        self.h_priv[s] = 0.0
        self.act_err_ema[s] = 0.25
        self.act_counts[s] = 0.0
        self.last_p_b_atk[s] = 0.0

    def mutate_inplace(self, slot, rng, mutate_p, mutate_sigma):
        s = int(slot)
        dr = self.drives[s]
        m = rng.random(N_DRIVES) < mutate_p
        if m.any():
            dr[m] += rng.normal(0.0, mutate_sigma, size=int(m.sum())).astype(np.float32)
            dr[0] = max(0.05, dr[0])
            dr[8] = max(0.0, dr[8])

    @torch.no_grad()
    def _estimate_opponent_attack_prob(self, ent_t, mask_t):
        """Zero-cheating Level-1 ToM: estimate nearest visible neighbor B's attack prob
        purely from A's observable entity token E[:, 1, :] (never leaks B's private state).
        Returns p_b_atk tensor of shape (n,).
        """
        n = ent_t.shape[0]
        p_b_atk = torch.zeros(n, device=self.device, dtype=torch.float32)
        if not self.tom_enabled or n == 0:
            return p_b_atk

        has_nbr = ~mask_t[:, 1]
        if not has_nbr.any():
            return p_b_atk

        idx_n = torch.nonzero(has_nbr, as_tuple=False).squeeze(-1)
        m_cnt = idx_n.shape[0]
        self_tok = ent_t[idx_n, 0, :]
        nbr_tok = ent_t[idx_n, 1, :]

        # Build B's estimated local entity view (strictly observable cues)
        est_ent = torch.zeros((m_cnt, MAX_ENTITIES, ENTITY_DIM), device=self.device)
        est_mask = torch.ones((m_cnt, MAX_ENTITIES), dtype=torch.bool, device=self.device)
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
        est_mask[:, 0] = False

        est_ent[:, 1, 1] = 1.0
        est_ent[:, 1, 3] = -nbr_tok[:, 3]
        est_ent[:, 1, 4] = -nbr_tok[:, 4]
        est_ent[:, 1, 5] = -nbr_tok[:, 5]
        est_ent[:, 1, 6] = self_tok[:, 6]
        est_ent[:, 1, 9] = (self_tok[:, 9] > 0).float()
        est_ent[:, 1, 10] = self_tok[:, 10]
        est_ent[:, 1, 11] = self_tok[:, 11]
        est_ent[:, 1, 15] = -nbr_tok[:, 15]
        est_mask[:, 1] = False

        g_est = torch.zeros((m_cnt, N_DRIVES), device=self.device)
        g_est[:, 0] = 0.5
        g_est[:, 6] = nbr_tok[:, 11]  # kill-aura -> inferred aggression
        h_zero = torch.zeros((m_cnt, self.d_mem), device=self.device)

        z_b, _ = self.net.encode(est_ent, est_mask, h_zero)
        pb_act, _, _, _, _ = self.net.predict_wm(z_b)
        qb_act, _, _, _ = self.net.predict_q(z_b, g_est)
        b_log = 0.5 * torch.einsum("nak,nk->na", pb_act, g_est[:, :N_OUTCOME]) + 0.5 * qb_act

        # Observable physical legality for B using unified inv_vis scale
        dist_l1_b = (nbr_tok[:, 3].abs() + nbr_tok[:, 4].abs()) / max(self.inv_vis, 1e-4)
        not_adj = dist_l1_b > 1.05
        b_log[not_adj, 7] = -1e9  # melee impossible if not adjacent
        b_log[not_adj, 10] = -1e9 # give impossible if not adjacent
        b_log[not_adj, 14] = -1e9 # teach impossible if not adjacent
        no_stones = nbr_tok[:, 9] <= 0.0
        b_log[no_stones, 9] = -1e9
        b_log[no_stones, 10] = -1e9
        b_log[no_stones, 11] = -1e9

        p_b = F.softmax(b_log / 0.30, dim=-1)
        atk_prob = (p_b[:, 3] + p_b[:, 4] + p_b[:, 7]) * (1.0 - nbr_tok[:, 10])
        p_b_atk[idx_n] = atk_prob
        return p_b_atk

    @torch.no_grad()
    def _cf_level1_opponent_risk(self, e_1, m_1, g_rep):
        """Given explicit post-action entity state `(e_1, m_1)` of shape (B, 10, 16),
        run zero-cheating Level-1 opponent best-response on the nearest visible neighbor
        in `e_1` to compute `(p_die_1, r_retal)` purely from A's own evolvable genes `g_rep`.
        """
        B = e_1.shape[0]
        dev = e_1.device
        p_die = torch.zeros(B, device=dev, dtype=torch.float32)
        r_retal = torch.zeros(B, device=dev, dtype=torch.float32)

        # Find nearest surviving neighbor among slots 1..MAX_OTHERS in e_1
        nbr_valid = ~m_1[:, 1:1 + MAX_OTHERS]  # (B, 6)
        has_any = nbr_valid.any(dim=-1)
        if not has_any.any():
            return p_die, r_retal

        ndx = e_1[:, 1:1 + MAX_OTHERS, 3]
        ndy = e_1[:, 1:1 + MAX_OTHERS, 4]
        dist_l1 = (ndx.abs() + ndy.abs()) / max(self.inv_vis, 1e-4)
        dist_masked = dist_l1.masked_fill(~nbr_valid, 1e6)
        min_dist, min_j = dist_masked.min(dim=-1)  # (B,) in 0..5

        # Only evaluate opponent reaction when nearest neighbor is within strike range (<= 2.1 cells)
        in_range = has_any & (min_dist <= 2.1)
        if not in_range.any():
            return p_die, r_retal

        idx_r = torch.nonzero(in_range, as_tuple=False).squeeze(-1)
        e_sub = e_1[idx_r]
        m_sub = m_1[idx_r]
        j_sub = min_j[idx_r] + 1  # slot index in 1..6
        b_idx = torch.arange(idx_r.shape[0], device=dev)

        # Gather nearest neighbor token into slot 1 of a temporary view for flip_perspective
        e_tmp = e_sub.clone()
        m_tmp = m_sub.clone()
        e_tmp[:, 1, :] = e_sub[b_idx, j_sub, :]
        m_tmp[:, 1] = m_sub[b_idx, j_sub]

        est_ent, est_mask, valid = flip_perspective(e_tmp, m_tmp, nbr_slot=1)
        nbr_tok = e_tmp[:, 1, :]
        g_est = torch.zeros((idx_r.shape[0], N_DRIVES), device=dev)
        g_est[:, 0] = 0.5
        g_est[:, 6] = torch.clamp(nbr_tok[:, 11] + torch.clamp(nbr_tok[:, 5] * 2.0, min=0.0), 0.0, 1.0)
        h_zero = torch.zeros((idx_r.shape[0], self.d_mem), device=dev)

        z_b, _ = self.net.encode(est_ent, est_mask, h_zero)
        pb_act, _, _, _, _ = self.net.predict_wm(z_b)
        qb_act, _, _, _ = self.net.predict_q(z_b, g_est)
        b_log = 0.5 * torch.einsum("nak,nk->na", pb_act, g_est[:, :N_OUTCOME]) + 0.5 * qb_act

        # Observable physical legality for B in E_1
        d_cells = min_dist[idx_r]
        not_adj = d_cells > 1.05
        b_log[not_adj, 7] = -1e9
        b_log[not_adj, 10] = -1e9
        b_log[not_adj, 14] = -1e9
        p_b = F.softmax(b_log / 0.25, dim=-1)
        p_b_atk = (p_b[:, 3] + p_b[:, 4] + p_b[:, 7]) * (1.0 - nbr_tok[:, 10])

        # Physical lethality: stronger opponent (nbr_tok[:, 5] > 0) one-shots; equal realm hurts
        rdiff = nbr_tok[:, 5]
        lethality = torch.where(rdiff > 0.05, torch.ones_like(rdiff),
                                torch.where(rdiff >= -0.05, torch.full_like(rdiff, 0.35),
                                            torch.full_like(rdiff, 0.05)))
        p_die_sub = torch.clamp(p_b_atk * lethality, 0.0, 0.95)
        # Expected homeostatic cost weighted strictly by A's own evolvable genes (vit g[0], -hurt g[5])
        g_sub = g_rep[idx_r]
        death_cost = g_sub[:, 0] * (e_sub[:, 0, 6] + 1.5) + torch.clamp(-g_sub[:, 5], min=0.0)
        r_retal_sub = -p_die_sub * death_cost

        p_die[idx_r] = p_die_sub
        r_retal[idx_r] = r_retal_sub
        return p_die, r_retal

    @torch.no_grad()
    def _stage4_counterfactual_rollout(self, ent_t, mask_t, h_t, g_t, legal_t,
                                       pred_act, pred_dir_move, u_wm_act, u_wm_dmove,
                                       base_val, d_log_move, d_log_int):
        """Stage 4: Explicit Entity-Level Counterfactual Rollout (Level-1 & Level-2).
        Evaluates ALL 4 MOVE directions + ALL legal non-move actions (zero Top-4 myopic pruning!).
        """
        n = ent_t.shape[0]
        dev = self.device
        g_out = g_t[:, :N_OUTCOME]

        # --- (A) 4-Direction MOVE Explicit Counterfactual (N/E/S/W) ---
        e0_m4 = ent_t.unsqueeze(1).expand(n, 4, MAX_ENTITIES, ENTITY_DIM).reshape(n * 4, MAX_ENTITIES, ENTITY_DIM)
        m0_m4 = mask_t.unsqueeze(1).expand(n, 4, MAX_ENTITIES).reshape(n * 4, MAX_ENTITIES)
        h0_m4 = h_t.unsqueeze(1).expand(n, 4, self.d_mem).reshape(n * 4, self.d_mem)
        g_m4 = g_t.unsqueeze(1).expand(n, 4, N_DRIVES).reshape(n * 4, N_DRIVES)
        a_m4 = torch.full((n * 4,), MOVE_ACTION_ID, dtype=torch.long, device=dev)
        d_m4 = torch.arange(4, device=dev).unsqueeze(0).expand(n, 4).reshape(n * 4)
        dy_m4 = pred_dir_move.reshape(n * 4, N_OUTCOME)

        e1_m4, m1_m4, _ = apply_entity_action(e0_m4, m0_m4, a_m4, d_m4, dy_m4, inv_vis=self.inv_vis)
        p_die_m4, r_ret_m4 = self._cf_level1_opponent_risk(e1_m4, m1_m4, g_m4)
        z1_m4, _ = self.target_net.encode(e1_m4, m1_m4, h0_m4)
        q1_m4, _, _, _ = self.target_net.predict_q(z1_m4, g_m4)
        legal_m4 = legal_t.unsqueeze(1).expand(n, 4, N_ACTIONS).reshape(n * 4, N_ACTIONS)
        v1_m4 = q1_m4.masked_fill(~legal_m4, -1e9).max(dim=-1).values
        r1_m4 = u_wm_dmove.reshape(n * 4)
        g_move_4 = (r1_m4 + r_ret_m4 + self.td_gamma * (1.0 - p_die_m4) * v1_m4).view(n, 4)

        d_log_move_new = (1.0 - self.rollout_w) * d_log_move + self.rollout_w * g_move_4
        best_move_val = g_move_4.max(dim=-1).values

        # --- (B) All 14 Non-Move Actions Explicit Counterfactual (no Top-4 pruning!) ---
        non_move_ids = torch.arange(1, N_ACTIONS, device=dev)  # 14 actions: 1..14
        k_nm = non_move_ids.shape[0]
        e0_nm = ent_t.unsqueeze(1).expand(n, k_nm, MAX_ENTITIES, ENTITY_DIM).reshape(n * k_nm, MAX_ENTITIES, ENTITY_DIM)
        m0_nm = mask_t.unsqueeze(1).expand(n, k_nm, MAX_ENTITIES).reshape(n * k_nm, MAX_ENTITIES)
        h0_nm = h_t.unsqueeze(1).expand(n, k_nm, self.d_mem).reshape(n * k_nm, self.d_mem)
        g_nm = g_t.unsqueeze(1).expand(n, k_nm, N_DRIVES).reshape(n * k_nm, N_DRIVES)
        a_nm = non_move_ids.unsqueeze(0).expand(n, k_nm).reshape(n * k_nm)
        d_int_best = d_log_int.argmax(dim=-1)
        d_nm = d_int_best.unsqueeze(1).expand(n, k_nm).reshape(n * k_nm)
        dy_nm = pred_act[:, 1:, :].reshape(n * k_nm, N_OUTCOME)

        e1_nm, m1_nm, killed_nm = apply_entity_action(e0_nm, m0_nm, a_nm, d_nm, dy_nm, inv_vis=self.inv_vis)

        # Level-2 Recursive Deterrence: if A killed a neighbor in E_1, weaker bystanders
        # see A's raised kill-aura and vacate A's vicinity in E_2 (clearing the qi eye!)
        if self.cf_level >= 2 and killed_nm.any():
            # Weaker surviving bystanders in slots 1..MAX_OTHERS (nbr_rdiff < -0.05)
            bystander_weak = (~m1_nm[:, 1:1 + MAX_OTHERS]) & (e1_nm[:, 1:1 + MAX_OTHERS, 5] < -0.05)
            deterred = bystander_weak & killed_nm.view(-1, 1)
            if deterred.any():
                m1_nm[:, 1:1 + MAX_OTHERS] = m1_nm[:, 1:1 + MAX_OTHERS] | deterred
                e1_nm[:, 1:1 + MAX_OTHERS][deterred] = 0.0

        p_die_nm, r_ret_nm = self._cf_level1_opponent_risk(e1_nm, m1_nm, g_nm)
        z1_nm, _ = self.target_net.encode(e1_nm, m1_nm, h0_nm)
        q1_nm, _, _, _ = self.target_net.predict_q(z1_nm, g_nm)
        legal_nm = legal_t.unsqueeze(1).expand(n, k_nm, N_ACTIONS).reshape(n * k_nm, N_ACTIONS)
        v1_nm = q1_nm.masked_fill(~legal_nm, -1e9).max(dim=-1).values
        r1_nm = u_wm_act[:, 1:].reshape(n * k_nm)
        g_nm_ret = (r1_nm + r_ret_nm + self.td_gamma * (1.0 - p_die_nm) * v1_nm).view(n, k_nm)

        g_all = torch.cat([best_move_val.unsqueeze(1), g_nm_ret], dim=1)  # (n, 15)
        base_new = (1.0 - self.rollout_w) * base_val + self.rollout_w * g_all
        return base_new, d_log_move_new

    @torch.no_grad()
    def forward_batch(self, slots, ent, mask, legal_mask=None):
        """Batched forward pass returning (a_log, d_log, s_log, h_new_8)."""
        slots = np.asarray(slots, dtype=np.int64)
        n = len(slots)
        if n == 0:
            return (np.zeros((0, N_ACTIONS), dtype=np.float32),
                    np.zeros((0, 4), dtype=np.float32),
                    np.zeros((0, self.k_sig), dtype=np.float32),
                    np.zeros((0, 8), dtype=np.float32))

        ent_t = torch.from_numpy(ent).to(self.device, non_blocking=True)
        mask_t = torch.from_numpy(mask).to(self.device, non_blocking=True)
        h_t = torch.from_numpy(self.h_priv[slots]).to(self.device, non_blocking=True)
        g_t = torch.from_numpy(self.drives[slots]).to(self.device, non_blocking=True)
        if legal_mask is not None:
            legal_t = torch.from_numpy(np.asarray(legal_mask, dtype=np.bool_)).to(self.device, non_blocking=True)
        else:
            legal_t = torch.ones((n, N_ACTIONS), dtype=torch.bool, device=self.device)

        self.net.eval()
        z, h_new = self.net.encode(ent_t, mask_t, h_t)
        pred_act, pred_dir_move, pred_dir_int, _gate, _env_dy = self.net.predict_wm(z)
        q_act, q_dir_move, q_dir_int, s_log = self.net.predict_q(z, g_t)

        # Balanced 1-step causal WM utility + long-term TD Q (split MOVE vs INTERACT dirs)
        g_out = g_t[:, :N_OUTCOME]
        u_wm_act = torch.einsum("nak,nk->na", pred_act, g_out)
        u_wm_dmove = torch.einsum("ndk,nk->nd", pred_dir_move, g_out)
        u_wm_dint = torch.einsum("ndk,nk->nd", pred_dir_int, g_out)

        base_val = 0.5 * u_wm_act + 0.5 * q_act
        d_log_move = 0.5 * u_wm_dmove + 0.5 * q_dir_move
        d_log_int = 0.5 * u_wm_dint + 0.5 * q_dir_int

        # Zero-cheating Level-1 ToM opponent attack probability (fed into latent rollout)
        p_b_atk = self._estimate_opponent_attack_prob(ent_t, mask_t)
        self.last_p_b_atk[slots] = p_b_atk.cpu().numpy()

        # Mask illegal actions BEFORE UCB & Top-K rollout so search budget is 100% legal!
        err_t = torch.from_numpy(self.act_err_ema[slots]).to(self.device, non_blocking=True)
        cnt_t = torch.from_numpy(self.act_counts[slots]).to(self.device, non_blocking=True)
        curiosity = (0.15 * g_t[:, 8:9] * err_t + self.ucb_c / torch.sqrt(1.0 + cnt_t)) * legal_t.float()

        cand_score = (base_val + curiosity).masked_fill(~legal_t, -1e9)

        # Stage 4: Explicit Entity-Level Counterfactual Rollout (Level-1 & Level-2, zero Top-4 pruning)
        if self.cf_level >= 1 and n > 0:
            base_val, d_log_move = self._stage4_counterfactual_rollout(
                ent_t, mask_t, h_t, g_t, legal_t,
                pred_act, pred_dir_move, u_wm_act, u_wm_dmove,
                base_val, d_log_move, d_log_int,
            )
        # Stage 3 fallback: Batched 2-step Latent Lookahead
        elif self.rollout_k > 0 and n > 0:
            # (A) 4-Direction MOVE Latent Rollout: compare N/E/S/W escape/navigation in latent space
            z0_m4 = z.unsqueeze(1).expand(n, 4, self.d_model).reshape(n * 4, self.d_model)
            g_m4 = g_t.unsqueeze(1).expand(n, 4, N_DRIVES).reshape(n * 4, N_DRIVES)
            g_out_m4 = g_m4[:, :N_OUTCOME]
            a_m4 = torch.full((n * 4,), MOVE_ACTION_ID, dtype=torch.long, device=self.device)
            d_m4 = torch.arange(4, device=self.device).unsqueeze(0).expand(n, 4).reshape(n * 4)
            pb_m4 = p_b_atk.unsqueeze(1).expand(n, 4).reshape(n * 4)
            legal_m4 = legal_t.unsqueeze(1).expand(n, 4, N_ACTIONS).reshape(n * 4, N_ACTIONS)

            r1_m4 = u_wm_dmove.reshape(n * 4)
            z1_m4 = self.net.step_latent(z0_m4, a_m4, d_m4, pb_m4)
            pa1_m4, _, _, _, _ = self.net.predict_wm(z1_m4)
            u1_m4 = torch.einsum("nak,nk->na", pa1_m4, g_out_m4).masked_fill(~legal_m4, -1e9)
            r2_m4, ab1_m4 = u1_m4.max(dim=-1)
            z2_m4 = self.net.step_latent(z1_m4, ab1_m4, d_m4, pb_m4)
            q2_m4, _, _, _ = self.target_net.predict_q(z2_m4, g_m4)
            v2_m4 = q2_m4.masked_fill(~legal_m4, -1e9).max(dim=-1).values
            g_ret_m4 = (r1_m4 + self.td_gamma * r2_m4 + (self.td_gamma ** 2) * v2_m4).view(n, 4)
            d_log_move = (1.0 - self.rollout_w) * d_log_move + self.rollout_w * g_ret_m4

            # (B) Top-K Legal Action Latent Rollout
            k_cand = min(self.rollout_k, N_ACTIONS)
            top_vals, top_idx = torch.topk(cand_score, k=k_cand, dim=-1)
            valid_top = top_vals > -1e8

            z0_rep = z.unsqueeze(1).expand(n, k_cand, self.d_model).reshape(n * k_cand, self.d_model)
            g_rep = g_t.unsqueeze(1).expand(n, k_cand, N_DRIVES).reshape(n * k_cand, N_DRIVES)
            g_out_rep = g_rep[:, :N_OUTCOME]
            a_flat = top_idx.reshape(n * k_cand)
            d_move_best = d_log_move.argmax(dim=-1).unsqueeze(1).expand(n, k_cand).reshape(n * k_cand)
            d_int_best = d_log_int.argmax(dim=-1).unsqueeze(1).expand(n, k_cand).reshape(n * k_cand)
            d_rep = torch.where(a_flat == MOVE_ACTION_ID, d_move_best, d_int_best)
            pb_rep = p_b_atk.unsqueeze(1).expand(n, k_cand).reshape(n * k_cand)

            r_1 = u_wm_act.gather(1, top_idx).reshape(n * k_cand)
            z_1 = self.net.step_latent(z0_rep, a_flat, d_rep, pb_rep)

            pred_act_1, _, _, _, _ = self.net.predict_wm(z_1)
            u_1 = torch.einsum("nak,nk->na", pred_act_1, g_out_rep)
            legal_rep = legal_t.unsqueeze(1).expand(n, k_cand, N_ACTIONS).reshape(n * k_cand, N_ACTIONS)
            r_2, a_best_1 = u_1.masked_fill(~legal_rep, -1e9).max(dim=-1)
            z_2 = self.net.step_latent(z_1, a_best_1, d_rep, pb_rep)

            q_2, _, _, _ = self.target_net.predict_q(z_2, g_rep)
            v_2 = q_2.masked_fill(~legal_rep, -1e9).max(dim=-1).values

            g_ret = (r_1 + self.td_gamma * r_2 + (self.td_gamma ** 2) * v_2).view(n, k_cand)
            base_top = base_val.gather(1, top_idx)
            blended_base = torch.where(
                valid_top,
                (1.0 - self.rollout_w) * base_top + self.rollout_w * g_ret,
                base_top,
            )
            base_val = base_val.scatter(1, top_idx, blended_base)

        a_log = (base_val + curiosity).masked_fill(~legal_t, -1e9)

        # Stage 5: Slow-timescale Strategic Intent Persistence (eliminates per-tick random twitching)
        # Re-evaluates macro-intent every `intent_period` ticks or on hurt/threat interrupt,
        # picking the intent whose legal actions have the highest counterfactual value `base_val`.
        if self.intent_period > 0 and n > 0:
            timers = self.intent_timer[slots]
            cur_int = self.intent_id[slots]
            hurt_now = (ent[:, 0, 12] > 0.5)
            threat_now = (self.last_p_b_atk[slots] > 0.25)
            replan = (timers <= 0) | hurt_now | threat_now
            if replan.any():
                # Score each of the 6 macro-intents by max legal counterfactual value of its actions
                bv_masked = base_val.masked_fill(~legal_t, -1e9)  # (n, 15)
                # (n, 6, 15) -> max over actions belonging to each intent
                im = self._intent_mat.unsqueeze(0)  # (1, 6, 15)
                scores_i = bv_masked.unsqueeze(1).masked_fill(im < 0.5, -1e9).max(dim=-1).values  # (n, 6)
                best_i = scores_i.argmax(dim=-1).cpu().numpy()
                cur_int = np.where(replan, best_i, cur_int)
                timers = np.where(replan, self.intent_period, timers)
            self.intent_id[slots] = cur_int
            self.intent_timer[slots] = timers - 1

            int_t = torch.from_numpy(cur_int).to(self.device)
            focus_mask = self._intent_mat[int_t]  # (n, 15) in {0, 1}
            # Gentle coherence bonus for on-intent actions (only among legal actions)
            a_log = (a_log + self.intent_strength * focus_mask).masked_fill(~legal_t, -1e9)

        self.last_d_log_int = d_log_int.cpu().numpy()
        stance_log = self.net.predict_stance(z, g_t)
        self.last_stance_log = stance_log.cpu().numpy()

        h_new_np = h_new.cpu().numpy()
        self.h_priv[slots] = h_new_np
        return (a_log.cpu().numpy(), d_log_move.cpu().numpy(),
                s_log.cpu().numpy(), h_new_np[:, :8].copy())

    def learn_step(self, slots, ent_prev, mask_prev, h_prev, acts, dirs, dy,
                   ent_next, mask_next, h_next, done=None, next_legal=None, p_b_atk=None, stances=None):
        """Push transitions (including terminal death transitions!) and run GPU mini-batch updates."""
        n = len(slots)
        if n == 0:
            return
        slots = np.asarray(slots, dtype=np.int64)
        acts = np.asarray(acts, dtype=np.int64)
        dirs = np.asarray(dirs, dtype=np.int64)
        if done is None:
            done_arr = np.zeros(n, dtype=np.float32)
        else:
            done_arr = np.asarray(done, dtype=np.float32)
        if next_legal is None:
            legal_n_arr = np.ones((n, N_ACTIONS), dtype=np.bool_)
        else:
            legal_n_arr = np.asarray(next_legal, dtype=np.bool_)
        if p_b_atk is None:
            pb_arr = self.last_p_b_atk[slots].copy()
        else:
            pb_arr = np.asarray(p_b_atk, dtype=np.float32)
        if stances is None:
            st_arr = np.zeros(n, dtype=np.int64)
        else:
            st_arr = np.asarray(stances, dtype=np.int64)

        with torch.no_grad():
            ent_t = torch.from_numpy(ent_prev).to(self.device)
            mask_t = torch.from_numpy(mask_prev).to(self.device)
            h_t = torch.from_numpy(h_prev).to(self.device)
            self.net.eval()
            z_cur, _ = self.net.encode(ent_t, mask_t, h_t)
            p_act_all, _, _, _, _ = self.net.predict_wm(z_cur)
            idx_cur = torch.arange(n, device=self.device)
            act_t = torch.from_numpy(acts).to(self.device)
            dy_t = torch.from_numpy(dy).to(self.device)
            err_cur = (p_act_all[idx_cur, act_t] - dy_t).pow(2).mean(dim=-1).cpu().numpy()

        for i in range(n):
            s_i = slots[i]
            a_i = acts[i]
            if done_arr[i] < 0.5:
                self.act_counts[s_i, a_i] += 1.0
                self.act_err_ema[s_i, a_i] = 0.85 * self.act_err_ema[s_i, a_i] + 0.15 * float(min(2.0, err_cur[i]))
            p = self.buf_ptr
            self.buf_ent[p] = ent_prev[i]
            self.buf_mask[p] = mask_prev[i]
            self.buf_h[p] = h_prev[i]
            self.buf_g[p] = self.drives[s_i]
            self.buf_act[p] = a_i
            self.buf_dir[p] = dirs[i]
            self.buf_dy[p] = dy[i]
            self.buf_ent_n[p] = ent_next[i]
            self.buf_mask_n[p] = mask_next[i]
            self.buf_h_n[p] = h_next[i]
            self.buf_done[p] = done_arr[i]
            self.buf_legal_n[p] = legal_n_arr[i]
            self.buf_pb[p] = pb_arr[i]
            self.buf_stance[p] = st_arr[i]
            self.buf_ptr = (p + 1) % self.buf_cap
            if self.buf_size < self.buf_cap:
                self.buf_size += 1

        self._step_counter += 1
        if self.buf_size < min(64, self.batch_size) or (self._step_counter % self.train_every != 0):
            return

        bs = min(self.batch_size, self.buf_size)
        # Death/Combat Prioritized Replay (15%) + Uniform (42.5%) + Action-Stratified (42.5%)
        evt_mask = ((self.buf_done[:self.buf_size] > 0.5)
                    | (self.buf_dy[:self.buf_size, 5] < -0.5)
                    | (self.buf_dy[:self.buf_size, 6] > 0.5))
        evt_pos = np.flatnonzero(evt_mask)
        n_evt = min(int(bs * 0.15), len(evt_pos)) if len(evt_pos) > 0 else 0
        idx_evt = evt_pos[np.random.randint(0, len(evt_pos), size=n_evt)] if n_evt > 0 else np.empty(0, dtype=np.int64)

        rem = bs - n_evt
        n_uni = rem // 2
        idx_uni = np.random.randint(0, self.buf_size, size=n_uni)
        n_strat = rem - n_uni
        acts_in_buf = self.buf_act[:self.buf_size]
        present = np.unique(acts_in_buf)
        per_a = max(1, n_strat // max(1, len(present)))
        strat_parts = []
        for a_val in present:
            pos_a = np.flatnonzero(acts_in_buf == a_val)
            take = min(per_a, len(pos_a)) if len(pos_a) > 0 else 0
            if take > 0:
                strat_parts.append(pos_a[np.random.randint(0, len(pos_a), size=take)])
        if strat_parts:
            idx_strat = np.concatenate(strat_parts)
            if len(idx_strat) < n_strat:
                pad = np.random.randint(0, self.buf_size, size=n_strat - len(idx_strat))
                idx_strat = np.concatenate([idx_strat, pad])
            else:
                idx_strat = idx_strat[:n_strat]
            idx = np.concatenate([idx_evt, idx_uni, idx_strat])
        else:
            idx = np.random.randint(0, self.buf_size, size=bs)

        ent_b = torch.from_numpy(self.buf_ent[idx]).to(self.device)
        mask_b = torch.from_numpy(self.buf_mask[idx]).to(self.device)
        h_b = torch.from_numpy(self.buf_h[idx]).to(self.device)
        g_b = torch.from_numpy(self.buf_g[idx]).to(self.device)
        act_b = torch.from_numpy(self.buf_act[idx]).to(self.device)
        dir_b = torch.from_numpy(self.buf_dir[idx]).to(self.device)
        dy_b = torch.from_numpy(self.buf_dy[idx]).to(self.device)
        ent_n = torch.from_numpy(self.buf_ent_n[idx]).to(self.device)
        mask_n = torch.from_numpy(self.buf_mask_n[idx]).to(self.device)
        h_n = torch.from_numpy(self.buf_h_n[idx]).to(self.device)
        done_b = torch.from_numpy(self.buf_done[idx]).to(self.device)
        legal_n_b = torch.from_numpy(self.buf_legal_n[idx]).to(self.device)
        pb_b = torch.from_numpy(self.buf_pb[idx]).to(self.device)
        st_b = torch.from_numpy(self.buf_stance[idx]).to(self.device)

        self.net.train()
        z, _ = self.net.encode(ent_b, mask_b, h_b)
        pred_act, pred_dmove, pred_dint, gate, _env_dy = self.net.predict_wm(z)
        q_act, q_dmove, q_dint, _ = self.net.predict_q(z, g_b)
        q_st = self.net.predict_stance(z, g_b)

        b_idx = torch.arange(bs, device=self.device)
        p_act = pred_act[b_idx, act_b]
        p_dmove = pred_dmove[b_idx, dir_b]
        p_dint = pred_dint[b_idx, dir_b]
        g_chosen = gate[b_idx, act_b]

        # Split directional WM loss: MOVE head on MOVE only, INTERACT head on combat/teach/give only
        is_move = (act_b == MOVE_ACTION_ID)
        is_int = self._int_dir_mask[act_b]
        loss_wm_act = F.mse_loss(p_act, dy_b)
        loss_wm_dm = F.mse_loss(p_dmove[is_move], dy_b[is_move]) if is_move.any() else torch.tensor(0.0, device=self.device)
        loss_wm_di = F.mse_loss(p_dint[is_int], dy_b[is_int]) if is_int.any() else torch.tensor(0.0, device=self.device)
        loss_wm = loss_wm_act + 0.5 * (loss_wm_dm + loss_wm_di)
        loss_l1 = self.causal_l1 * F.relu(g_chosen.mean() - 0.12)

        # Target-network TD target with terminal (1 - done) mask & legal next-action mask
        with torch.no_grad():
            z_next, _ = self.target_net.encode(ent_n, mask_n, h_n)
            q_act_n, q_dmove_n, q_dint_n, _ = self.target_net.predict_q(z_next, g_b)
            q_st_n = self.target_net.predict_stance(z_next, g_b)
            q_act_n_masked = q_act_n.masked_fill(~legal_n_b, -1e9)
            v_next_act = q_act_n_masked.max(dim=-1).values
            v_next_dm = q_dmove_n.max(dim=-1).values
            v_next_di = q_dint_n.max(dim=-1).values
            v_next_st = q_st_n.max(dim=-1).values
            r_b = (dy_b * g_b[:, :N_OUTCOME]).sum(dim=-1)
            not_done = 1.0 - done_b
            td_target_act = r_b + self.td_gamma * not_done * v_next_act
            td_target_dm = r_b + self.td_gamma * not_done * v_next_dm
            td_target_di = r_b + self.td_gamma * not_done * v_next_di
            td_target_st = r_b + self.td_gamma * not_done * v_next_st

        loss_q_act = F.smooth_l1_loss(q_act[b_idx, act_b], td_target_act)
        loss_q_dm = F.smooth_l1_loss(q_dmove[b_idx[is_move], dir_b[is_move]], td_target_dm[is_move]) if is_move.any() else torch.tensor(0.0, device=self.device)
        loss_q_di = F.smooth_l1_loss(q_dint[b_idx[is_int], dir_b[is_int]], td_target_di[is_int]) if is_int.any() else torch.tensor(0.0, device=self.device)
        loss_q_st = F.smooth_l1_loss(q_st[b_idx, st_b], td_target_st)
        loss_q = loss_q_act + 0.5 * (loss_q_dm + loss_q_di) + 0.25 * loss_q_st

        # Action + Direction + Opponent-ToM conditioned latent transition loss (non-terminal only)
        alive_mask = done_b < 0.5
        if alive_mask.any():
            z_next_pred = self.net.step_latent(z[alive_mask], act_b[alive_mask], dir_b[alive_mask], pb_b[alive_mask])
            loss_trans = F.mse_loss(z_next_pred, z_next[alive_mask].detach())
        else:
            loss_trans = torch.tensor(0.0, device=self.device)

        loss = loss_wm + loss_l1 + 0.5 * loss_q + 0.5 * loss_trans
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
        self.opt.step()

        # Polyak EMA update for stable Target Q & Target Latent Encoder
        with torch.no_grad():
            ema = self.target_ema
            for tp, p in zip(self.target_net.parameters(), self.net.parameters()):
                tp.data.mul_(1.0 - ema).add_(p.data, alpha=ema)

        self.last_mse = float(loss_wm.detach().cpu().item())
        self.last_gate_mean = float(g_chosen.detach().mean().cpu().item())
        self.last_trans_mse = float(loss_trans.detach().cpu().item())
