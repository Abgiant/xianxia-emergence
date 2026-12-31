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

from body.entity_sense import ENTITY_DIM, MAX_ENTITIES
from brain.net import N_ACTIONS
from brain.world_model import N_OUTCOME, N_DRIVES

# Actions whose physical outcome actually depends on cardinal direction `d`:
# A_MOVE(0), A_EX2(3), A_EX3(4), A_MELEE(7), A_GIVE(10), A_TEACH(14)
DIR_ACTION_IDS = (0, 3, 4, 7, 10, 14)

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
            # Directional world model (4 directions x N_OUTCOME)
            self.f_dir = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 4 * N_OUTCOME),
            )

            # Gene-conditioned FiLM -> long-term Q_act, Q_dir, and signal heads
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
            self.q_dir = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 4),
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
            pred_dir = self.f_dir(z).view(n, 4, N_OUTCOME)
            return pred_act, pred_dir, gate, env_dy

        def predict_q(self, z, genes):
            film = self.gene_film(genes)
            scale, shift = film.chunk(2, dim=-1)
            z_cond = z * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * shift
            return self.q_act(z_cond), self.q_dir(z_cond), self.sig_head(z_cond)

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
                 rollout_k=0, rollout_w=0.5, target_ema=0.02):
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

        self._dir_act_mask = torch.zeros(N_ACTIONS, dtype=torch.bool, device=self.device)
        for aid_d in DIR_ACTION_IDS:
            self._dir_act_mask[aid_d] = True

        # Per-agent private state (strictly isolated)
        self.drives = np.zeros((self.cap, N_DRIVES), dtype=np.float32)
        self.h_priv = np.zeros((self.cap, self.d_mem), dtype=np.float32)
        self.act_err_ema = np.full((self.cap, N_ACTIONS), 0.25, dtype=np.float32)
        self.act_counts = np.zeros((self.cap, N_ACTIONS), dtype=np.float32)
        self.last_p_b_atk = np.zeros(self.cap, dtype=np.float32)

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
        pb_act, _, _, _ = self.net.predict_wm(z_b)
        qb_act, _, _ = self.net.predict_q(z_b, g_est)
        b_log = 0.5 * torch.einsum("nak,nk->na", pb_act, g_est[:, :N_OUTCOME]) + 0.5 * qb_act

        # Observable physical legality for B (e.g. cannot melee from >1 cell, no stones -> no drop/consume)
        dist_sq = nbr_tok[:, 3].pow(2) + nbr_tok[:, 4].pow(2)
        not_adj = dist_sq > 0.10  # >1 cell when vis=4 (1/4=0.25 -> 0.0625)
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
        pred_act, pred_dir, _gate, _env_dy = self.net.predict_wm(z)
        q_act, q_dir, s_log = self.net.predict_q(z, g_t)

        # Balanced 1-step causal WM utility + long-term TD Q (no double-counting)
        g_out = g_t[:, :N_OUTCOME]
        u_wm_act = torch.einsum("nak,nk->na", pred_act, g_out)
        u_wm_dir = torch.einsum("ndk,nk->nd", pred_dir, g_out)

        base_val = 0.5 * u_wm_act + 0.5 * q_act
        d_log = 0.5 * u_wm_dir + 0.5 * q_dir

        # Zero-cheating Level-1 ToM opponent attack probability (fed into latent rollout)
        p_b_atk = self._estimate_opponent_attack_prob(ent_t, mask_t)
        self.last_p_b_atk[slots] = p_b_atk.cpu().numpy()

        # Mask illegal actions BEFORE UCB & Top-K rollout so search budget is 100% legal!
        err_t = torch.from_numpy(self.act_err_ema[slots]).to(self.device, non_blocking=True)
        cnt_t = torch.from_numpy(self.act_counts[slots]).to(self.device, non_blocking=True)
        curiosity = (0.15 * g_t[:, 8:9] * err_t + self.ucb_c / torch.sqrt(1.0 + cnt_t)) * legal_t.float()

        cand_score = (base_val + curiosity).masked_fill(~legal_t, -1e9)

        # Unified System 2: Batched 2-step Action+Direction+ToM Latent Lookahead over LEGAL Top-K
        if self.rollout_k > 0 and n > 0:
            k_cand = min(self.rollout_k, N_ACTIONS)
            top_vals, top_idx = torch.topk(cand_score, k=k_cand, dim=-1)  # (n, K)
            valid_top = top_vals > -1e8  # (n, K) bool: only blend truly legal candidates

            z0_rep = z.unsqueeze(1).expand(n, k_cand, self.d_model).reshape(n * k_cand, self.d_model)
            g_rep = g_t.unsqueeze(1).expand(n, k_cand, N_DRIVES).reshape(n * k_cand, N_DRIVES)
            g_out_rep = g_rep[:, :N_OUTCOME]
            a_flat = top_idx.reshape(n * k_cand)
            d_best = d_log.argmax(dim=-1)
            d_rep = d_best.unsqueeze(1).expand(n, k_cand).reshape(n * k_cand)
            pb_rep = p_b_atk.unsqueeze(1).expand(n, k_cand).reshape(n * k_cand)

            # Step 1 immediate utility r_1 + ToM/direction-conditioned transition to z_1
            r_1 = u_wm_act.gather(1, top_idx).reshape(n * k_cand)
            z_1 = self.net.step_latent(z0_rep, a_flat, d_rep, pb_rep)

            # Step 2 imagined utility r_2 (masked to legal_t as conservative affordance prior)
            pred_act_1, _, _, _ = self.net.predict_wm(z_1)
            u_1 = torch.einsum("nak,nk->na", pred_act_1, g_out_rep)
            legal_rep = legal_t.unsqueeze(1).expand(n, k_cand, N_ACTIONS).reshape(n * k_cand, N_ACTIONS)
            u_1_masked = u_1.masked_fill(~legal_rep, -1e9)
            r_2, a_best_1 = u_1_masked.max(dim=-1)
            z_2 = self.net.step_latent(z_1, a_best_1, d_rep, pb_rep)

            # Step 3 bootstrapped long-term Q value at z_2 (via target_net for stability)
            q_2, _, _ = self.target_net.predict_q(z_2, g_rep)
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

        h_new_np = h_new.cpu().numpy()
        self.h_priv[slots] = h_new_np
        return (a_log.cpu().numpy(), d_log.cpu().numpy(),
                s_log.cpu().numpy(), h_new_np[:, :8].copy())

    def learn_step(self, slots, ent_prev, mask_prev, h_prev, acts, dirs, dy,
                   ent_next, mask_next, h_next, done=None, next_legal=None, p_b_atk=None):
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

        with torch.no_grad():
            ent_t = torch.from_numpy(ent_prev).to(self.device)
            mask_t = torch.from_numpy(mask_prev).to(self.device)
            h_t = torch.from_numpy(h_prev).to(self.device)
            self.net.eval()
            z_cur, _ = self.net.encode(ent_t, mask_t, h_t)
            p_act_all, _, _, _ = self.net.predict_wm(z_cur)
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
            self.buf_ptr = (p + 1) % self.buf_cap
            if self.buf_size < self.buf_cap:
                self.buf_size += 1

        self._step_counter += 1
        if self.buf_size < min(64, self.batch_size) or (self._step_counter % self.train_every != 0):
            return

        bs = min(self.batch_size, self.buf_size)
        # 50% uniform + 50% action-stratified sampling (also ensures death transitions are sampled)
        n_uni = bs // 2
        idx_uni = np.random.randint(0, self.buf_size, size=n_uni)
        n_strat = bs - n_uni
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
            idx = np.concatenate([idx_uni, idx_strat])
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

        self.net.train()
        z, _ = self.net.encode(ent_b, mask_b, h_b)
        pred_act, pred_dir, gate, _env_dy = self.net.predict_wm(z)
        q_act, q_dir, _ = self.net.predict_q(z, g_b)

        b_idx = torch.arange(bs, device=self.device)
        p_act = pred_act[b_idx, act_b]
        p_dir = pred_dir[b_idx, dir_b]
        g_chosen = gate[b_idx, act_b]

        # Directional WM & Q ONLY trained on direction-dependent actions (zero noise from REST/EX1/REPRO)
        is_dir_act = self._dir_act_mask[act_b]
        loss_wm_act = F.mse_loss(p_act, dy_b)
        if is_dir_act.any():
            loss_wm_dir = F.mse_loss(p_dir[is_dir_act], dy_b[is_dir_act])
        else:
            loss_wm_dir = torch.tensor(0.0, device=self.device)
        loss_wm = loss_wm_act + 0.5 * loss_wm_dir
        loss_l1 = self.causal_l1 * F.relu(g_chosen.mean() - 0.12)

        # Target-network TD target with terminal (1 - done) mask & legal next-action mask
        with torch.no_grad():
            z_next, _ = self.target_net.encode(ent_n, mask_n, h_n)
            q_act_n, q_dir_n, _ = self.target_net.predict_q(z_next, g_b)
            q_act_n_masked = q_act_n.masked_fill(~legal_n_b, -1e9)
            v_next_act = q_act_n_masked.max(dim=-1).values
            v_next_dir = q_dir_n.max(dim=-1).values
            r_b = (dy_b * g_b[:, :N_OUTCOME]).sum(dim=-1)
            not_done = 1.0 - done_b
            td_target_act = r_b + self.td_gamma * not_done * v_next_act
            td_target_dir = r_b + self.td_gamma * not_done * v_next_dir

        loss_q_act = F.smooth_l1_loss(q_act[b_idx, act_b], td_target_act)
        if is_dir_act.any():
            loss_q_dir = F.smooth_l1_loss(q_dir[b_idx[is_dir_act], dir_b[is_dir_act]], td_target_dir[is_dir_act])
        else:
            loss_q_dir = torch.tensor(0.0, device=self.device)
        loss_q = loss_q_act + 0.5 * loss_q_dir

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
