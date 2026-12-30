"""Stage 1 Shared Entity-Transformer Cortex with Causal Residual World Model.

Architecture (Zero human moral priors, zero LLM, strict per-agent information isolation):
  1. Shared Physical/Relational Cortex (~0.35M params on GPU/CPU):
       - Entity-Centric Self-Attention (2 Transformer layers over local visible tokens:
         self + up to 6 visible agents + up to 3 local resource hotspots).
       - Per-agent private episodic memory GRU (64-dim) updated strictly from each
         agent's own observations.
  2. Causal Residual World Model (pure self-supervised MSE + L1 gate sparsity):
       y_hat(z_t, a, d) = f_env(z_t) + m(z_t, a, d) * f_act(z_t, a, d)
       - f_env(z_t) predicts natural environment drift.
       - m in (0, 1)^8 is a sparse causal gate penalized with L1 so non-causal
         action-outcome superstitions are driven to zero.
  3. Baldwin-Effect Dual Learning (Evolvable Gene Vector g^i + Shared Cortex Gradients):
       - Each agent owns an independent 9-dim evolvable gene vector `drives` (zero-mean
         symmetric random at birth except cellular HP homeostasis g[0] >= 0.05 and
         curiosity g[8] >= 0), evolving strictly via natural selection.
       - FiLM conditioning injects `g^i` into the shared Q-head so the shared cortex
         learns how to maximize each individual's own `g^i` via TD learning.
"""
from __future__ import annotations

import numpy as np

from body.entity_sense import ENTITY_DIM, MAX_ENTITIES
from brain.net import N_ACTIONS
from brain.world_model import N_OUTCOME, N_DRIVES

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

            # Causal Residual World Model: y_hat = f_env(z) + m(z, a, d) * f_act(z, a, d)
            self.f_env = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, N_OUTCOME),
            )
            # Action-specific residual + sparse causal gate (all 15 actions in parallel)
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

        def encode(self, ent, mask, h_prev):
            x = self.entity_in(ent)
            x = self.transformer(x, src_key_padding_mask=mask)
            z_self = x[:, 0, :]  # Self token attended to all visible entities
            h_new = self.gru(z_self, h_prev)
            z = self.fuse(torch.cat([z_self, h_new], dim=-1))
            return z, h_new

        def predict_wm(self, z):
            n = z.shape[0]
            env_dy = self.f_env(z)  # (n, N_OUTCOME)
            act_dy = self.f_act(z).view(n, N_ACTIONS, N_OUTCOME)
            gate = torch.sigmoid(self.m_gate(z).view(n, N_ACTIONS, N_OUTCOME))
            pred_act = env_dy.unsqueeze(1) + gate * act_dy  # (n, N_ACTIONS, N_OUTCOME)
            pred_dir = self.f_dir(z).view(n, 4, N_OUTCOME)
            return pred_act, pred_dir, gate, env_dy

        def predict_q(self, z, genes):
            film = self.gene_film(genes)
            scale, shift = film.chunk(2, dim=-1)
            z_cond = z * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * shift
            return self.q_act(z_cond), self.q_dir(z_cond), self.sig_head(z_cond)


class EntityCortexBank:
    """Manages per-agent private memory & evolvable genes + shared GPU EntityCortexNet."""

    def __init__(self, k_sig, d_model=96, nhead=4, n_layers=2, d_mem=64,
                 cap=64, device="auto", lr=3e-4, td_gamma=0.92,
                 causal_l1=0.01, buffer_size=16384, batch_size=256, train_every=4,
                 tom_enabled=False, tom_weight=0.35, ucb_c=0.6):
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
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=float(lr), weight_decay=1e-4)

        # Per-agent private state (strictly isolated)
        self.drives = np.zeros((self.cap, N_DRIVES), dtype=np.float32)
        self.h_priv = np.zeros((self.cap, self.d_mem), dtype=np.float32)
        self.act_err_ema = np.full((self.cap, N_ACTIONS), 0.25, dtype=np.float32)
        self.act_counts = np.zeros((self.cap, N_ACTIONS), dtype=np.float32)

        # Ring replay buffer for stable mini-batch cortex training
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

    def _grow(self, need):
        if need <= self.cap:
            return
        new_cap = max(need, int(self.cap * 1.5) + 16)
        old = self.cap
        self.cap = new_cap
        for name, fill in (("drives", 0.0), ("h_priv", 0.0), ("act_err_ema", 0.25), ("act_counts", 0.0)):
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
        dr[7] = float(rng.uniform(0.3, 1.2))   # biological reproduction vitality (evolvable)
        dr[8] = abs(dr[8]) * 0.5               # non-negative curiosity
        self.drives[s] = dr
        self.h_priv[s] = 0.0
        self.act_err_ema[s] = 0.25
        self.act_counts[s] = 0.0
        return s

    def clone_mutated(self, src, rng, mutate_p, mutate_sigma):
        s = self._take()
        dr = self.drives[src].copy()
        m = rng.random(N_DRIVES) < mutate_p
        dr[m] += rng.normal(0.0, mutate_sigma, size=int(m.sum())).astype(np.float32)
        dr[0] = max(0.05, dr[0])
        dr[7] = max(0.05, dr[7])
        dr[8] = max(0.0, dr[8])
        self.drives[s] = dr
        self.h_priv[s] = 0.0
        self.act_err_ema[s] = 0.25
        self.act_counts[s] = 0.0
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

    def mutate_inplace(self, slot, rng, mutate_p, mutate_sigma):
        s = int(slot)
        dr = self.drives[s]
        m = rng.random(N_DRIVES) < mutate_p
        if m.any():
            dr[m] += rng.normal(0.0, mutate_sigma, size=int(m.sum())).astype(np.float32)
            dr[0] = max(0.05, dr[0])
            dr[7] = max(0.05, dr[7])
            dr[8] = max(0.0, dr[8])

    @torch.no_grad()
    def forward_batch(self, slots, ent, mask):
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

        self.net.eval()
        z, h_new = self.net.encode(ent_t, mask_t, h_t)
        pred_act, pred_dir, _gate, _env_dy = self.net.predict_wm(z)
        q_act, q_dir, s_log = self.net.predict_q(z, g_t)

        # Combine 1-step causal WM utility + long-term TD Q + curiosity bonus
        g_out = g_t[:, :N_OUTCOME]  # (n, 8)
        u_wm_act = torch.einsum("nak,nk->na", pred_act, g_out)
        u_wm_dir = torch.einsum("ndk,nk->nd", pred_dir, g_out)

        err_t = torch.from_numpy(self.act_err_ema[slots]).to(self.device, non_blocking=True)
        cnt_t = torch.from_numpy(self.act_counts[slots]).to(self.device, non_blocking=True)
        curiosity = g_t[:, 8:9] * err_t + self.ucb_c / torch.sqrt(1.0 + cnt_t)

        a_log = u_wm_act + q_act + curiosity
        d_log = u_wm_dir + q_dir

        # Stage 2: Lightweight Level-1 Theory of Mind (1st-order opponent reaction)
        # Strictly zero-cheating: builds neighbor B's estimated view ONLY from A's
        # observable entity token E[:, 1, :] (never touches B's private MP/memory/genes).
        if self.tom_enabled and n > 0:
            has_nbr = ~mask_t[:, 1]  # (n,) bool: True if nearest visible neighbor B exists
            if has_nbr.any():
                idx_n = torch.nonzero(has_nbr, as_tuple=False).squeeze(-1)
                m_cnt = idx_n.shape[0]
                self_tok = ent_t[idx_n, 0, :]   # (m, 16)
                nbr_tok = ent_t[idx_n, 1, :]    # (m, 16)

                # Construct B's estimated local entity view (strictly observable cues)
                est_ent = torch.zeros((m_cnt, MAX_ENTITIES, ENTITY_DIM), device=self.device)
                est_mask = torch.ones((m_cnt, MAX_ENTITIES), dtype=torch.bool, device=self.device)
                # B's self token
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
                # A from B's perspective (token 1)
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

                # Estimated opponent gene vector g_est_B inferred purely from kill-aura
                g_est = torch.zeros((m_cnt, N_DRIVES), device=self.device)
                g_est[:, 0] = 0.5                     # baseline survival
                g_est[:, 6] = nbr_tok[:, 11]          # kill-aura -> inferred aggression
                h_zero = torch.zeros((m_cnt, self.d_mem), device=self.device)

                z_b, _ = self.net.encode(est_ent, est_mask, h_zero)
                pb_act, _, _, _ = self.net.predict_wm(z_b)
                qb_act, _, _ = self.net.predict_q(z_b, g_est)
                b_log = torch.einsum("nak,nk->na", pb_act, g_est[:, :N_OUTCOME]) + qb_act
                p_b = F.softmax(b_log / 0.35, dim=-1)  # (m, 15)

                # B's predicted attack/retaliation prob (execute_2=3, execute_3=4, melee=7)
                p_b_atk = p_b[:, 3] + p_b[:, 4] + p_b[:, 7]
                # Stage 2.2: Only trigger imminent deterrence when B is within strike range
                # (~2 cells) AND is observably stronger or has kill-aura (not a harmless distant peer).
                dist_sq = nbr_tok[:, 3].pow(2) + nbr_tok[:, 4].pow(2)
                in_range = (dist_sq <= 0.30).float()
                obs_danger = torch.clamp(nbr_tok[:, 5] * 4.0, min=0.0) + nbr_tok[:, 11]
                not_chan = 1.0 - nbr_tok[:, 10]
                threat = p_b_atk * obs_danger * not_chan * in_range  # (m,)

                # Weight by A's own evolvable survival & pain-aversion genes
                surv_w = g_t[idx_n, 0] + torch.clamp(-g_t[idx_n, 5], min=0.0)
                tw = self.tom_weight * threat * surv_w  # (m,)

                # Interactive tactical adjustment on A's action logits:
                # Provoking/staying passive near an imminent stronger/killer attacker incurs risk;
                # moving away or dropping/giving a stone to divert reduces retaliation risk.
                a_log[idx_n, 1] -= tw * 0.4   # rest near imminent attacker
                a_log[idx_n, 2] -= tw * 0.35  # channeling Gong only when attacker is in range
                a_log[idx_n, 7] -= tw * 0.5   # melee into stronger attacker
                a_log[idx_n, 0] += tw * 0.5   # move/evade
                a_log[idx_n, 9] += tw * 0.35  # drop stone (diversion/ransom option)
                a_log[idx_n, 10] += tw * 0.35 # give stone (tribute option)

        h_new_np = h_new.cpu().numpy()
        self.h_priv[slots] = h_new_np
        return (a_log.cpu().numpy(), d_log.cpu().numpy(),
                s_log.cpu().numpy(), h_new_np[:, :8].copy())

    def learn_step(self, slots, ent_prev, mask_prev, h_prev, acts, dirs, dy,
                   ent_next, mask_next, h_next):
        """Push transitions to replay buffer and run periodic GPU mini-batch updates."""
        n = len(slots)
        if n == 0:
            return
        slots = np.asarray(slots, dtype=np.int64)
        acts = np.asarray(acts, dtype=np.int64)
        dirs = np.asarray(dirs, dtype=np.int64)

        # Push into ring buffer and update per-agent action curiosity error EMA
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
            self.act_counts[s_i, a_i] += 1.0
            self.act_err_ema[s_i, a_i] = 0.85 * self.act_err_ema[s_i, a_i] + 0.15 * float(min(2.0, err_cur[i]))
            p = self.buf_ptr
            self.buf_ent[p] = ent_prev[i]
            self.buf_mask[p] = mask_prev[i]
            self.buf_h[p] = h_prev[i]
            self.buf_g[p] = self.drives[slots[i]]
            self.buf_act[p] = acts[i]
            self.buf_dir[p] = dirs[i]
            self.buf_dy[p] = dy[i]
            self.buf_ent_n[p] = ent_next[i]
            self.buf_mask_n[p] = mask_next[i]
            self.buf_h_n[p] = h_next[i]
            self.buf_ptr = (p + 1) % self.buf_cap
            if self.buf_size < self.buf_cap:
                self.buf_size += 1

        self._step_counter += 1
        if self.buf_size < min(64, self.batch_size) or (self._step_counter % self.train_every != 0):
            return

        bs = min(self.batch_size, self.buf_size)
        # Stage 2.1: 50% uniform + 50% action-stratified sampling so rare high-leverage
        # actions (execute_buffer, execute_1, reproduce, give) never get drowned out.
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

        self.net.train()
        z, _ = self.net.encode(ent_b, mask_b, h_b)
        pred_act, pred_dir, gate, _env_dy = self.net.predict_wm(z)
        q_act, q_dir, _ = self.net.predict_q(z, g_b)

        b_idx = torch.arange(bs, device=self.device)
        p_act = pred_act[b_idx, act_b]  # (bs, N_OUTCOME)
        p_dir = pred_dir[b_idx, dir_b]  # (bs, N_OUTCOME)
        g_chosen = gate[b_idx, act_b]   # (bs, N_OUTCOME)

        loss_wm = F.mse_loss(p_act, dy_b) + 0.5 * F.mse_loss(p_dir, dy_b)
        # Soft target sparsity floor (>= 0.12) prevents long-horizon L1 gate collapse
        loss_l1 = self.causal_l1 * F.relu(g_chosen.mean() - 0.12)

        # Baldwin-effect TD target under each agent's own evolvable gene vector g_b
        with torch.no_grad():
            z_next, _ = self.net.encode(ent_n, mask_n, h_n)
            q_act_n, q_dir_n, _ = self.net.predict_q(z_next, g_b)
            r_b = (dy_b * g_b[:, :N_OUTCOME]).sum(dim=-1)
            td_target_act = r_b + self.td_gamma * q_act_n.max(dim=-1).values
            td_target_dir = r_b + self.td_gamma * q_dir_n.max(dim=-1).values

        loss_q = (F.smooth_l1_loss(q_act[b_idx, act_b], td_target_act)
                  + 0.5 * F.smooth_l1_loss(q_dir[b_idx, dir_b], td_target_dir))

        loss = loss_wm + loss_l1 + 0.5 * loss_q
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
        self.opt.step()

        self.last_mse = float(loss_wm.detach().cpu().item())
        self.last_gate_mean = float(g_chosen.detach().mean().cpu().item())
