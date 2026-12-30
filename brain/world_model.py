"""Lightweight GPU-accelerated World Model v2 brain with lifetime online learning.

Zero human moral priors, zero LLM, zero prescriptive drive bias:
  1. Action World Model M_act(s_t, a) -> predicted physical delta y_{t+1} - y_t (7 dims):
       [d_vit_ratio, d_mp_ratio, d_cult_prog, d_local_qi, d_stone_ratio, -hurt, hit_score]
     Trained ONLINE every tick (and with delayed credit on multi-tick channeling!)
     via supervised MSE on the real physical outcome.
  2. Directional World Model M_dir(s_t, d) -> predicted physical delta for each of the
     4 cardinal directions (N/E/S/W), enabling agents to learn directional qi gradients,
     fleeing from serial killers/higher realms, and aiming Mifa/melee at targets.
  3. Long-term Action-Value head Q(s_t, a) -> multi-step discounted utility trained ONLINE
     via 1-step Q-learning TD error using the agent's own evolvable drives.
  4. Online Encoder adaptation: W_enc/b_enc also receive small online updates so internal
     representations sharpen during the agent's lifetime.
  5. Zero-mean symmetric random biological drives `drives` (8 dims: 7 outcomes + curiosity),
     evolving strictly through natural selection with zero hardcoded morality.
"""
from __future__ import annotations

import numpy as np

from brain.net import N_ACTIONS

try:
    import torch as _torch
except Exception:
    _torch = None

N_OUTCOME = 8  # [vit, mp, cult, local_qi, stones, -hurt, hit_score, repro_ok]
N_DRIVES = 9   # 8 outcome weights + 1 curiosity/uncertainty weight


class WorldModelBank:
    """Struct-of-arrays World Model v2 + Q-head + Directional WM bank on GPU/CPU."""

    def __init__(self, in_dim, h1, k_sig, init_std=0.15, cap=64,
                 device="auto", wm_lr=0.05, td_gamma=0.92, hysteresis=0.0):
        self.in_dim = int(in_dim)
        self.h1 = int(h1)
        self.k_sig = int(k_sig)
        self.init_std = float(init_std)
        self.cap = max(int(cap), 16)
        self.wm_lr = float(wm_lr)
        self.td_gamma = float(td_gamma)
        self.hysteresis = float(hysteresis)
        self.n = 0
        self.free = []
        self.last_mse = 0.0

        if device == "auto":
            self.device = "cuda" if (_torch is not None and _torch.cuda.is_available()) else "cpu"
        else:
            self.device = str(device)
        self.use_torch = (_torch is not None and self.device.startswith("cuda"))
        self._gpu_dirty = True
        self._gpu_tensors = None

        self._sizes = (
            self.in_dim * self.h1 + self.h1 +
            self.h1 * (N_ACTIONS * N_OUTCOME) + (N_ACTIONS * N_OUTCOME) +
            self.h1 * N_ACTIONS + N_ACTIONS +
            self.h1 * (4 * N_OUTCOME) + (4 * N_OUTCOME) +
            self.h1 * self.k_sig + self.k_sig +
            self.h1 * 8 + 8 +
            N_DRIVES
        )
        self._alloc()

    def _alloc(self):
        c, i, h1, ks = self.cap, self.in_dim, self.h1, self.k_sig
        self.W_enc = np.zeros((c, i, h1), dtype=np.float32)
        self.b_enc = np.zeros((c, h1), dtype=np.float32)
        self.W_wm = np.zeros((c, h1, N_ACTIONS * N_OUTCOME), dtype=np.float32)
        self.b_wm = np.zeros((c, N_ACTIONS * N_OUTCOME), dtype=np.float32)
        self.W_q = np.zeros((c, h1, N_ACTIONS), dtype=np.float32)
        self.b_q = np.zeros((c, N_ACTIONS), dtype=np.float32)
        self.W_dwm = np.zeros((c, h1, 4 * N_OUTCOME), dtype=np.float32)
        self.b_dwm = np.zeros((c, 4 * N_OUTCOME), dtype=np.float32)
        self.W_sig = np.zeros((c, h1, ks), dtype=np.float32)
        self.b_sig = np.zeros((c, ks), dtype=np.float32)
        self.W_mem = np.zeros((c, h1, 8), dtype=np.float32)
        self.b_mem = np.zeros((c, 8), dtype=np.float32)
        self.drives = np.zeros((c, N_DRIVES), dtype=np.float32)
        self.last_act = np.full(c, -1, dtype=np.int64)
        self.act_err_ema = np.full((c, N_ACTIONS), 0.25, dtype=np.float32)

    def _param_names(self):
        return ("W_enc", "b_enc", "W_wm", "b_wm", "W_q", "b_q",
                "W_dwm", "b_dwm", "W_sig", "b_sig", "W_mem", "b_mem", "drives")

    def _grow(self, need):
        if need <= self.cap:
            return
        new_cap = max(need, int(self.cap * 1.5) + 16)
        old = self.cap
        self.cap = new_cap
        for name in self._param_names():
            arr = getattr(self, name)
            new = np.zeros((new_cap,) + arr.shape[1:], dtype=np.float32)
            new[:old] = arr
            setattr(self, name, new)
        new_la = np.full(new_cap, -1, dtype=np.int64)
        new_la[:old] = self.last_act
        self.last_act = new_la
        new_ema = np.full((new_cap, N_ACTIONS), 0.25, dtype=np.float32)
        new_ema[:old] = self.act_err_ema
        self.act_err_ema = new_ema
        self._gpu_dirty = True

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
        self.last_act[int(slot)] = -1
        self.act_err_ema[int(slot)] = 0.25
        self.free.append(int(slot))

    def new_random(self, rng):
        s = self._take()
        sd = self.init_std
        for name in self._param_names():
            if name == "drives":
                continue
            arr = getattr(self, name)
            arr[s] = rng.normal(0, sd, arr[s].shape)
        # Symmetric random strategic drives; only cellular HP homeostasis & curiosity non-negative
        dr = np.clip(rng.normal(0.0, 0.6, N_DRIVES), -1.5, 1.5).astype(np.float32)
        dr[0] = float(abs(dr[0])) + 0.1      # vit survival homeostasis >= 0.1
        dr[N_OUTCOME] = float(abs(dr[N_OUTCOME])) * 0.5   # curiosity >= 0
        self.drives[s] = dr
        self.last_act[s] = -1
        self.act_err_ema[s] = 0.25
        self._gpu_dirty = True
        return s

    def clone_mutated(self, src, rng, p, sigma):
        s = self._take()
        for name in self._param_names():
            arr = getattr(self, name)
            arr[s] = arr[src]
        self.mutate_inplace(s, rng, p, sigma)
        self.last_act[s] = -1
        self.act_err_ema[s] = 0.25
        self._gpu_dirty = True
        return s

    def mutate_inplace(self, s, rng, p, sigma):
        for name in self._param_names():
            arr = getattr(self, name)
            a = arr[s]
            mask = rng.random(a.shape) < p
            a += mask * rng.normal(0, sigma, a.shape)
            if name == "drives":
                np.clip(a, -2.5, 3.5, out=a)
                a[0] = max(0.05, float(a[0]))
                a[N_OUTCOME] = max(0.0, float(a[N_OUTCOME]))
            else:
                np.clip(a, -6.0, 6.0, out=a)
        self._gpu_dirty = True

    def copy_from(self, dst, src):
        for name in self._param_names():
            arr = getattr(self, name)
            arr[dst] = arr[src]
        self.last_act[dst] = -1
        self.act_err_ema[dst] = 0.25
        self._gpu_dirty = True

    def export(self, s):
        return {name: getattr(self, name)[s].copy() for name in self._param_names()}

    def import_(self, s, d):
        for name in self._param_names():
            if name in d and getattr(self, name)[s].shape == np.asarray(d[name]).shape:
                getattr(self, name)[s] = d[name]
        self.last_act[s] = -1
        self.act_err_ema[s] = 0.25
        self._gpu_dirty = True

    def count_params(self):
        return self._sizes

    # ------------------------------------------------------------ GPU sync
    def _sync_gpu(self):
        if not self._gpu_dirty and self._gpu_tensors is not None:
            return
        dev = _torch.device(self.device)
        n = max(self.n, 1)
        self._gpu_tensors = {
            name: _torch.from_numpy(getattr(self, name)[:n]).to(dev, non_blocking=False)
            for name in self._param_names()
        }
        self._gpu_dirty = False

    def _pull_gpu_to_cpu(self, slots_np):
        if not self.use_torch or self._gpu_tensors is None or len(slots_np) == 0:
            return
        idx = _torch.as_tensor(slots_np, dtype=_torch.long, device=_torch.device(self.device))
        for name in ("W_enc", "b_enc", "W_wm", "b_wm", "W_q", "b_q", "W_dwm", "b_dwm"):
            getattr(self, name)[slots_np] = self._gpu_tensors[name][idx].detach().cpu().numpy()

    # ------------------------------------------------------------ forward
    def forward(self, slots, X):
        """Plan action & direction utilities via World Model + Q-head + curiosity.

        Returns (a_logits, d_logits, s_logits, mem) matching GenomeBank API.
        """
        n = len(slots)
        if n == 0:
            z = np.zeros((0, 1), dtype=np.float32)
            return z, z, z, z

        if self.use_torch:
            self._sync_gpu()
            dev = _torch.device(self.device)
            T = self._gpu_tensors
            with _torch.no_grad():
                idx = _torch.as_tensor(slots, dtype=_torch.long, device=dev)
                xg = _torch.as_tensor(X, dtype=_torch.float32, device=dev)
                h = _torch.tanh(_torch.bmm(xg.unsqueeze(1), T["W_enc"][idx]).squeeze(1) + T["b_enc"][idx])
                wm_raw = _torch.bmm(h.unsqueeze(1), T["W_wm"][idx]).squeeze(1) + T["b_wm"][idx]
                pred_dy = wm_raw.view(n, N_ACTIONS, N_OUTCOME)
                q_val = _torch.bmm(h.unsqueeze(1), T["W_q"][idx]).squeeze(1) + T["b_q"][idx]
                dwm_raw = _torch.bmm(h.unsqueeze(1), T["W_dwm"][idx]).squeeze(1) + T["b_dwm"][idx]
                pred_ddy = dwm_raw.view(n, 4, N_OUTCOME)
                s_log = _torch.bmm(h.unsqueeze(1), T["W_sig"][idx]).squeeze(1) + T["b_sig"][idx]
                mem = _torch.tanh(_torch.bmm(h.unsqueeze(1), T["W_mem"][idx]).squeeze(1) + T["b_mem"][idx])
                dr = T["drives"][idx]  # (n, 8)

                # Immediate WM predicted homeostatic return + multi-step Q value
                imm_u = (pred_dy * dr[:, :N_OUTCOME].unsqueeze(1)).sum(dim=2)
                a_util = 0.5 * imm_u + 0.5 * q_val
                d_util = (pred_ddy * dr[:, :N_OUTCOME].unsqueeze(1)).sum(dim=2)

                a_logits = a_util.cpu().numpy()
                d_logits = d_util.cpu().numpy()
                s_logits = s_log.cpu().numpy()
                mem_np = mem.cpu().numpy()
                dr_cur = dr[:, N_OUTCOME].cpu().numpy()
        else:
            W_enc = self.W_enc[slots]; b_enc = self.b_enc[slots]
            W_wm = self.W_wm[slots]; b_wm = self.b_wm[slots]
            W_q = self.W_q[slots]; b_q = self.b_q[slots]
            W_dwm = self.W_dwm[slots]; b_dwm = self.b_dwm[slots]
            W_sig = self.W_sig[slots]; b_sig = self.b_sig[slots]
            W_mem = self.W_mem[slots]; b_mem = self.b_mem[slots]
            dr = self.drives[slots]

            h = np.tanh(np.einsum("ni,nij->nj", X, W_enc) + b_enc)
            pred_dy = (np.einsum("nj,njk->nk", h, W_wm) + b_wm).reshape(n, N_ACTIONS, N_OUTCOME)
            q_val = np.einsum("nj,njk->nk", h, W_q) + b_q
            pred_ddy = (np.einsum("nj,njk->nk", h, W_dwm) + b_dwm).reshape(n, 4, N_OUTCOME)
            s_logits = np.einsum("nj,njk->nk", h, W_sig) + b_sig
            mem_np = np.tanh(np.einsum("nj,njk->nk", h, W_mem) + b_mem)

            imm_u = (pred_dy * dr[:, None, :N_OUTCOME]).sum(axis=2)
            a_logits = 0.5 * imm_u + 0.5 * q_val
            d_logits = (pred_ddy * dr[:, None, :N_OUTCOME]).sum(axis=2)
            dr_cur = dr[:, N_OUTCOME]

        # Curiosity / epistemic uncertainty bonus driven by evolved curiosity weight
        a_logits += (np.clip(dr_cur, 0.0, 2.0)[:, None]) * 0.25 * self.act_err_ema[slots]

        if self.hysteresis > 0.0:
            la = self.last_act[slots]
            valid = (la >= 0) & (la < N_ACTIONS)
            if valid.any():
                rows = np.nonzero(valid)[0]
                a_logits[rows, la[rows]] += self.hysteresis
        return a_logits, d_logits, s_logits, mem_np

    # ------------------------------------------------- lifetime online learning
    def learn_step(self, slots, X_prev, acts, dirs, real_dy, X_next):
        """Online physical causality learning:
        1) Action WM MSE update on (acts, real_dy);
        2) Directional WM MSE update on (dirs, real_dy);
        3) Long-term Q(s, a) 1-step TD update using agent's own evolved drives;
        4) Lightweight online encoder update from WM + TD gradients.
        """
        n = len(slots)
        if n == 0 or self.wm_lr <= 0.0:
            return
        self.last_act[slots] = acts
        lr = self.wm_lr
        gamma = self.td_gamma

        if self.use_torch:
            self._sync_gpu()
            dev = _torch.device(self.device)
            T = self._gpu_tensors
            with _torch.no_grad():
                idx = _torch.as_tensor(slots, dtype=_torch.long, device=dev)
                xp = _torch.as_tensor(X_prev, dtype=_torch.float32, device=dev)
                xn = _torch.as_tensor(X_next, dtype=_torch.float32, device=dev)
                act_t = _torch.as_tensor(acts, dtype=_torch.long, device=dev)
                dir_t = _torch.as_tensor(dirs, dtype=_torch.long, device=dev)
                dy_t = _torch.as_tensor(real_dy, dtype=_torch.float32, device=dev)
                ar = _torch.arange(n, device=dev)

                h = _torch.tanh(_torch.bmm(xp.unsqueeze(1), T["W_enc"][idx]).squeeze(1) + T["b_enc"][idx])
                hn = _torch.tanh(_torch.bmm(xn.unsqueeze(1), T["W_enc"][idx]).squeeze(1) + T["b_enc"][idx])

                # 1) Action WM supervised MSE
                pred_all = (_torch.bmm(h.unsqueeze(1), T["W_wm"][idx]).squeeze(1) + T["b_wm"][idx]).view(n, N_ACTIONS, N_OUTCOME)
                pred_a = pred_all[ar, act_t]
                err_a = _torch.clamp(pred_a - dy_t, -2.0, 2.0)
                mse_per = (err_a ** 2).mean(dim=1)
                self.last_mse = float(mse_per.mean().item())

                g_wm = _torch.zeros((n, N_ACTIONS, N_OUTCOME), dtype=_torch.float32, device=dev)
                g_wm[ar, act_t] = err_a
                g_wm_flat = g_wm.view(n, N_ACTIONS * N_OUTCOME)

                # Backprop error to h before weight update
                dh_wm = _torch.bmm(T["W_wm"][idx], g_wm_flat.unsqueeze(2)).squeeze(2)

                T["W_wm"][idx] = _torch.clamp(T["W_wm"][idx] - lr * _torch.bmm(h.unsqueeze(2), g_wm_flat.unsqueeze(1)), -6.0, 6.0)
                T["b_wm"][idx] = _torch.clamp(T["b_wm"][idx] - lr * g_wm_flat, -6.0, 6.0)

                # 2) Directional WM supervised MSE
                pred_dall = (_torch.bmm(h.unsqueeze(1), T["W_dwm"][idx]).squeeze(1) + T["b_dwm"][idx]).view(n, 4, N_OUTCOME)
                pred_d = pred_dall[ar, dir_t]
                err_d = _torch.clamp(pred_d - dy_t, -2.0, 2.0)
                g_dwm = _torch.zeros((n, 4, N_OUTCOME), dtype=_torch.float32, device=dev)
                g_dwm[ar, dir_t] = err_d
                g_dwm_flat = g_dwm.view(n, 4 * N_OUTCOME)
                T["W_dwm"][idx] = _torch.clamp(T["W_dwm"][idx] - lr * _torch.bmm(h.unsqueeze(2), g_dwm_flat.unsqueeze(1)), -6.0, 6.0)
                T["b_dwm"][idx] = _torch.clamp(T["b_dwm"][idx] - lr * g_dwm_flat, -6.0, 6.0)

                # 3) Long-term Q(s, a) TD(0) update using agent's own evolved drives
                dr = T["drives"][idx]
                r_homeo = (dy_t * dr[:, :N_OUTCOME]).sum(dim=1)
                q_prev = _torch.bmm(h.unsqueeze(1), T["W_q"][idx]).squeeze(1) + T["b_q"][idx]
                q_next = _torch.bmm(hn.unsqueeze(1), T["W_q"][idx]).squeeze(1) + T["b_q"][idx]
                td_err = _torch.clamp(r_homeo + gamma * q_next.max(dim=1).values - q_prev[ar, act_t], -2.0, 2.0)
                g_q = _torch.zeros((n, N_ACTIONS), dtype=_torch.float32, device=dev)
                g_q[ar, act_t] = -td_err
                T["W_q"][idx] = _torch.clamp(T["W_q"][idx] - (lr * 0.6) * _torch.bmm(h.unsqueeze(2), g_q.unsqueeze(1)), -6.0, 6.0)
                T["b_q"][idx] = _torch.clamp(T["b_q"][idx] - (lr * 0.6) * g_q, -6.0, 6.0)

                # 4) Gentle online encoder refinement
                dh = _torch.clamp(dh_wm * (1.0 - h * h), -1.0, 1.0)
                T["W_enc"][idx] = _torch.clamp(T["W_enc"][idx] - (lr * 0.2) * _torch.bmm(xp.unsqueeze(2), dh.unsqueeze(1)), -6.0, 6.0)
                T["b_enc"][idx] = _torch.clamp(T["b_enc"][idx] - (lr * 0.2) * dh, -6.0, 6.0)

                mse_np = mse_per.cpu().numpy()
            self._pull_gpu_to_cpu(slots)
        else:
            W_enc = self.W_enc[slots]; b_enc = self.b_enc[slots]
            h = np.tanh(np.einsum("ni,nij->nj", X_prev, W_enc) + b_enc)
            hn = np.tanh(np.einsum("ni,nij->nj", X_next, W_enc) + b_enc)
            ar = np.arange(n)

            pred_all = (np.einsum("nj,njk->nk", h, self.W_wm[slots]) + self.b_wm[slots]).reshape(n, N_ACTIONS, N_OUTCOME)
            err_a = np.clip(pred_all[ar, acts] - real_dy, -2.0, 2.0)
            mse_np = (err_a ** 2).mean(axis=1)
            self.last_mse = float(mse_np.mean())

            g_wm = np.zeros((n, N_ACTIONS, N_OUTCOME), dtype=np.float32)
            g_wm[ar, acts] = err_a
            g_wm_flat = g_wm.reshape(n, N_ACTIONS * N_OUTCOME)
            dh_wm = np.einsum("njk,nk->nj", self.W_wm[slots], g_wm_flat)
            self.W_wm[slots] = np.clip(self.W_wm[slots] - lr * (h[:, :, None] * g_wm_flat[:, None, :]), -6.0, 6.0)
            self.b_wm[slots] = np.clip(self.b_wm[slots] - lr * g_wm_flat, -6.0, 6.0)

            pred_dall = (np.einsum("nj,njk->nk", h, self.W_dwm[slots]) + self.b_dwm[slots]).reshape(n, 4, N_OUTCOME)
            err_d = np.clip(pred_dall[ar, dirs] - real_dy, -2.0, 2.0)
            g_dwm = np.zeros((n, 4, N_OUTCOME), dtype=np.float32)
            g_dwm[ar, dirs] = err_d
            g_dwm_flat = g_dwm.reshape(n, 4 * N_OUTCOME)
            self.W_dwm[slots] = np.clip(self.W_dwm[slots] - lr * (h[:, :, None] * g_dwm_flat[:, None, :]), -6.0, 6.0)
            self.b_dwm[slots] = np.clip(self.b_dwm[slots] - lr * g_dwm_flat, -6.0, 6.0)

            dr = self.drives[slots]
            r_homeo = (real_dy * dr[:, :N_OUTCOME]).sum(axis=1)
            q_prev = np.einsum("nj,njk->nk", h, self.W_q[slots]) + self.b_q[slots]
            q_next = np.einsum("nj,njk->nk", hn, self.W_q[slots]) + self.b_q[slots]
            td_err = np.clip(r_homeo + gamma * q_next.max(axis=1) - q_prev[ar, acts], -2.0, 2.0)
            g_q = np.zeros((n, N_ACTIONS), dtype=np.float32)
            g_q[ar, acts] = -td_err
            self.W_q[slots] = np.clip(self.W_q[slots] - (lr * 0.6) * (h[:, :, None] * g_q[:, None, :]), -6.0, 6.0)
            self.b_q[slots] = np.clip(self.b_q[slots] - (lr * 0.6) * g_q, -6.0, 6.0)

            dh = np.clip(dh_wm * (1.0 - h * h), -1.0, 1.0)
            self.W_enc[slots] = np.clip(self.W_enc[slots] - (lr * 0.2) * (X_prev[:, :, None] * dh[:, None, :]), -6.0, 6.0)
            self.b_enc[slots] = np.clip(self.b_enc[slots] - (lr * 0.2) * dh, -6.0, 6.0)

        # Update per-action epistemic prediction error EMA (for curiosity drive)
        self.act_err_ema[slots, acts] = 0.85 * self.act_err_ema[slots, acts] + 0.15 * np.sqrt(mse_np + 1e-6)
