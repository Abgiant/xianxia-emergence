"""Per-agent tiny MLP with a shared batched forward pass (spec SSE 7.1).

Topology: in_dim -> h1 (tanh) -> h2 (tanh) -> heads
  * action  (15, softmax)
  * direction (4, softmax)
  * signal  (K+1, softmax)
  * memory  (8, tanh)

Parameter cap enforced at init: total params must be <= brain.param_cap (4000).
"""
from __future__ import annotations

import numpy as np

try:
    import torch as _torch
except Exception:
    _torch = None

ACTION_NAMES = [
    "move", "rest", "execute_1", "execute_2", "execute_3", "execute_explore",
    "execute_buffer", "attack_melee", "pickup", "drop", "give", "consume",
    "compress", "reproduce", "teach",
]
N_ACTIONS = len(ACTION_NAMES)
DIR_NAMES = ["N", "E", "S", "W"]           # dy, dx
DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def sample_rows(probs, rng):
    """Row-wise categorical sampling from a (n, k) probability matrix.

    Vectorised: idx = #{cumulative mass strictly below u}.  A python loop over rows
    was ~15% of the whole tick at M3 population sizes.
    """
    n, k = probs.shape
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    u = rng.random(n)
    c = np.cumsum(probs, axis=1)
    idx = (c < u[:, None]).sum(axis=1)
    return np.minimum(idx, k - 1).astype(np.int64)


class GenomeBank:
    """Struct-of-arrays genome storage with slot reuse.

    All genomes share one topology; per-agent parameters live in padded arrays.
    """

    def __init__(self, in_dim, h1, h2, k_sig, param_cap=4000, init_std=0.2, cap=64,
                 device="auto"):
        self.in_dim = int(in_dim)
        self.h1 = int(h1)
        self.h2 = int(h2)
        self.k_sig = int(k_sig)
        self.n_out = N_ACTIONS + 4 + self.k_sig + 8
        self.param_cap = int(param_cap)
        self._sizes = (self.in_dim * self.h1 + self.h1 +
                       self.h1 * self.h2 + self.h2 +
                       self.h2 * self.n_out + self.n_out)
        if self._sizes > self.param_cap:
            raise ValueError(
                f"network has {self._sizes} params > cap {self.param_cap}. "
                f"Reduce hidden sizes or K.")
        self.init_std = float(init_std)
        self.cap = max(int(cap), 16)
        self.n = 0          # high-water mark of allocated slots
        self.free = []      # recycled slot ids (a dead body's brain is garbage)
        if device == "auto":
            self.device = "cuda" if (_torch is not None and _torch.cuda.is_available()) else "cpu"
        else:
            self.device = str(device)
        self.use_torch = (_torch is not None and self.device.startswith("cuda"))
        self._gpu_dirty = True
        self._gpu_tensors = None
        self._alloc()

    def _alloc(self):
        c, i, h1, h2, o = self.cap, self.in_dim, self.h1, self.h2, self.n_out
        self.W1 = np.zeros((c, i, h1), dtype=np.float32)
        self.b1 = np.zeros((c, h1), dtype=np.float32)
        self.W2 = np.zeros((c, h1, h2), dtype=np.float32)
        self.b2 = np.zeros((c, h2), dtype=np.float32)
        self.Wo = np.zeros((c, h2, o), dtype=np.float32)
        self.bo = np.zeros((c, o), dtype=np.float32)

    def _grow(self, need):
        if need <= self.cap:
            return
        new_cap = max(need, int(self.cap * 1.5) + 16)
        old = self.cap
        self.cap = new_cap
        for name in ("W1", "b1", "W2", "b2", "Wo", "bo"):
            arr = getattr(self, name)
            new = np.zeros((new_cap,) + arr.shape[1:], dtype=np.float32)
            new[:old] = arr
            setattr(self, name, new)
        self._gpu_dirty = True

    # --------------------------------------------------------------- alloc/mut
    def _take(self):
        """Reuse a recycled slot if possible (keeps the bank at population size)."""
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
        sd = self.init_std
        self.W1[s] = rng.normal(0, sd, self.W1[s].shape)
        self.b1[s] = rng.normal(0, sd, self.b1[s].shape)
        self.W2[s] = rng.normal(0, sd, self.W2[s].shape)
        self.b2[s] = rng.normal(0, sd, self.b2[s].shape)
        self.Wo[s] = rng.normal(0, sd, self.Wo[s].shape)
        self.bo[s] = rng.normal(0, sd, self.bo[s].shape)
        self._gpu_dirty = True
        return s

    def clone_mutated(self, src, rng, p, sigma):
        s = self._take()
        self.W1[s] = self.W1[src]
        self.b1[s] = self.b1[src]
        self.W2[s] = self.W2[src]
        self.b2[s] = self.b2[src]
        self.Wo[s] = self.Wo[src]
        self.bo[s] = self.bo[src]
        self.mutate_inplace(s, rng, p, sigma)
        self._gpu_dirty = True
        return s

    def mutate_inplace(self, s, rng, p, sigma):
        for arr in (self.W1, self.b1, self.W2, self.b2, self.Wo, self.bo):
            a = arr[s]
            mask = rng.random(a.shape) < p
            a += mask * rng.normal(0, sigma, a.shape)
            # keep params finite & bounded (physical safety, documented)
            np.clip(a, -8.0, 8.0, out=a)
        self._gpu_dirty = True

    def copy_from(self, dst, src):
        self.W1[dst] = self.W1[src]
        self.b1[dst] = self.b1[src]
        self.W2[dst] = self.W2[src]
        self.b2[dst] = self.b2[src]
        self.Wo[dst] = self.Wo[src]
        self.bo[dst] = self.bo[src]
        self._gpu_dirty = True

    def export(self, s):
        return {"W1": self.W1[s].copy(), "b1": self.b1[s].copy(),
                "W2": self.W2[s].copy(), "b2": self.b2[s].copy(),
                "Wo": self.Wo[s].copy(), "bo": self.bo[s].copy()}

    def import_(self, s, d):
        self.W1[s] = d["W1"]
        self.b1[s] = d["b1"]
        self.W2[s] = d["W2"]
        self.b2[s] = d["b2"]
        self.Wo[s] = d["Wo"]
        self.bo[s] = d["bo"]
        self._gpu_dirty = True

    # ---------------------------------------------------------------- forward
    def _sync_gpu(self):
        if not self._gpu_dirty and self._gpu_tensors is not None:
            return
        dev = _torch.device(self.device)
        n = max(self.n, 1)
        self._gpu_tensors = (
            _torch.from_numpy(self.W1[:n]).to(dev, non_blocking=False),
            _torch.from_numpy(self.b1[:n]).to(dev, non_blocking=False),
            _torch.from_numpy(self.W2[:n]).to(dev, non_blocking=False),
            _torch.from_numpy(self.b2[:n]).to(dev, non_blocking=False),
            _torch.from_numpy(self.Wo[:n]).to(dev, non_blocking=False),
            _torch.from_numpy(self.bo[:n]).to(dev, non_blocking=False),
        )
        self._gpu_dirty = False

    def forward(self, slots, X):
        """slots: (n,) int array of bank indices; X: (n, in_dim) float32."""
        if self.use_torch and len(slots) > 0:
            self._sync_gpu()
            dev = _torch.device(self.device)
            W1g, b1g, W2g, b2g, Wog, bog = self._gpu_tensors
            with _torch.no_grad():
                idx = _torch.as_tensor(slots, dtype=_torch.long, device=dev)
                xg = _torch.as_tensor(X, dtype=_torch.float32, device=dev)
                h1 = _torch.tanh(_torch.bmm(xg.unsqueeze(1), W1g[idx]).squeeze(1) + b1g[idx])
                h2 = _torch.tanh(_torch.bmm(h1.unsqueeze(1), W2g[idx]).squeeze(1) + b2g[idx])
                out = (_torch.bmm(h2.unsqueeze(1), Wog[idx]).squeeze(1) + bog[idx]).cpu().numpy()
        else:
            W1 = self.W1[slots]
            b1 = self.b1[slots]
            W2 = self.W2[slots]
            b2 = self.b2[slots]
            Wo = self.Wo[slots]
            bo = self.bo[slots]
            h1 = np.tanh(np.einsum("ni,nij->nj", X, W1) + b1)
            h2 = np.tanh(np.einsum("nj,njk->nk", h1, W2) + b2)
            out = np.einsum("nj,njk->nk", h2, Wo) + bo
        na = N_ACTIONS
        a_logits = out[:, :na]
        d_logits = out[:, na:na + 4]
        s_logits = out[:, na + 4:na + 4 + self.k_sig]
        mem = np.tanh(out[:, na + 4 + self.k_sig:])
        return a_logits, d_logits, s_logits, mem

    def count_params(self):
        return self._sizes
