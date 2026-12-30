"""Meridian graph generation (spec SSE 5.1).

One graph per world, generated from the global seed and stored in the checkpoint
so resume reproduces identical physiology.

Constraints enforced by construction + rejection:
  * N=12 acupoints, directed edges, each node out-degree in [2,4]
  * strongly connected
  * contains simple cycles of exactly 3, 5, 7 and 9 edges
  * for every breakthrough length L, there is a *valid* simple closed cycle
    with >= L edges (SSE 5.2 validity: every edge exists, no dead node entered,
    no three consecutive same-polarity nodes, no interior repetition)
  * at least one *valid* open path with >= 3 edges (so 秘法 can be stumbled upon)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

YIN, YANG = 0, 1


def cycle_valid(seq, rho, dead, pol):
    """Check a closed sequence against SSE 5.2 structural conditions.

    seq: tuple of nodes, seq[0] == seq[-1]. Returns True iff the circulation
    would run to completion with no structural interruption.
    """
    n = len(seq) - 1
    if n < 1:
        return False
    if len(seq) > 12:  # SSE 5.2 (f)
        return False
    # a) all edges exist
    for i in range(n):
        if not np.isfinite(rho[seq[i], seq[i + 1]]):
            return False
    # b) dead node *entered* (starting node is not "entered"; see DECISIONS)
    for i in range(1, len(seq)):
        if dead[seq[i]]:
            return False
    # c) no 3 consecutive same polarity (windows over the walked list)
    for i in range(len(seq) - 2):
        if pol[seq[i]] == pol[seq[i + 1]] == pol[seq[i + 2]]:
            return False
    # d) no interior repetition (closing repeat allowed)
    inner = seq[1:-1]
    if len(set(inner)) != len(inner):
        return False
    # first node may appear as the closing only
    if seq[0] in inner:
        return False
    return True


def open_path_valid(seq, rho, dead, pol):
    """Same structural checks for an open sequence (no closing edge)."""
    n = len(seq) - 1
    if n < 1:
        return False
    if len(seq) > 12:
        return False
    for i in range(n):
        if not np.isfinite(rho[seq[i], seq[i + 1]]):
            return False
    for i in range(1, len(seq)):
        if dead[seq[i]]:
            return False
    for i in range(len(seq) - 2):
        if pol[seq[i]] == pol[seq[i + 1]] == pol[seq[i + 2]]:
            return False
    if len(set(seq)) != len(seq):
        return False
    return True


def seq_interruption(seq, rho, dead, pol, max_len=12):
    """Return (ok, interrupted_at_step). Replays SSE 5.2 a-f only (no runtime costs).

    Used by analysis and the M1a谱系 validator. Engine has an equivalent fast path.
    """
    if len(seq) < 2:
        return True, -1
    if len(seq) > max_len:
        return False, len(seq) - 1
    visited = [seq[0]]
    for i in range(1, len(seq)):
        cur, nxt = seq[i - 1], seq[i]
        if not np.isfinite(rho[cur, nxt]):
            return False, i  # a
        if dead[nxt]:
            return False, i  # b
        visited.append(nxt)
        if len(visited) >= 3 and pol[visited[-3]] == pol[visited[-2]] == pol[visited[-1]]:
            return False, i  # c
        if nxt in visited[:-1] and not (i == len(seq) - 1 and nxt == seq[0]):
            return False, i  # d
    return True, -1


@dataclass
class Meridian:
    n_nodes: int
    rho: np.ndarray          # (N,N) resistance, inf where no edge
    w: np.ndarray            # (N,) resonance weight
    polarity: np.ndarray     # (N,) 0=yin 1=yang
    dead: np.ndarray         # (N,) bool, exactly one True
    rho_range: tuple = (0.5, 2.0)
    w_range: tuple = (0.5, 2.0)
    meta: dict = field(default_factory=dict)

    # ---- helpers ----
    def has_edge(self, a, b):
        return bool(np.isfinite(self.rho[a, b]))

    def sprays_radius(self, last_node):
        """R = clamp(round((1.5 - w_last)*2), 0, 2) implemented as the spec's bins."""
        wl = self.w[last_node]
        if wl >= 1.5:
            return 0
        if wl >= 0.8:
            return 1
        return 2

    def to_dict(self):
        rho = np.where(np.isfinite(self.rho), self.rho, -1.0)
        return {
            "n_nodes": self.n_nodes,
            "rho": rho.tolist(),
            "w": self.w.tolist(),
            "polarity": self.polarity.tolist(),
            "dead": self.dead.astype(int).tolist(),
        }

    @classmethod
    def from_dict(cls, d):
        rho = np.asarray(d["rho"], dtype=np.float64)
        rho[rho < 0] = np.inf
        return cls(
            n_nodes=int(d["n_nodes"]),
            rho=rho,
            w=np.asarray(d["w"], dtype=np.float64),
            polarity=np.asarray(d["polarity"], dtype=np.int64),
            dead=np.asarray(d["dead"], dtype=bool),
        )


def _is_strongly_connected(adj):
    n = adj.shape[0]

    def reach(start, M):
        seen = {start}
        stack = [start]
        while stack:
            u = stack.pop()
            for v in np.nonzero(M[u])[0]:
                if int(v) not in seen:
                    seen.add(int(v))
                    stack.append(int(v))
        return seen

    return len(reach(0, adj)) == n and len(reach(0, adj.T)) == n


def _simple_cycles_of_len(adj, k, limit=20000):
    """All simple directed cycles with k distinct nodes, as tuples (n0..n0)."""
    n = adj.shape[0]
    out = [[] for _ in range(n)]
    for i in range(n):
        out[i] = [int(j) for j in np.nonzero(adj[i])[0]]
    found = []
    count = 0

    def dfs(start, cur, path, visited):
        nonlocal count
        if count >= limit:
            return
        for nxt in out[cur]:
            if nxt == start and len(path) == k:
                found.append(tuple(path + [start]))
                count += 1
                if count >= limit:
                    return
            elif nxt not in visited and nxt > start and len(path) < k:
                # nxt > start prunes rotations (canonical start = min node)
                visited.add(nxt)
                path.append(nxt)
                dfs(start, nxt, path, visited)
                path.pop()
                visited.remove(nxt)

    for s in range(n):
        dfs(s, s, [s], {s})
        if count >= limit:
            break
    return found


def _gen_edges(rng, n=12):
    # Hamiltonian ring guarantees strong connectivity
    adj = np.zeros((n, n), dtype=bool)
    for i in range(n):
        adj[i, (i + 1) % n] = True
    target = rng.integers(2, 5, size=n)  # desired out-degree 2..4
    target[target < 2] = 2
    for i in range(n):
        while adj[i].sum() < target[i]:
            cand = [j for j in range(n) if j != i and not adj[i, j]]
            if not cand:
                break
            j = int(rng.choice(cand))
            # keep total strong connectivity trivially true (ring is intact)
            adj[i, j] = True
    # trim any node above 4 (ring cycle of 12 is fine; extra edges may exceed)
    for i in range(n):
        while adj[i].sum() > 4:
            js = [j for j in np.nonzero(adj[i])[0]]
            # never remove the ring successor edge if it would break the ring
            ring_next = (i + 1) % n
            removable = [j for j in js if j != ring_next]
            if not removable:
                break
            adj[i, int(rng.choice(removable))] = False
    return adj


def r_class_of(w_end):
    """SSE 5.2B radius class from the terminal node's resonance weight."""
    return int(min(2, max(0, round((1.5 - float(w_end)) * 2))))


def generate(rng, n=12, rho_range=(0.5, 2.0), w_range=(0.5, 2.0),
             need_cycles=(3, 5, 7, 9), need_open_steps=3, max_tries=4000):
    """Rejection-sample a graph satisfying all SSE 5.1 constraints."""
    for _ in range(max_tries):
        adj = _gen_edges(rng, n)
        if not _is_strongly_connected(adj):
            continue
        rho = np.where(adj, rng.uniform(*rho_range, size=(n, n)), np.inf)
        w = rng.uniform(*w_range, size=n)
        pol = rng.integers(0, 2, size=n)
        dead = np.zeros(n, dtype=bool)
        dead[int(rng.integers(0, n))] = True

        # D-015: every spray radius class must be reachable, otherwise M1b(b)
        # ("R = 0/1/2 users coexist") is impossible by construction.
        # R = clamp(round((1.5 - w_end) * 2), 0, 2)  ->  need w >= 1.5, 0.8..1.5, < 0.8
        clim = np.array([r_class_of(float(x)) for x in w])
        if set(clim.tolist()) != {0, 1, 2}:
            continue

        # D-015: each R class needs a valid open path (>=3 steps) ENDING on it
        reach = {}
        for c in (0, 1, 2):
            got = None
            for nd in np.nonzero(clim == c)[0]:
                got = _find_open_path_ending(adj, rho, dead, pol, int(nd), 3)
                if got is not None:
                    break
            if got is None:
                break
            reach[c] = list(map(int, got))
        if len(reach) != 3:
            continue

        ok = True
        cycles_found = {}
        for k in need_cycles:
            cyc = _simple_cycles_of_len(adj, k)
            valid = [c for c in cyc if cycle_valid(c, rho, dead, pol)]
            if not valid:
                ok = False
                break
            cycles_found[k] = valid[0]
        if not ok:
            continue
        # at least one valid open path with >= need_open_steps edges
        open_ok = _find_open_path(adj, rho, dead, pol, need_open_steps)
        if open_ok is None:
            continue
        return Meridian(
            n_nodes=n, rho=rho, w=w, polarity=pol, dead=dead,
            rho_range=rho_range, w_range=w_range,
            meta={
                "witness_cycles": {int(k): list(map(int, v)) for k, v in cycles_found.items()},
                "witness_open": list(map(int, open_ok)),
                "witness_r_classes": {int(c): [int(i) for i in np.nonzero(clim == c)[0]]
                                      for c in (0, 1, 2)},
                "witness_r_paths": {int(c): v for c, v in reach.items()},
            },
        )
    raise RuntimeError("meridian generation failed after %d tries" % max_tries)


def _find_open_path_ending(adj, rho, dead, pol, end_node, min_steps=3, max_len=12):
    """DFS for a valid simple open path with >= min_steps edges that ENDS at end_node.

    Used by the D-015 reachability constraint: every spray-radius class must have at
    least one strollable open path terminating on a node of that class, otherwise
    "R = 0/1/2 users coexist" (M1b-b) is unreachable physics rather than an outcome.
    """
    n = adj.shape[0]
    out = [[int(j) for j in np.nonzero(adj[i])[0]] for i in range(n)]
    best = [None]

    def dfs(cur, path, visited):
        if best[0] is not None:
            return
        if cur == end_node and len(path) - 1 >= min_steps and open_path_valid(
                tuple(path), rho, dead, pol):
            best[0] = tuple(path)
            return
        if len(path) >= max_len or cur == end_node:
            return
        for nxt in out[cur]:
            if nxt in visited or dead[nxt]:
                continue
            if len(path) >= 2 and pol[path[-2]] == pol[path[-1]] == pol[nxt]:
                continue
            visited.add(nxt)
            path.append(nxt)
            dfs(nxt, path, visited)
            path.pop()
            visited.discard(nxt)

    for start in range(n):
        if dead[start]:
            continue
        if start == end_node and min_steps > 0:
            continue
        dfs(start, [start], {start})
        if best[0] is not None:
            break
    return best[0]


def _find_open_path(adj, rho, dead, pol, min_steps):
    """DFS for a valid simple open path with >= min_steps edges."""
    n = adj.shape[0]
    out = [[int(j) for j in np.nonzero(adj[i])[0]] for i in range(n)]
    best = [None]

    def dfs(cur, path, visited):
        if best[0] is not None:
            return
        if len(path) - 1 >= min_steps and open_path_valid(tuple(path), rho, dead, pol):
            best[0] = tuple(path)
            return
        if len(path) >= 12:
            return
        for nxt in out[cur]:
            if nxt in visited:
                continue
            if dead[nxt]:
                continue
            # polarity window check incremental
            if len(path) >= 2 and pol[path[-2]] == pol[path[-1]] == pol[nxt]:
                continue
            visited.add(nxt)
            path.append(nxt)
            dfs(nxt, path, visited)
            path.pop()
            visited.remove(nxt)

    for s in range(n):
        dfs(s, [s], {s})
        if best[0] is not None:
            break
    return best[0]
