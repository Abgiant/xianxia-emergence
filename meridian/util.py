"""Sequence utilities shared by engine, brain, stats and tests.

A skill sequence is a tuple of node ids, e.g. (0, 3, 5, 8).
* closed  (n_0 == n_last)  -> 功法 (inward)   -- decided ONLY by this structural test
* open    (n_0 != n_last)  -> 秘法 (outward)  -- decided ONLY by this structural test

No other branch exists (spec SSE 5.2 final + SSE 11 test).
"""
from __future__ import annotations

import numpy as np

MAX_SEQ_LEN_DEFAULT = 12


def kind_of(seq):
    """Structural classification. Returns 'inward' or 'outward'. This is the ONLY
    place where the 功/秘 distinction is made -- and it is a pure structural test."""
    return "inward" if seq[0] == seq[-1] else "outward"


def kind_label(seq):
    return "gong" if seq[0] == seq[-1] else "mi"


def seq_key(seq):
    return tuple(int(x) for x in seq)


def seq_str(seq):
    return "-".join(str(int(x)) for x in seq)


def random_seq(rng, n_nodes, length, allow_closed=None):
    """Random sequence of given *length* (number of nodes = length).
    ``allow_closed``: None=don't care, True=force n_0==n_last, False=force open."""
    length = max(2, int(length))
    if allow_closed is True:
        body = list(rng.integers(0, n_nodes, size=length - 1))
        seq = body + [body[0]]  # close: n_0 .. n_{L-1}, n_0
        return tuple(int(x) for x in seq)
    while True:
        seq = tuple(int(x) for x in rng.integers(0, n_nodes, size=length))
        if allow_closed is False and seq[0] == seq[-1]:
            continue
        return seq


def mutate_single_node(seq, n_nodes, rng):
    """Replace exactly one node with a random one (used for teach / birth copy)."""
    s = list(seq)
    j = int(rng.integers(0, len(s)))
    new = int(rng.integers(0, n_nodes))
    s[j] = new
    return tuple(s)


def explore_mutate(seq, n_nodes, rng, max_len=MAX_SEQ_LEN_DEFAULT, min_len=3):
    """Structural mutation used by execute_explore: insert / delete / replace / extend.

    D-007 (revised): the operator is *unbiased with respect to structural class*
    (SSE 14-7: no closure-seeking).  Appending/dropping a node may freely turn a
    closed cycle (n_L == n_0) into an open path and vice versa -- that is exactly how
    an open sequence (mifa) can be reached from a working circulation, and it is the
    only route by which M1b can discover outward skills.  Safety comes from D-009
    (explore works on a trial copy, slot 1 is untouched), not from class locking.

    Length control stays stationary-ish (SSE 5.5 lists all four ops; 50% replace).
    """
    body = [int(x) for x in seq]
    r = rng.random()
    if r < 0.50:
        op = "replace"
    elif r < 0.75:
        op = "insert" if rng.random() < 0.5 else "extend"
    else:
        op = "delete"
    if op == "insert" and len(body) < max_len + 1:
        j = int(rng.integers(1, max(2, len(body))))
        body.insert(j, int(rng.integers(0, n_nodes)))
    elif op == "extend" and len(body) < max_len + 1:
        body.append(int(rng.integers(0, n_nodes)))
    elif op == "delete" and len(body) > min_len:
        j = int(rng.integers(1, len(body)))
        del body[j]
    else:
        j = int(rng.integers(0, len(body)))
        body[j] = int(rng.integers(0, n_nodes))
    if len(body) < min_len:
        body.append(int(rng.integers(0, n_nodes)))
    return tuple(body[: max_len + 1])


def explore_mutate_guided(seq, meridian, rng, max_len=MAX_SEQ_LEN_DEFAULT,
                          min_len=3, guided_p=0.7):
    """Topology-aware exploration: with probability guided_p, grow/mutate along
    valid meridian edges (preserving polarity & non-repeat) so higher-length
    cycles (L>=7/9) are discoverable without hardcoding skill labels.
    """
    if rng.random() >= guided_p or len(seq) < 2:
        return explore_mutate(seq, meridian.n_nodes, rng, max_len=max_len, min_len=min_len)
    import numpy as np
    body = [int(x) for x in seq]
    used = set(body)
    rho = meridian.rho
    dead = meridian.dead
    pol = meridian.polarity
    n = meridian.n_nodes

    def _pol_ok(prev, cur, nxt):
        return not (pol[prev] == pol[cur] == pol[nxt])

    # 1) If closed cycle and room to grow, try inserting a valid 1-node or 2-node detour
    if body[0] == body[-1] and len(body) < max_len:
        cands1 = []
        cands2 = []
        for idx in range(len(body) - 1):
            u, v = body[idx], body[idx + 1]
            prev_u = body[idx - 1] if idx > 0 else body[-2]
            nxt_v = body[idx + 2] if idx + 2 < len(body) else body[1]
            for x in range(n):
                if x in used or dead[x]:
                    continue
                if np.isfinite(rho[u, x]) and np.isfinite(rho[x, v]):
                    if _pol_ok(prev_u, u, x) and _pol_ok(u, x, v) and _pol_ok(x, v, nxt_v):
                        cands1.append((idx + 1, x))
        if cands1:
            pos, x = cands1[int(rng.integers(0, len(cands1)))]
            body.insert(pos, x)
            return tuple(body[: max_len + 1])
        if len(body) + 1 < max_len:
            for idx in range(len(body) - 1):
                u, v = body[idx], body[idx + 1]
                prev_u = body[idx - 1] if idx > 0 else body[-2]
                nxt_v = body[idx + 2] if idx + 2 < len(body) else body[1]
                for x in range(n):
                    if x in used or dead[x] or not np.isfinite(rho[u, x]) or not _pol_ok(prev_u, u, x):
                        continue
                    for y in range(n):
                        if y == x or y in used or dead[y]:
                            continue
                        if (np.isfinite(rho[x, y]) and np.isfinite(rho[y, v]) and
                                _pol_ok(u, x, y) and _pol_ok(x, y, v) and _pol_ok(y, v, nxt_v)):
                            cands2.append((idx + 1, x, y))
            if cands2:
                pos, x, y = cands2[int(rng.integers(0, len(cands2)))]
                body.insert(pos, y)
                body.insert(pos, x)
                return tuple(body[: max_len + 1])

    # 2) Otherwise try valid neighbor extension from the end (open path or closing)
    if len(body) < max_len:
        u = body[-1]
        prev_u = body[-2]
        nbrs = []
        for x in range(n):
            if dead[x] or not np.isfinite(rho[u, x]):
                continue
            if x != body[0] and x in used:
                continue
            if _pol_ok(prev_u, u, x):
                nbrs.append(x)
        if nbrs:
            body.append(nbrs[int(rng.integers(0, len(nbrs)))])
            return tuple(body[: max_len + 1])

    return explore_mutate(seq, meridian.n_nodes, rng, max_len=max_len, min_len=min_len)


def ensure_bounds(seq, max_len=MAX_SEQ_LEN_DEFAULT):
    if len(seq) > max_len:
        return tuple(seq[:max_len])
    return tuple(seq)


def edit_distance1_related(a, b):
    """True if a and b differ by <=1 node edit (insert/delete/replace)."""
    if a == b:
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diff = sum(1 for x, y in zip(a, b) if x != y)
        return diff == 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    # b one longer than a: try skip one in b
    for i in range(lb):
        if b[:i] + b[i + 1:] == a:
            return True
    return False


def canonical_cycle(seq):
    """Canonical rotation/direction-free key for a closed cycle (stats only)."""
    if seq[0] != seq[-1]:
        return tuple(seq)
    cyc = list(seq[:-1])
    n = len(cyc)
    if n == 0:
        return tuple(seq)
    rots = [tuple(cyc[i:] + cyc[:i]) for i in range(n)]
    rev = list(reversed(cyc))
    rots += [tuple(rev[i:] + rev[:i]) for i in range(n)]
    return min(rots)
