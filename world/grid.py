"""World grid: qi field, terrain, diffusion, crystallization (spec SSE 3).

Storage is dense numpy (64x64 and 1024x1024 are both small); the active-block
bookkeeping is maintained for telemetry (SSE 3.1) and the M3 diffusion cost
control. Diffusion uses the flux-then-settle form: conservation is exact by
construction -- a share whose neighbour is a wall (or outside a bounded map)
simply stays in the source cell.
"""
from __future__ import annotations

import numpy as np

NORMAL, WALL = 0, 1


def _pull(a, dy, dx, wrap):
    """result[y,x] = a[y-dy, x-dx] under the given boundary rule.

    wrap=True  -> torus shift (np.roll)
    wrap=False -> zero outside the map (mass stays where it was, since we only
                  add incoming flux; outgoing flux across the border is zeroed
                  separately by the caller)
    """
    if wrap:
        return np.roll(np.roll(a, dy, axis=0), dx, axis=1)
    out = np.zeros_like(a)
    h, w = a.shape
    ys0, ys1 = max(0, dy), min(h, h + dy)
    yd0, yd1 = max(0, -dy), min(h, h - dy)
    xs0, xs1 = max(0, dx), min(w, w + dx)
    xd0, xd1 = max(0, -dx), min(w, w - dx)
    out[yd0:yd1, xd0:xd1] = a[ys0:ys1, xs0:xs1]
    return out


class World:
    def __init__(self, h, w, free_qi, terrain, stones, wrap=True,
                 stone_value=20.0, block=32):
        self.h = int(h)
        self.w = int(w)
        self.size = self.h * self.w
        self.free_qi = np.array(free_qi, dtype=np.float64).reshape(self.h, self.w)
        self.terrain = np.array(terrain, dtype=np.int8).reshape(self.h, self.w)
        self.stones = np.array(stones, dtype=np.int64).reshape(self.h, self.w)
        self.stone_tiers = np.zeros((self.h, self.w, 3), dtype=np.int64)
        self.stone_tiers[..., 0] = self.stones
        self.vein_mask = np.zeros((self.h, self.w), dtype=np.int8)
        self.mist_mask = np.zeros((self.h, self.w), dtype=np.int8)
        self.ore_mask = np.zeros((self.h, self.w), dtype=np.int8)
        self.hazard_mask = np.zeros((self.h, self.w), dtype=np.int8)
        self.artifacts = {}  # cell_idx: int -> list of {"q": float, "dur": int, "e": float}
        self.wrap = bool(wrap)
        self.stone_value = float(stone_value)
        self.block = int(block)
        self.occ = np.full(self.size, -1, dtype=np.int64)
        # edges whose endpoints differ by less than this carry < alpha/4 * tol qi and
        # are skipped (energy is still conserved exactly; the field is only quantised)
        self.diffuse_tol = 1e-6
        self.regen_mask = None
        self._init_blocks()

    # ------------------------------------------------------------------ blocks
    def _init_blocks(self):
        bh = (self.h + self.block - 1) // self.block
        bw = (self.w + self.block - 1) // self.block
        self.n_blocks = bh * bw
        self.blocks = np.arange(bh * bw).reshape(bh, bw)
        rows = np.arange(self.h) // self.block
        cols = np.arange(self.w) // self.block
        self.cell_block = (rows[:, None] * bw + cols[None, :]).ravel()
        self.last_active = np.full(self.n_blocks, -10**9, dtype=np.int64)
        self._active_dirty = True

    def cell_index(self, y, x):
        return int(y) * self.w + int(x)

    def get_cell_stones(self, y, x):
        return int(self.stones[y, x])

    def mark_active(self, y, x, tick):
        self.last_active[self.cell_block[self.cell_index(y, x)]] = tick
        self._active_dirty = True

    # ------------------------------------------------------------- diffusion
    def active_cells(self):
        """Cells that can carry flux: where the field differs from a 4-neighbour.

        A pair of neighbours holding the *same* value exchanges exactly zero flux, so
        omitting those edges is an identity, not an approximation.  The mask is
        symmetric (if a != b then both endpoints are marked), so enumerating each
        undirected edge once from the lower endpoint covers every non-zero edge.
        """
        F = self.free_qi
        tol = float(getattr(self, "diffuse_tol", 1e-6))
        d = np.zeros(F.shape, dtype=bool)
        dy = np.abs(F[1:, :] - F[:-1, :]) > tol
        d[1:, :] |= dy
        d[:-1, :] |= dy
        dx = np.abs(F[:, 1:] - F[:, :-1]) > tol
        d[:, 1:] |= dx
        d[:, :-1] |= dx
        if self.wrap:
            dyw = np.abs(F[0, :] - F[-1, :]) > tol
            dxw = np.abs(F[:, 0] - F[:, -1]) > tol
            d[0, :] |= dyw
            d[-1, :] |= dyw
            d[:, 0] |= dxw
            d[:, -1] |= dxw
        return np.flatnonzero(d.ravel())

    def diffuse_step_sparse(self, alpha=0.02):
        """Flux form over the cells that actually exchange qi (exactly conservative).

        Each undirected edge is enumerated once (from its lower/left endpoint, both of
        which are in the active mask), the flux is applied to both endpoints with
        plain fancy indexing (injective index arrays, no np.add.at).
        """
        F = self.free_qi.ravel()
        idx = self.active_cells()
        if idx.size == 0:
            return
        wall = (self.terrain == WALL).ravel()
        w, h, size = self.w, self.h, self.size
        coef = alpha * 0.25
        free = ~wall

        for axis in (0, 1):
            if axis == 0:
                src = idx
                nb = src + w
                if self.wrap:
                    nb = np.where(nb >= size, nb - size, nb)
                else:
                    keep = (src // w) < (h - 1)
                    src, nb = src[keep], nb[keep]
            else:
                src = idx
                nb = src + 1
                if self.wrap:
                    nb = np.where((nb % w) == 0, nb - w, nb)
                else:
                    keep = (src % w) < (w - 1)
                    src, nb = src[keep], nb[keep]
            if src.size == 0:
                continue
            ok = free[src] & free[nb]
            src, nb = src[ok], nb[ok]
            if src.size == 0:
                continue
            f = coef * (F[src] - F[nb])
            F[src] -= f
            F[nb] += f
        np.maximum(F, 0.0, out=F)

    def diffuse_step(self, alpha=0.02):
        if self.size >= 262144:      # M3-sized maps: sparse active-region path
            return self.diffuse_step_sparse(alpha)
        """Flux-form diffusion, SSE 3.2. Exactly conservative.

        send = F * alpha/4 per direction; a share whose target is a wall or
        outside a bounded map is *not sent* (stays put).
        """
        F = self.free_qi
        wall = self.terrain == WALL
        send = np.where(wall, 0.0, F * (alpha * 0.25))
        wrap = self.wrap

        # out-flux matrices in 4 directions (zero where blocked)
        if wrap:
            n_ok = np.ones_like(wall)
        else:
            n_ok = np.ones_like(wall)
            n_ok[0, :] = False
            n_ok[-1, :] = False
            n_ok[:, 0] = False
            n_ok[:, -1] = False
        fn = send * n_ok * ~_pull(wall, 1, 0, wrap)   # target north not wall
        fs = send * n_ok * ~_pull(wall, -1, 0, wrap)
        fw = send * n_ok * ~_pull(wall, 0, 1, wrap)
        fe = send * n_ok * ~_pull(wall, 0, -1, wrap)

        # bounded: also cancel flux crossing the border
        if not wrap:
            fn[0, :] = 0.0
            fs[-1, :] = 0.0
            fw[:, 0] = 0.0
            fe[:, -1] = 0.0

        incoming = (_pull(fn, -1, 0, wrap) + _pull(fs, 1, 0, wrap) +
                    _pull(fw, 0, -1, wrap) + _pull(fe, 0, 1, wrap))
        out = fn + fs + fw + fe
        self.free_qi = F - out + incoming
        np.maximum(self.free_qi, 0.0, out=self.free_qi)

    # -------------------------------------------------------- crystallization
    def crystallize(self, t_crys=1000.0, stone_value=20.0):
        if self.free_qi.max() <= t_crys:
            return 0
        n = np.floor(np.maximum(self.free_qi - t_crys, 0.0) / stone_value)
        n = n.astype(np.int64)
        mask = n > 0
        created = int(n[mask].sum())
        if created:
            self.free_qi -= n * stone_value
            self.stones += n
            self.stone_tiers[..., 0] += n
        return created

    # ------------------------------------------------------------- accounting
    def surge(self, y, x, amount, sigma, trunc=3.0):
        """灵潮 (D-034): a transient local burst of free qi, booked as a source.

        Same gaussian footprint as death release, but for a *positive* injection.
        Returns the amount actually added (bounded, renormalised footprint).
        """
        yy = np.arange(int(max(0, y - trunc * sigma)), int(min(self.h, y + trunc * sigma + 1)))
        xx = np.arange(int(max(0, x - trunc * sigma)), int(min(self.w, x + trunc * sigma + 1)))
        if yy.size == 0 or xx.size == 0:
            return 0.0
        g = np.exp(-(((yy[:, None] - y) ** 2 + (xx[None, :] - x) ** 2) / (2.0 * sigma ** 2)))
        g[self.terrain[np.ix_(yy, xx)] != 0] = 0.0
        tot = float(g.sum())
        if tot <= 0.0:
            return 0.0
        g *= amount / tot
        self.free_qi[np.ix_(yy, xx)] += g
        return float(amount)

    def regen_source(self, per_cell):
        """灵脉涌出：a declared *source* term on every free cell (D-028).

        Returns the total qi injected so the ledger can book it as a source
        (conservation audit: total + dissipated - sourced == total(0)).
        """
        mass = float(per_cell) * self.size
        if mass <= 0.0:
            return 0.0
        # Book exactly what is applied. The mask decides *where* the source feeds
        # (deserts and walls stay dead), so it must also decide the booked amount --
        # mixing "book the whole grid" with "apply to the live cells" is how an
        # audit silently turns into fiction.
        mask = getattr(self, "regen_mask", None)
        if mask is None:
            mask = self.terrain == 0 if self.terrain is not None else None
        if mask is None:
            self.free_qi += float(per_cell)
            return mass
        self.free_qi[mask] += float(per_cell)
        return float(per_cell) * float(mask.sum())

    def total_qi(self):
        return float(self.free_qi.sum()) + float(self.stones.sum()) * self.stone_value

    def add_qi(self, y, x, amount):
        if self.wrap:
            y %= self.h
            x %= self.w
        elif y < 0 or y >= self.h or x < 0 or x >= self.w:
            return
        self.free_qi[y, x] += amount

    def add_qi_scatter(self, y, x, amount, sigma=2.0, trunc=4.0):
        """2-D gaussian scatter (death release, SSE 3.4). Exactly conservative:
        weights are renormalised over the in-bounds footprint when bounded."""
        if amount == 0.0:
            return
        r = int(np.ceil(trunc * sigma))
        ys = np.arange(-r, r + 1)
        xs = np.arange(-r, r + 1)
        gy = np.exp(-(ys ** 2) / (2.0 * sigma ** 2))
        gx = np.exp(-(xs ** 2) / (2.0 * sigma ** 2))
        g = np.outer(gy, gx)
        g /= g.sum()          # exact normalisation (conservation)
        yy = y + ys
        xx = x + xs
        if self.wrap:
            yy %= self.h
            xx %= self.w
            # index-add handles duplicate rows/cols on small toruses
            np.add.at(self.free_qi, (yy[:, None], xx[None, :]), amount * g)
        else:
            valid_y = (yy >= 0) & (yy < self.h)
            valid_x = (xx >= 0) & (xx < self.w)
            gm = g * np.outer(valid_y, valid_x)
            s = float(gm.sum())
            if s > 0:
                g = gm / s * amount
                np.add.at(self.free_qi,
                          (yy[valid_y][:, None], xx[valid_x][None, :]),
                          g[np.ix_(valid_y, valid_x)])

    # ------------------------------------------------------------------ misc
    def total_stones(self):
        return int(self.stones.sum())

    def active_blocks(self, tick, max_idle=50, var_thresh=1e-3):
        """SSE 3.1 block activity (for telemetry and M3 diffusion pruning)."""
        recent = (tick - self.last_active) <= max_idle
        # blocks with high qi variance are also "active"
        bh, bw = self.blocks.shape
        blk = self.free_qi.reshape(bh, self.block, bw, self.block) if (
            self.h % self.block == 0 and self.w % self.block == 0) else None
        if blk is not None:
            var = blk.var(axis=(1, 3)).ravel()
            hot = var > var_thresh
        else:
            hot = np.zeros(self.n_blocks, dtype=bool)
        return recent | hot
