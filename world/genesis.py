"""World genesis: uniform base qi + gaussian spirit-vein peaks + stones on peaks.

M3 adds wall mountain ranges separating 5-8 basins with narrow corridors.
"""
from __future__ import annotations

import numpy as np

from world.grid import World, WALL


def _peaks(cfg, rng, h, w, n, val, sigma):
    """Return list of (y, x, amplitude) peak centres and add their fields."""
    ys = np.arange(h)[:, None]
    xs = np.arange(w)[None, :]
    peaks = []
    for _ in range(n):
        py = int(rng.integers(h // 8, h * 7 // 8))
        px = int(rng.integers(w // 8, w * 7 // 8))
        amp = val * float(rng.uniform(0.8, 1.2))
        sig = sigma * float(rng.uniform(0.8, 1.3))
        peaks.append((py, px, amp, sig))
    return peaks


def generate_world(cfg, rng):
    wc = cfg["world"]
    h, w = int(wc["h"]), int(wc["w"])
    terrain = np.zeros((h, w), dtype=np.int8)
    if wc.get("terrain") == "basins":
        terrain = _basins(cfg, rng, h, w)
        _rows = int(np.ceil(np.sqrt(int(cfg["world"].get("basins", 7)))))
        _cols = int(np.ceil(int(cfg["world"].get("basins", 7)) / _rows))
    free = np.full((h, w), float(wc["base_qi"]), dtype=np.float64)
    stones = np.zeros((h, w), dtype=np.int64)

    npeaks = int(wc["peaks"])
    peaks = []
    if wc.get("center_peak", False):
        cy, cx = h // 2, w // 2
        camp = float(wc.get("center_peak_value", 475.0))
        csig = float(wc.get("center_peak_sigma", 6.0))
        # Ensure center spiritual valley is always open walkable ground (never buried under a wall)
        yy_c = np.arange(h)[:, None]
        xx_c = np.arange(w)[None, :]
        terrain[((yy_c - cy) ** 2 + (xx_c - cx) ** 2) <= 25] = 0
        peaks.append((cy, cx, camp, csig))
    for py, px, amp, sig in _peaks(cfg, rng, h, w, npeaks, float(wc["peak_value"]),
                                   float(wc["peak_sigma"])):
        if terrain[py, px] == WALL:
            continue
        if wc.get("center_peak", False):
            # Keep minor outer peaks away from the center shoulder so (cy,cx) is strictly the unique global max
            if max(abs(py - h // 2), abs(px - w // 2)) < max(16, int(wc.get("center_exclude_r", 14))):
                continue
            amp = min(amp, float(wc.get("center_peak_value", 475.0)) * 0.4)
        peaks.append((py, px, amp, sig))

    if peaks:
        obs_y = np.arange(h)[:, None]
        obs_x = np.arange(w)[None, :]
        for py, px, amp, sig in peaks:
            dy = np.abs(obs_y - py)
            dx = np.abs(obs_x - px)
            dy = np.minimum(dy, h - dy)
            dx = np.minimum(dx, w - dx)
            g = np.exp(-(dy ** 2 + dx ** 2) / (2 * sig ** 2))
            free += amp * g

    free[terrain == WALL] = 0.0

    # M3: 荒漠 -- 远离任何灵脉的地块 free_qi = 0 (SSE 9)
    desert_r = float(wc.get("desert_radius", 0) or 0)
    if desert_r > 0 and peaks:
        yy = np.arange(h)[:, None]
        xx = np.arange(w)[None, :]
        near = np.zeros((h, w), dtype=bool)
        for py, px, _amp, _sig in peaks:
            d2 = np.minimum(np.abs(yy - py), h - np.abs(yy - py)) ** 2 + \
                 np.minimum(np.abs(xx - px), w - np.abs(xx - px)) ** 2
            near |= (d2 <= desert_r ** 2)
        free[~near] = 0.0

    # stones scatter on peak tops (SSE 3.5)
    if peaks:
        sp = int(wc.get("stones_per_peak", 50))
        for py, px, amp, sig in peaks:
            if terrain[py, px] != WALL:
                stones[py, px] += sp

    world = World(h, w, free, terrain, stones, wrap=bool(wc["wrap"]),
                  stone_value=float(cfg["physics"]["stone_value"]),
                  block=int(wc.get("block", 32)))
    vein_r = float(wc.get("vein_radius", 0) or 0)
    if vein_r > 0 and peaks:
        yy = np.arange(h)[:, None]
        xx = np.arange(w)[None, :]
        for py, px, _amp, _sig in peaks:
            dy = np.minimum(np.abs(yy - py), h - np.abs(yy - py)) if world.wrap else np.abs(yy - py)
            dx = np.minimum(np.abs(xx - px), w - np.abs(xx - px)) if world.wrap else np.abs(xx - px)
            world.vein_mask[(dy ** 2 + dx ** 2) <= vein_r ** 2] = 1
        world.vein_mask[terrain == WALL] = 0

    # v2.0 Phase 2B: Special physical terrain layers (mist, outer ore veins, hazard realms)
    yy_g = np.arange(h)[:, None]
    xx_g = np.arange(w)[None, :]
    cy_g, cx_g = h // 2, w // 2
    for key_n, key_r, attr, min_center_d, qi_boost in (
        ("mist_patches", "mist_radius", "mist_mask", max(10, h // 6), 0.0),
        ("ore_patches", "ore_radius", "ore_mask", max(14, h // 5), 0.0),
        ("hazard_patches", "hazard_radius", "hazard_mask", max(14, h // 5), float(wc.get("hazard_qi_boost", 180.0))),
    ):
        n_p = int(wc.get(key_n, 0) or 0)
        rad = float(wc.get(key_r, 5) or 5)
        if n_p > 0:
            layer = getattr(world, attr)
            placed = 0
            for _ in range(n_p * 20):
                if placed >= n_p:
                    break
                py = int(rng.integers(max(2, int(rad)), max(3, h - int(rad))))
                px = int(rng.integers(max(2, int(rad)), max(3, w - int(rad))))
                if terrain[py, px] != 0:
                    continue
                if max(abs(py - cy_g), abs(px - cx_g)) < min_center_d:
                    continue
                dy_l = np.minimum(np.abs(yy_g - py), h - np.abs(yy_g - py)) if world.wrap else np.abs(yy_g - py)
                dx_l = np.minimum(np.abs(xx_g - px), w - np.abs(xx_g - px)) if world.wrap else np.abs(xx_g - px)
                d2_l = dy_l ** 2 + dx_l ** 2
                patch = (d2_l <= rad ** 2) & (terrain == 0)
                layer[patch] = 1
                if qi_boost > 0.0:
                    world.free_qi[patch] += qi_boost * np.exp(-d2_l[patch] / (2.0 * (rad * 0.6) ** 2))
                placed += 1

    world.regen_to = wc.get("regen_to")
    # D-028: the world source only feeds cells that were alive at genesis, so a desert
    # stays a desert (regenerating it would quietly repeal the M3 landscape).
    world.regen_mask = (free > 0.0) & (terrain == 0)
    world.regen_every = int(wc.get("regen_every", 1))
    world.peaks = peaks
    world.basin_layout = (int(_rows), int(_cols)) if cfg["world"].get("terrain") == "basins" else None
    return world


def basin_label(world, pos):
    """Basin id for a linear cell index (M3 reports: per-basin lineage/dialect).

    The basin belts are laid out on a rows x cols grid (see _basins), so the label is
    just the grid block index.  Corridors stay inside the label of the block they
    punch through, which is what "方言/流派差异按盆地统计" needs.
    """
    if getattr(world, "basin_layout", None) is None:
        return 0
    rows, cols = world.basin_layout
    y, x = divmod(int(pos), world.w)
    r = min(rows - 1, int(y * rows / world.h))
    c = min(cols - 1, int(x * cols / world.w))
    return r * cols + c


def _basins(cfg, rng, h, w):
    """Walls forming nb basins + narrow corridors, plus desert zeros.

    Simple construction: a jittered grid of rectangular basins separated by
    2-4 cell thick mountain belts, with 1-2 corridors punched through each
    internal belt. Bounded map (no wrap for M3).
    """
    nb = int(cfg["world"].get("basins", 7))
    terrain = np.zeros((h, w), dtype=np.int8)
    # choose a rows x cols arrangement close to nb
    rows = int(np.ceil(np.sqrt(nb)))
    cols = int(np.ceil(nb / rows))
    ys = np.linspace(0, h, rows + 1).astype(int)
    xs = np.linspace(0, w, cols + 1).astype(int)
    belt = max(2, int(h * 0.012))
    for r in range(1, rows):
        y0 = ys[r]
        terrain[max(0, y0 - belt):min(h, y0 + belt), :] = WALL
    for c in range(1, cols):
        x0 = xs[c]
        terrain[:, max(0, x0 - belt):min(w, x0 + belt)] = WALL
    # corridors through internal belts
    cw = max(1, int(cfg["world"].get("corridor_width", 2)))
    for r in range(1, rows):
        y0 = ys[r]
        for c in range(cols):
            x0 = xs[c] + (xs[c + 1] - xs[c]) // 2
            for k in range(cw):
                xx = (x0 + k) % w
                terrain[max(0, y0 - belt):min(h, y0 + belt), xx] = 0
    for c in range(1, cols):
        x0 = xs[c]
        for r in range(rows):
            y0 = ys[r] + (ys[r + 1] - ys[r]) // 2
            for k in range(cw):
                yy = (y0 + k) % h
                terrain[yy, max(0, x0 - belt):min(w, x0 + belt)] = 0
    # deserts: big free_qi=0 patches handled by caller (base_qi override)
    # border walls for a bounded map
    terrain[0, :] = WALL
    terrain[-1, :] = WALL
    terrain[:, 0] = WALL
    terrain[:, -1] = WALL
    return terrain
