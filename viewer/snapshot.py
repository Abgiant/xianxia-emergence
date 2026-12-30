"""Static snapshot viewer (SSE 10.4, non-acceptance).

Renders a matplotlib PNG from a checkpoint:
  * free_qi heatmap
  * agents coloured by tag (3 -> RGB)
  * realm shown as ring/circle radius
  * melee targets (red lines) for last tick's attempts -- stored only if present
  * spray hit halos by R (0/1/2 rings)
  * speech circles drawn with the emitter's own H_emit radius (visualises audio asymmetry)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def render_snapshot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from sim.checkpoint import load as ck_load
    ck = ck_load(args.checkpoint)
    h = ck["world"]["h"]
    w = ck["world"]["w"]
    free = np.array(ck["world"]["free_qi"]).reshape(h, w)
    stones = np.array(ck["world"]["stones"]).reshape(h, w)
    terrain = np.array(ck["world"]["terrain"]).reshape(h, w)

    fig, ax = plt.subplots(figsize=(9, 9), dpi=130)
    disp = np.log10(free + 1.0)
    ax.imshow(disp, cmap="viridis", interpolation="nearest")
    wall = terrain == 1
    if wall.any():
        ax.imshow(np.ma.masked_where(~wall, wall), cmap="gray_r", alpha=0.85,
                  interpolation="nearest")
    sy, sx = np.nonzero(stones > 0)
    ax.scatter(sx, sy, s=6, c="#e0c040", marker="*", linewidths=0)

    realms_colors = plt.cm.plasma(np.linspace(0.1, 0.95, 5))
    for d in ck["agents"]:
        y, x = divmod(d["pos"], w)
        rr = int(d.get("realm", 0))
        tag = np.array(d.get("tag", [0.5, 0.5, 0.5]))
        col = tuple(np.clip(0.25 + 0.75 * tag, 0, 1)) + (0.95,)
        scale = max(0.20, min(1.0, w / 300.0))   # keep bodies readable on 64x64 too
        rad = (2.2 + 1.7 * rr) * scale
        ax.add_patch(plt.Circle((x, y), rad, facecolor=col,
                                edgecolor=realms_colors[rr], lw=0.8, zorder=4))
        # audio ring: emitter radius, only for the top realm present (visual contrast)
        if rr >= 3:
            R = [1, 3, 5, 8, 12][rr]
            ax.add_patch(plt.Circle((x, y), R, facecolor="none",
                                    edgecolor="#ff6060", lw=0.5, alpha=0.35, zorder=3))
            ax.add_patch(plt.Circle((x, y), 1, facecolor="none",
                                    edgecolor="#60d0ff", lw=0.5, alpha=0.30, zorder=3))

    ax.set_title(f"tick {ck['tick']}  pop={len(ck['agents'])}  "
                 f"(log qi field, tag-coloured bodies, realm rings, "
                 f"red=H_emit of realm>=3 vs blue=realm-0 radius)", fontsize=8)
    ax.set_xlim(-1, w)
    ax.set_ylim(h, -1)
    out = Path(args.out) if args.out else Path(args.checkpoint).with_suffix(".png")
    fig.tight_layout()
    fig.savefig(out)
    print(f"wrote {out}")
    return out
