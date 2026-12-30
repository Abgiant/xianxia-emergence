"""Per-basin divergence / dialect detection + audio-range asymmetry (SSE 9 M3).

Reads the final checkpoint of an M3 run and reports, for each basin:
  * how many distinct valid gongfa / mifa morphologies are in use, and the share of
    each basin's population holding the basin's *dominant* lineage
  * a "dialect" test: the distribution of held sequences per basin, compared against
    every other basin with a chi-square-like dissimilarity (total variation distance)
  * audio asymmetry: mean listener coverage of emissions at each realm, i.e. how many
    bodies a shout from realm r actually reaches (H_emit[realm] vs population density)

Usage:  python3 -m tools.basins runs/m3/final_20000.json.gz
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from meridian.graph import seq_interruption
from meridian.util import canonical_cycle
from world.genesis import basin_label


def _load_ck(path):
    from sim.checkpoint import load
    return load(path)


def _classify(seq, M):
    """Structural only: closed -> gong ('inward'), open -> mifa ('outward')."""
    if seq is None:
        return None, None
    if seq[0] == seq[-1]:
        ok, _a = seq_interruption(seq, M.rho, M.dead, M.polarity)
        return ("gong" if ok else None), canonical_cycle(seq)
    ok, _a = seq_interruption(seq, M.rho, M.dead, M.polarity)
    return ("mi" if ok else None), tuple(seq)


def analyze(path):
    ck = _load_ck(path)
    from meridian.graph import Meridian
    M = Meridian.from_dict(ck["meridian"])
    w = ck["world"]["w"]
    h = ck["world"]["h"]

    class W:  # tiny shim so basin_label can be reused outside the engine
        pass

    wshim = W()
    wshim.w = w
    wshim.h = h
    wshim.basin_layout = (int(ck["world"].get("basin_rows", 3)),
                          int(ck["world"].get("basin_cols", 2)))
    nb = wshim.basin_layout[0] * wshim.basin_layout[1]

    per_basin = defaultdict(lambda: {"pop": 0, "gong": Counter(), "mi": Counter(),
                                     "realm": Counter(), "vits": [], "cults": []})
    for d in ck["agents"]:
        b = basin_label(wshim, int(d["pos"]))
        rec = per_basin[b]
        rec["pop"] += 1
        rec["realm"][int(d["realm"])] += 1
        rec["vits"].append(float(d["vit"]))
        rec["cults"].append(float(d["cult"]))
        for sl in d["skills"]:
            kind, key = _classify(None if sl["seq"] is None else tuple(sl["seq"]), M)
            if kind == "gong":
                rec["gong"][key] += 1
            elif kind == "mi":
                rec["mi"][key] += 1

    out = {"basins": {}, "dialect": {}, "audio": {}}
    dists = {}
    for b in sorted(per_basin):
        rec = per_basin[b]
        pop = max(1, rec["pop"])
        top_g = rec["gong"].most_common(5)
        top_m = rec["mi"].most_common(5)
        out["basins"][f"basin{b}"] = {
            "pop": rec["pop"],
            "realm_hist": dict(rec["realm"]),
            "mean_vit": float(np.mean(rec["vits"])) if rec["vits"] else 0.0,
            "mean_cult": float(np.mean(rec["cults"])) if rec["cults"] else 0.0,
            "distinct_valid_gong": len(rec["gong"]),
            "distinct_valid_mi": len(rec["mi"]),
            "dominant_gong": None if not top_g else [list(top_g[0][0]), top_g[0][1],
                                                     round(top_g[0][1] / pop, 3)],
            "dominant_mi": None if not top_m else [list(top_m[0][0]), top_m[0][1],
                                                   round(top_m[0][1] / pop, 3)],
            "top_gong": [[list(k), v] for k, v in top_g],
            "top_mi": [[list(k), v] for k, v in top_m],
        }
        tot = sum(rec["gong"].values()) + sum(rec["mi"].values())
        dists[b] = {k: v / max(1, tot) for k, v in
                    list(rec["gong"].items()) + list(rec["mi"].items())}

    # pairwise total-variation distance between basins' skill distributions
    keys = sorted(dists)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            da, db = dists[a], dists[b]
            allk = set(da) | set(db)
            tvd = 0.5 * sum(abs(da.get(k, 0.0) - db.get(k, 0.0)) for k in allk)
            out["dialect"][f"b{a}-b{b}"] = round(float(tvd), 4)
    vals = list(out["dialect"].values())
    out["dialect_summary"] = {
        "mean_tvd": round(float(np.mean(vals)), 4) if vals else 0.0,
        "max_tvd": max(vals) if vals else 0.0,
        "n_pairs": len(vals),
    }

    # audio asymmetry: expected listener count for a shout from each realm
    total_pop = max(1, sum(r["pop"] for r in per_basin.values()))
    terr = np.asarray(ck["world"]["terrain"])
    free_cells = max(1, int((terr == 0).sum()))
    dens = total_pop / free_cells
    H = [1, 3, 5, 8, 12]
    out["audio"] = {
        f"realm{r}": {"H_emit": H[r],
                      "listeners_at_own_radius": round(dens * (2 * H[r] + 1) ** 2, 2)}
        for r in range(5)
    }
    hi, lo = out["audio"]["realm3"], out["audio"]["realm0"]
    out["audio"]["asymmetry_hi_over_lo"] = round(
        hi["listeners_at_own_radius"] / max(lo["listeners_at_own_radius"], 1e-9), 2)
    return out


def main(argv=None):
    argv = argv or sys.argv[1:]
    if not argv:
        print("usage: python3 -m tools.basins <final_checkpoint.json.gz>")
        return
    path = argv[0]
    rep = analyze(path)
    out = Path(path).parent / "basins.json"
    out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False)[:3000])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
