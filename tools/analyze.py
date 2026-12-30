"""Post-hoc analysis (spec SSE 10.3 + M2/M3 reports).

  * language mutual information vs shuffled baseline (with p-values)
  * symbol <-> emitter realm association (command vs distress hypothesis)
  * death-mode breakdown by realm (M2e)
  * audio asymmetry report (M3)
  * gong genealogy / mi morphology per basin (M3) -- uses checkpoints
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def run_analyze(args):
    run_dir = Path(args.run)
    kind = args.kind
    out = run_dir / f"analysis_{kind}.json"
    if kind == "lang":
        rep = analyze_language(run_dir)
    elif kind == "m2":
        rep = analyze_m2(run_dir)
    else:
        rep = {}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print(json.dumps(rep, indent=2, ensure_ascii=False)[:4000])


# ------------------------------------------------------------------ language
def mutual_information(xs, ys):
    """MI in nats between two discrete label sequences."""
    n = len(xs)
    if n == 0:
        return 0.0
    cx = Counter(xs)
    cy = Counter(ys)
    cxy = Counter(zip(xs, ys))
    mi = 0.0
    for (x, y), c in cxy.items():
        px = cx[x] / n
        py = cy[y] / n
        pxy = c / n
        mi += pxy * math.log(pxy / (px * py) + 1e-300)
    return max(mi, 0.0)


def mi_with_permutation(xs, ys, n_perm=100, rng=None):
    rng = rng or np.random.default_rng(0)
    mi = mutual_information(xs, ys)
    ys_arr = np.array(ys)
    null = []
    for _ in range(n_perm):
        perm = rng.permutation(len(ys_arr))
        null.append(mutual_information(xs, ys_arr[perm].tolist()))
    null = np.array(null)
    p = float((null >= mi).mean())
    return {"mi": float(mi), "null_mean": float(null.mean()),
            "p_value": p, "significant_001": p < 0.01}


def _discretize_state(qi, realm, n_bins=4):
    # coarse environmental/state buckets
    q = float(qi)
    if q < 50:
        b = 0
    elif q < 150:
        b = 1
    elif q < 400:
        b = 2
    else:
        b = 3
    return b * 8 + int(realm)


def analyze_language(run_dir):
    """Symbol vs (a) emitter state (b) local environment (c) emitter realm (SSE 10.3)."""
    run_dir = Path(run_dir)
    rows = []
    p = run_dir / "lang.jsonl"
    if p.exists():
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    if len(rows) < 50:
        return {"error": "not enough lang.jsonl rows", "n": len(rows)}
    syms = [r["sym"] for r in rows]
    realms = [r["realm"] for r in rows]
    envs = [_discretize_state(r["qi"], r["realm"]) for r in rows]
    rep = {}
    rep["symbol_vs_realm"] = mi_with_permutation(syms, realms)
    rep["symbol_vs_environment"] = mi_with_permutation(syms, envs)
    # per symbol: which realm uses it most
    per_sym = {}
    for s in sorted(set(syms)):
        rr = [r["realm"] for r in rows if r["sym"] == s]
        per_sym[str(s)] = {"n": len(rr), "mean_realm": float(np.mean(rr)),
                           "realm_hist": dict(Counter(rr))}
    rep["per_symbol"] = per_sym
    rep["n_emissions"] = len(rows)
    return rep


# ------------------------------------------------------------------ M2 report
def analyze_m2(run_dir):
    rep = {}
    census = run_dir / "census.csv"
    if census.exists():
        import csv
        rows = list(csv.DictReader(open(census, encoding="utf-8")))
        if rows:
            last = rows[-1]
            def col(k):
                return [float(r[k]) for r in rows if r.get(k) not in (None, "")]
            rep["ticks"] = int(float(last["tick"]))
            for k in ("pop", "realm1", "realm2", "mofa_index", "stone_gini",
                      "gong_species", "mi_use_share", "emit_rate",
                      "audio_asym_index", "space_entropy"):
                v = col(k)
                rep[k] = {"first": v[0] if v else 0, "last": v[-1] if v else 0,
                          "max": max(v) if v else 0}
    # death-mode ratio by realm
    ev = run_dir / "events.jsonl"
    by_realm = defaultdict(Counter)
    if ev.exists():
        for line in open(ev, encoding="utf-8"):
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("type") == "death":
                by_realm[d.get("realm", -1)][d.get("mode", "?")] += 1
    rep["deaths_by_realm"] = {str(k): dict(v) for k, v in by_realm.items()}
    rep["melee_vs_mi_ratio"] = {}
    for r, c in by_realm.items():
        m = c.get("melee", 0)
        s = c.get("mi", 0)
        rep["melee_vs_mi_ratio"][str(r)] = (None if (m + s) == 0
                                            else round(m / (m + s), 3))
    rep["summary"] = _summary_json(run_dir)
    return rep


def _summary_json(run_dir):
    p = run_dir / "summary.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


# ------------------------------------------------------------------ reports
def render_report(run_dir, kind):
    """Human-readable markdown report for milestone acceptance."""
    run_dir = Path(run_dir)
    rep = {}
    for f in run_dir.glob("*.json"):
        if f.name.startswith("m1_report") or f.name.startswith("analysis_"):
            rep[f.name] = json.loads(f.read_text(encoding="utf-8"))
    lines = [f"# Run report: {run_dir.name}", ""]
    for name, r in sorted(rep.items()):
        lines.append(f"## {name}")
        lines.append("```json")
        lines.append(json.dumps(r, indent=2, ensure_ascii=False)[:6000])
        lines.append("```")
        lines.append("")
    out = run_dir / "REPORT.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
