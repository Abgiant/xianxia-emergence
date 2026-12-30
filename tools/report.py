"""Milestone report generator: turns a run directory into a REPORT.md with the
acceptance roll-up (spec SSE 9 / 10) and the headline numbers.

  python3 -m tools.report m1a runs/m1a_v4
  python3 -m tools.report m2 runs/m2_k8_s1
  python3 -m tools.report m3 runs/m3
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def _load(p):
    p = Path(p)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _census(run_dir):
    p = Path(run_dir) / "census.csv"
    if not p.exists():
        return []
    import csv
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _events(run_dir):
    p = Path(run_dir) / "events.jsonl"
    out = []
    if p.exists():
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


# --------------------------------------------------------------------- M1
def report_m1(lab, run_dir):
    rep = _load(Path(run_dir) / "m1_report.json") or {}
    ev = _events(run_dir)
    lines = [f"# {lab.upper()} report — `{Path(run_dir).name}`", ""]
    lines += ["## 结论", ""]
    if lab == "m1a":
        lines += [
            f"- (a) 账目一致：由 `tests/test_physics.py` 的守恒用例保证（compress 为声明耗散，D-010）。",
            f"- (b) 群体同时稳定持有 **{rep.get('distinct_valid_gong_held')}** 条不同有效周天 "
            f"→ {'PASS' if rep.get('accept_b_ge3_valid_gong') else 'FAIL'}",
            f"- (c) 出现过长度 **{rep.get('gong_len_max_seen')}** 的周天，掌握者占比 "
            f"**{rep.get('gong_len_ge7_share')}** → {'PASS' if rep.get('accept_c_len7_lt30pct') else 'FAIL'}",
            f"- (d) 功法谱系 DAG：{rep.get('genealogy_nodes')} 节点 / {rep.get('genealogy_edges')} 边 "
            f"→ {'PASS' if rep.get('accept_d_dag') else 'FAIL'}",
        ]
    else:
        lines += [
            f"- (a) ≥3 条秘法序列使用率 ≥5%：{rep.get('mi_use_share_by_seq', [])[:4]} "
            f"→ {'PASS' if rep.get('accept_a_ge3_mi_ge5pct') else 'FAIL'}",
            f"- (b) R=0/1/2 并存：实测 {rep.get('mi_R_coexist')} "
            f"→ {'PASS' if rep.get('accept_b_R_coexist') else 'FAIL'}",
            f"- (c) 同一序列 A 功 B 秘（末端单穴变异导致判定翻转）：**{rep.get('kind_flips')}** 次 "
            f"→ {'PASS' if rep.get('accept_c_kind_flip') else 'FAIL'}",
            f"- (d) 秘法喷出与地块回流账目一致：守恒用例覆盖（见 tests/test_physics.py）",
        ]
    lines += ["", "## 关键数字", "", "```json",
              json.dumps({k: rep.get(k) for k in
                          ("pop", "distinct_valid_gong_held", "distinct_valid_mi_held",
                           "gong_len_max_seen", "gong_len_ge7_share", "mi_R_coexist",
                           "kind_flips", "mi_casts_total", "gong_closes_total", "deaths",
                           "cumulative", "gong_hold_top", "mi_use_share_by_seq")},
                         indent=2, ensure_ascii=False)[:4000], "```", ""]
    if ev:
        c = Counter(e.get("type") for e in ev)
        lines += ["## 事件计数", "", "| type | n |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in c.most_common(15)]
        flips = [e for e in ev if e.get("type") == "seq_kind_flip"][:3]
        if flips:
            lines += ["", "翻转样例：", "```json",
                      json.dumps(flips, indent=2, ensure_ascii=False), "```"]
    return "\n".join(lines)


# --------------------------------------------------------------------- M2
def report_m2(run_dir):
    rows = _census(run_dir)
    rep = _load(Path(run_dir) / "analysis_m2.json") or {}
    summ = _load(Path(run_dir) / "summary.json") or {}
    ev = _events(run_dir)
    lines = [f"# M2 report — `{Path(run_dir).name}`", ""]
    if rows:
        last = rows[-1]
        first = rows[0]
        lines += ["## 结论", ""]
        lines += [f"- (a) 守恒审计：`summary.json` 里 selfcheck 相对误差 = "
                  f"`{summ.get('selfcheck', [[0, 0, 0]])[-1][2] if summ.get('selfcheck') else 'n/a'}`"
                  f"（<1e-6 视为通过；intervention={summ.get('interventions')}）"]
        lines += [f"- (b) 时间序列 {len(rows)} 行（每 {len(rows) and int(float(rows[1]['tick'])-float(rows[0]['tick']))} 回合）+ "
                  f"{len(ev)} 条事件"]
        lang = _load(Path(run_dir) / "analysis_lang.json")
        if lang and "symbol_vs_environment" in lang:
            s = lang["symbol_vs_environment"]
            lines += [f"- (c) 语言互信息：符号 vs 局部环境 MI={s['mi']:.4f}，打乱基线 "
                      f"{s['null_mean']:.4f}，p={s['p_value']:.3f} → "
                      f"{'PASS' if s['significant_001'] else '未达（须交付分析）'}"]
        lines += [f"- (e) 近战/秘法致死比（按境界）：`{summ.get('death_breakdown')}`"]
        lines += ["", "## 首末普查对比", "", "| 指标 | 首 | 末 |", "|---|---|---|"]
        for k in ("pop", "realm1", "realm2", "realm3", "mofa_index", "gong_species",
                  "mi_species", "mi_use_share", "emit_rate", "stone_gini",
                  "space_entropy", "cum_deaths_melee", "cum_deaths_mi", "audio_asym_index"):
            if k in last:
                lines.append(f"| {k} | {first.get(k)} | {last.get(k)} |")
    if ev:
        c = Counter(e.get("type") for e in ev)
        lines += ["", "## 事件计数", "", "| type | n |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in c.most_common(20)]
    return "\n".join(lines)


# --------------------------------------------------------------------- M3
def report_m3(run_dir):
    rows = _census(run_dir)
    ev = _events(run_dir)
    summ = _load(Path(run_dir) / "summary.json") or {}
    lines = [f"# M3 report — `{Path(run_dir).name}`", ""]
    if rows:
        last, first = rows[-1], rows[0]
        lines += ["## 结论", ""]
        lines += [f"- 性能：见 `logs/m3.log`（目标 ≥20 回合/秒 @2000 体）"]
        lines += [f"- 种群：{first.get('pop')} → {last.get('pop')}；境界分布 "
                  f"r0={last.get('realm0')} r1={last.get('realm1')} r2={last.get('realm2')}"]
        lines += [f"- 守恒：selfcheck 相对误差 {summ.get('selfcheck', [[0,0,0]])[-1][2]:.3e}"
                  if summ.get("selfcheck") else "- 守恒：n/a"]
        lines += [f"- 末法指数：{first.get('mofa_index')} → {last.get('mofa_index')}"]
        lines += [f"- 在用功法种类 {first.get('gong_species')} → {last.get('gong_species')}；"
                  f"秘法种类 {first.get('mi_species')} → {last.get('mi_species')}"]
        lines += [f"- 音域不对称指数：{last.get('audio_asym_index')}"]
    # per-basin divergence from events (clan_formed carries founder only) -> use census
    lines += ["", "## 事件计数", ""]
    c = Counter(e.get("type") for e in ev)
    lines += ["| type | n |", "|---|---|"] + [f"| {k} | {v} |" for k, v in c.most_common(20)]
    return "\n".join(lines)


def main(argv=None):
    argv = argv or sys.argv[1:]
    if len(argv) < 2:
        print("usage: python3 -m tools.report <m1a|m1b|m2|m3> <run_dir>")
        return
    kind, run_dir = argv[0], argv[1]
    if kind in ("m1a", "m1b"):
        txt = report_m1(kind, run_dir)
    elif kind == "m2":
        txt = report_m2(run_dir)
    else:
        txt = report_m3(run_dir)
    out = Path(run_dir) / "REPORT.md"
    out.write_text(txt, encoding="utf-8")
    print(f"wrote {out}")
    print(txt[:1500])


if __name__ == "__main__":
    main()
