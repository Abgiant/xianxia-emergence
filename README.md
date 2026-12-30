# Xianxia Emergence (修真界涌现模拟器)

<p align="left">
  <a href="README.md"><img src="https://img.shields.io/badge/Language-English-0f7b82.svg?style=for-the-badge" alt="English"></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-334155.svg?style=for-the-badge" alt="简体中文"></a>
</p>

> **Status:** Research Prototype (exploratory ALife experiment; archived at a stable milestone for future iteration).
>
> **Interactive 200-Year Replay Demo (Early Prototype):** https://abgiant.github.io/xianxia-emergence/

[![License: MIT No Claude](https://img.shields.io/badge/License-MIT%20No%20Claude-c93b3b.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![No LLM](https://img.shields.io/badge/Brain-No%20LLM%20%7C%20Pure%20ALife-0f7b82.svg)](#1-design-philosophy)

An Artificial Life (ALife) and neuroevolution sandbox exploring **what social structures actually emerge in a cultivation ("Xianxia") world when you write only physics — and zero scripts**.

---

## 1. Design Philosophy

Web-novel cultivation worlds are usually constrained by human moral scripts (righteous sects, demonic factions, karma, alliances). **Xianxia Emergence** strips all of that out:

- **Zero LLMs.** Pure Python + NumPy (plus an optional lightweight GPU World Model route).
- **Zero hardcoded social concepts.** No sects, factions, morality, trade protocols, or scripted quests exist in the engine. If clustering, mentorship, territoriality, or conflict appear, they must emerge strictly from survival, reproduction, and energy physics.
- **Strict energy conservation.** A single conserved quantity (`qi`) flows across terrain cells, vitality (`vit`), cultivation (`cult`), and spirit stones — audited down to `1e-12 ~ 1e-15`.
- **Topology-only skills (no type tags).** Every world generates a 12-node directed meridian graph with polarities and dead nodes. A skill is just a path `[n_0 ... n_L]`:
  - **Closed loop (`n_L == n_0`) → Cultivation method (功法):** draws qi inward to build cultivation.
  - **Open path (`n_L != n_0`) → Combat art (秘法):** projects energy outward as directional/AOE damage.
  - The engine stores **no label** saying whether a sequence is a cultivation method or a combat art; a single terminal-node mutation can flip one into the other.

---

## 2. What Emerged (Verified) vs. What Did Not (Honest Boundaries)

### Verified Milestones & Emergent Phenomena
- **M1a / M1b (Meridian Lab):** Coexistence of diverse closed cultivation cycles (up to length 7), genealogy DAGs, multi-range combat arts (`R=0/1/2`), and spontaneous **method ↔ art flips** via single-node mutation.
- **M2 (Cradle World, 20,000 ticks × 3 seeds):** Self-sustaining cultivation economy (`qi → cult → realm`), spontaneous breakthrough to **Realm 1 & 2** (with Realm 3 elders emerging in later World Model runs), cross-generation skill transmission (`teach`), bit-exact checkpoint resume, and conservation error `~4e-12`.
- **M3 (Great Wilderness / 大荒, 2,000 agents):** Multi-basin migration, 95+ active cultivation methods and 420+ combat arts, and spatial lineage clustering (`Moran's I` up to `0.78–0.84`).
- **World Model Route (`configs/m2_route_a.yaml`):** 12,000-tick GPU evolution with evolvable drive vectors, 5-valley spirit-vein geography, elder spirit-stone legacies, and a standalone HTML5 replay viewer (`docs/index.html`).

### Open Questions & Known Limitations
- **Symbolic language did not yet emerge:** Agents hear and identify callers (mutual information `0.273` vs. `0.017` shuffled control), and referentiality trends upward across 20k ticks (`0.5% → 2.7%`), but remains far below the `10%` convention threshold. Root cause documented in [`HANDOFF_LANGUAGE.md`](HANDOFF_LANGUAGE.md): *nothing in the current physics strictly requires speaking to survive.*
- **Performance:** M3 reached `15.9 ticks/s @ 2,000 agents` (target was `20 ticks/s`).

Full audit tables, design decisions, and negative results are preserved in:
- [`MILESTONES.md`](MILESTONES.md) — Milestone acceptance criteria & metrics
- [`DECISIONS.md`](DECISIONS.md) — Chronological engineering & physics decisions (`D-001+`)
- [`HANDOFF_LANGUAGE.md`](HANDOFF_LANGUAGE.md) — Standalone research note on the language emergence bottleneck
- [`SUMMARY_AND_MIGRATION.md`](SUMMARY_AND_MIGRATION.md) — Project overview & next-step roadmap

---

## 3. Quick Start

```bash
git clone https://github.com/Abgiant/xianxia-emergence.git
cd xianxia-emergence
python3 -m pip install -r requirements.txt

# Verify physics conservation & core tests
python3 -m pytest tests/ -q

# Run a Cradle simulation (M2)
python3 -m sim run --config configs/m2_cradle.yaml --seed 42 --ticks 20000 --out runs/m2_s42

# Run Meridian labs (M1a / M1b)
python3 -m sim lab m1a --seed 1 --ticks 12000 --out runs/m1a
python3 -m sim lab m1b --seed 1 --ticks 12000 --out runs/m1b
```

To inspect the pre-recorded 200-year prototype replay locally, open [`docs/index.html`](docs/index.html) directly in any browser (or visit the [GitHub Pages demo](https://abgiant.github.io/xianxia-emergence/)).

---

## 4. Repository Layout

```text
xianxia-emergence/
├── body/          # Agent state, 60-dim perception, skill slots
├── brain/         # Compact MLP genome bank & lightweight World Model
├── configs/       # YAML configs (M2 cradle, M3 wilderness, World Model route)
├── docs/          # GitHub Pages standalone HTML5 replay viewer (index.html)
├── meridian/      # 12-node directed meridian graph & topological path rules
├── obs/           # Census, event logging, conservation audit
├── sim/           # Tick engine, physics, realm table, gzipped checkpoints
├── tests/         # Physics conservation, determinism, and system tests
├── tools/         # Analysis, basin reports, language probe, replay builder
└── world/         # Terrain genesis & qi diffusion grid
```

---

## 5. License

Licensed under the **[MIT No Claude License (MITNC)](LICENSE)** © 2026 Abgiant.
*(Note: Because MITNC includes an explicit exclusion of Anthropic/Claude products and workflows, it is a source-available license rather than an OSI-approved open-source license.)*
