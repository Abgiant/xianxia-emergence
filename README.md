# Xianxia Emergence (修真界涌现模拟器)

<p align="left">
  <a href="README.md"><img src="https://img.shields.io/badge/Language-English-0f7b82.svg?style=for-the-badge" alt="English"></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-334155.svg?style=for-the-badge" alt="简体中文"></a>
</p>

A small experiment I built out of curiosity: if a cultivation ("Xianxia") world actually existed, what kind of social rules would emerge on their own?

There is an early-prototype 200-year replay you can open right in the browser: [Live Replay](https://abgiant.github.io/xianxia-emergence/)

---

## Why I built this

Whenever I read Xianxia web novels, I kept thinking: the sects, righteous-vs-demonic conflicts, alliances, and betrayals are all still written through human values and storytelling habits. I was curious what would actually happen if you took away the script and only kept the physics of energy and cultivation.

I intentionally avoided using LLMs to control the agents. LLMs are trained on human text, so they carry human values and priors baked right in — no matter how much prompt engineering you do, it is hard to escape that gravity. So I started from scratch with a pure Python + NumPy artificial life sandbox: no hardcoded sects, no morality, no quests, just energy, space, bodies, and basic signaling.

## How the world works

Just a few minimal physical rules:

- **Energy conservation:** A single conserved quantity (`qi`) flows between terrain tiles, vitality (`vit`), cultivation (`cult`), and spirit stones (audited down to `1e-12 ~ 1e-15`).
- **No labels for skills:** Each world generates a 12-node directed meridian graph. A skill is simply a path of nodes `[n_0 ... n_L]` —
  - If it loops back to where it started (`n_L == n_0`), it circulates inward and produces cultivation (**gongfa / cultivation method**).
  - If it doesn't (`n_L != n_0`), it vents outward and deals directional/AOE damage (**mifa / combat art**).
  The engine stores no tag telling an agent which is which. Sometimes a single mutation at the end of a path flips a cultivation method straight into a combat art.
- **Brains:** Evolved across three generations — (1) per-agent tiny MLP (< 4k params), (2) per-agent lightweight GPU world model (`configs/m2_route_a.yaml`), and (3) a **Shared Entity-Centric Transformer Cortex** (~0.3M params on GPU, `configs/m2_entity_cortex_plan.yaml`) with strict per-agent information isolation (local entity vision + private GRU memory + evolvable 9-dim drive genes), causal residual world modeling, terminal death-transition learning, zero-cheating Level-1 Theory of Mind (`p_b_atk`), and batched 2-step latent rollout over legal actions.

## What actually happened

A few things did emerge along the way:

- **Meridians and skills:** Multiple cultivation cycles (up to length 7) coexisted, formed lineages, and flipped between cultivation methods and combat arts via single-node mutations.
- **Cultivation economy:** Over 20,000 ticks in the cradle world, agents formed a working loop (`qi → cult → breakthrough`), reached Realms 1 and 2 naturally (with Realm 3 elders leaving spirit-stone legacies in longer world-model runs), and passed skills across generations.
- **Spatial clustering:** In larger 2,000-agent maps, agents spontaneously clustered along lineage/transmission lines (`Moran's I` up to `0.78–0.84`).

- **Non-LLM Relational Reasoning & Planning (Stage 1–3.1):** Replacing independent 8k-param MLPs with a shared Entity-Centric Transformer + causal residual WM + death-transition learning + Level-1 ToM + 2-step latent rollout (`configs/m2_entity_cortex_plan.yaml`) cut physical prediction error `MSE` by 48× (`0.205 → 0.00422`, `trans_mse = 0.00250`) at `46.7 ticks/s` on a single RTX 3060. Over a 15,000-tick run (`seed=42`, strict qi conservation), **Realm 3 (Golden Core) cultivators emerged** (Hall-of-Fame Top-5 cultivation `[8668.8, 6839.6, 5216.4, 5086.1, 4251.0]`), all 15 actions awakened naturally (`teach = 5.0%`, `execute_1 = 10.4%`, `melee` dropped from `10.4%` to `0.8%`), and with **zero hardcoded behavioral biases**, agents spontaneously dropped/gave spirit stones under threat at **`1.49×`** the baseline rate (`48.50%` vs `32.48%`, `437/901`).

If you want the actual numbers and logs, they are all in the repo:
- [`DEVLOG.md`](DEVLOG.md) — Full engineering log of the Entity-Transformer, ToM, and Latent Rollout upgrades
- [`MILESTONES.md`](MILESTONES.md) — Acceptance results and metrics
- [`DECISIONS.md`](DECISIONS.md) — Chronological notes on physics and parameter changes
- [`HANDOFF_LANGUAGE.md`](HANDOFF_LANGUAGE.md) — Notes on where language emergence got stuck
- [`SUMMARY_AND_MIGRATION.md`](SUMMARY_AND_MIGRATION.md) — Project overview

## Why it's archived for now

I hit a wall at **language emergence**.

Agents can hear each other and tell callers apart (mutual information is well above shuffled controls), and referentiality crept up over 20,000 ticks (`0.5% → 2.7%`), but it stayed way below the `10%` threshold for a real convention. The honest reason is simple: in this world, *nothing strictly requires speaking to survive yet*.

While digging into the literature, I also realized Google explored a similar direction years ago and eventually moved on after finding limited practical value. I don't think I have the ability to push this specific frontier forward in the short term, so I'm putting the project on ice for now.

If you find ALife, emergence, or this setup interesting — and think you can push it further — feel free to pick it up. You can reach me at **zl2628428766@gmail.com**.

## Running it locally

```bash
git clone https://github.com/Abgiant/xianxia-emergence.git
cd xianxia-emergence
python3 -m pip install -r requirements.txt

# Physics conservation & core tests
python3 -m pytest tests/ -q

# Shared Entity-Transformer + ToM + 2-step Latent Rollout (Stage 3.1, GPU)
python3 -m sim run --config configs/m2_entity_cortex_plan.yaml --seed 42 --ticks 15000 --out runs/stage3_s42

# Cradle simulation (M2)
python3 -m sim run --config configs/m2_cradle.yaml --seed 42 --ticks 20000 --out runs/m2_s42

# Meridian labs (M1a / M1b)
python3 -m sim lab m1a --seed 1 --ticks 12000 --out runs/m1a
python3 -m sim lab m1b --seed 1 --ticks 12000 --out runs/m1b
```

If you just want to watch the replay, open [`docs/index.html`](docs/index.html) locally or visit the [live demo](https://abgiant.github.io/xianxia-emergence/).

## Repo layout

```text
xianxia-emergence/
├── body/          # Agent state, perception, skill slots
├── brain/         # Tiny MLP genome bank & GPU world model
├── configs/       # Experiment configs
├── docs/          # GitHub Pages standalone HTML5 replay viewer
├── meridian/      # 12-node directed meridian graph & topology rules
├── obs/           # Stats, event logging, conservation audit
├── sim/           # Tick engine & checkpoints
├── tests/         # Conservation and system tests
├── tools/         # Analysis scripts & replay builder
└── world/         # Terrain & qi diffusion grid
```

## License

**[MIT No Claude License (MITNC)](LICENSE)** © 2026 Abgiant.
*(Source-available rather than OSI-approved open source: excludes Anthropic / Claude products and automated workflows from using this repository.)*
