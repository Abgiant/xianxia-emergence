# Xianxia Emergence (修真界涌现模拟器)

<p align="left">
  <a href="README.md"><img src="https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-334155.svg?style=for-the-badge" alt="简体中文"></a>
  <a href="README.en.md"><img src="https://img.shields.io/badge/Language-English-0f7b82.svg?style=for-the-badge" alt="English"></a>
</p>

> **Status: Work in progress, actively maintained.**
> I almost archived this project earlier when I hit a wall on language emergence, then decided to keep pushing it forward on the side whenever I have spare time. Right now I'm mostly wrestling with one question: *how can a low-parameter model learn genuine logical reasoning purely from corpora generated inside a simulated world (single-agent reasoning emergence)?*

Here is a browser replay from the previous iteration (pure static page, no setup needed): [Live Replay](https://abgiant.github.io/xianxia-emergence/)

---

## Why build this?

I read a lot of Xianxia (Chinese cultivation) web novels, and I've always felt that across almost all of them, the sects, righteous-vs-demonic wars, alliances, betrayals, and master-disciple bonds end up feeling suspiciously similar — because they are all written through human values and existing human social structures.

So I got curious: if a world with spiritual energy, meridians, and huge realm power gaps really existed, and you stripped away human values and pre-existing social structures — leaving only the bare physical rules — what kind of society would artificial-life agents actually evolve? Would high-realm cultivators really bother mentoring newcomers? Honestly, I've never quite understood why, in a world of finite resources, a powerful elder would spend effort training a weak apprentice.

Because pretrained models already carry baked-in human knowledge and values, I decided **not to use pretrained LLMs as the agents' brains**, and not to hardcode sects, karma, inner demons, or trade systems. Pretrained LLMs grew up on human text and no amount of prompt engineering really washes those priors out. So I'm building a sandbox from scratch to see what kind of world physics and evolution produce on their own.

---

## What I've built so far (and what actually happened)

The project started very bare-bones and has gone through several rewrites. Here is roughly where things stand:

### 1. A self-contained "cultivation physics" sandbox
- **Strict energy conservation:** Ambient spiritual energy (`qi`), vitality, mana, cultivation progress, spirit stones, and crafted items are all just different forms of the same conserved pool. Nothing spawns out of thin air.
- **Unlabeled skills from a meridian graph:** Each world generates a directed meridian graph, and a skill is just a path an agent discovers through those nodes. If the path loops back to its starting node, energy circulates inward and it acts as a **cultivation method (gongfa)**. If it stays open, energy vents outward and it acts as a **combat art (mifa)**. The engine never tags a skill as one or the other — sometimes a single mutation at the end of a path flips a peaceful cultivation method straight into an attack spell.
- **From a flat cradle to an actual terrain & survival world:**
  - Replaced infinite ambient qi with finite resources centered around spiritual eyes and mountain basins, so better spots are actually worth fighting over.
  - Split health and mana, added immobile seclusion (getting hit interrupts cultivation and causes internal injury), automatic qi-to-health recovery when mana is plentiful, and an active spiritual shield toggle so agents can trade off defense vs. offense.
  - Widened spiritual-sense range drastically across realms, so higher-realm cultivators actually perceive a much wider slice of the map than mortals.
  - Added distinct terrain layers — mist forests that dampen spiritual sense and offer cover, outer ore veins where agents can channel energy into durable weapons/artifacts that drop on death, and hazardous zones — so life isn't just meditating, brawling, and wandering around picking up stones.

### 2. Several generations of agent brains + a replay viewer
- Agents started out with tiny reactive networks that mostly flailed around by trial and error.
- Over time I swapped those for small per-agent world models, and then for a shared relational perception network with simple perspective-taking and short counterfactual rollouts — while keeping **strict per-agent information isolation** (nobody can peek at another agent's hidden mana, private memory, or genes).
- I also built a self-contained HTML5 replay viewer so I can actually watch individual lifespans, lineages, and world events instead of staring at log files.

### 3. What actually emerged — and where it still falls short
Honestly, there have been a few genuinely cool moments, alongside a very clear ceiling:
- **Things that did emerge:** Cultivation methods and combat arts branched into lineages and occasionally flipped roles through mutation. Under scarce qi, agents closed the loop of gathering energy, entering seclusion, breaking through realms, teaching skills, and reproducing; higher-realm elders appeared naturally and left spirit-stone legacies behind when they died. On the map, you can see agents crowding around spiritual eyes, clustering with kin/lineage mates, staying near acquaintances during seclusion, and occasionally backing off or dropping/giving away stones when threatened — none of which were scripted.
- **Where it still feels like a toy:** Watch the replay for a few minutes and it's obvious the agents still behave more like a slightly clever animal ecology than a society. They are short-sighted and mostly reactive. They don't hold grudges across long spans of time, can't really remember who backstabbed or helped them a long while ago, and can't plan things like *"lay low in the barren outskirts, break through first, then come back for the spirit eye."*
- **A side note on language:** I also tried letting agents evolve basic vocal signals inside this world, but because talking wasn't strictly necessary for survival yet, it never crossed into real symbolic language. That part has been split out into a separate side track (paused for now — too busy, haha).

---

## What I'm working on next

At this point I'm fairly convinced that just piling more items and map rules onto the world won't magically produce a real society. **The bottleneck isn't the physics anymore — it's that the agents lack real logic and long-term memory.**

So the next phase is mostly about rethinking the brain:
1. **Testing a zero-human-prior mini reasoning model:** Still no pretrained LLMs. Instead, I want to try training a small native event-stream model from scratch, purely on sequences of events that happen inside this world.
2. **Starting small with single-agent sanity tests:** Rather than throwing a new brain straight into a crowded map, I plan to build tiny, stripped-down scenarios first — testing whether a single agent can remember past allies vs. backstabbers across a long gap, or delay gratification to cultivate before contesting a guarded resource. If that works, I'll scale it up; if it fails, I'll know early and pivot.
3. **Moving toward a fast/slow dual-system setup:** If a small reasoning model turns out to be viable, the longer-term idea is to pair it with the existing lightweight world model — using the fast model for routine movement and daily ticks, and only waking up the heavier reasoning brain at high-stakes moments — then dropping a small tribe of agents into the world to see if social structures actually start to form.
4. **Gradually expanding the world rules:** Things like scarcer cultivation-method inheritance, richer crafting/exchange, and eventually bringing the language side-experiment back in will wait until the brain side makes real progress.

---

## Running it locally

I'm not a CS major and plenty of this code is still experimental. If you just want to look around, open the [Live Replay](https://abgiant.github.io/xianxia-emergence/) or open [`docs/index.html`](docs/index.html) locally in a browser.

To run simulations yourself (Python 3.11+ and a CUDA-enabled PyTorch install are recommended for the newer configs; older pure-NumPy configs run fine on CPU):

```bash
git clone https://github.com/Abgiant/xianxia-emergence.git
cd xianxia-emergence
python -m pip install -r requirements.txt

# Run the test suite (energy conservation and core mechanics)
python -m pytest tests/ -q

# Run the latest v2.0 world (terrain, active shield, exponential spiritual sense, forging; GPU recommended)
python -m sim run --config configs/v2_phase2b.yaml --seed 42 --ticks 1500 --out runs/v2_demo

# Or try an earlier lightweight pure-NumPy run
python -m sim run --config configs/m2_cradle.yaml --seed 42 --ticks 5000 --out runs/cradle_demo
```

---

## Repository layout

I recently cleaned up the root folder and tucked the older working notes into `docs/notes/`:

```text
xianxia-emergence/
├── world/         # Map terrain, spiritual eyes, mist/ore/hazard layers, qi diffusion
├── meridian/      # Meridian graph generation and closed-loop / open-path skill topology
├── body/          # Agent body state, qi-to-health conversion, shields, spiritual sense
├── brain/         # Generations of agent brains (MLP, world model, entity cortex, counterfactuals)
├── sim/           # Main tick engine, realm table, config loading, checkpoints
├── obs/           # Conservation self-checks, event logs, census stats
├── configs/       # YAML experiment configs across stages
├── tools/         # Experiment runners, analysis scripts, replay builder
├── viewer/        # Replay builder helpers and pixel sprite parts
├── tests/         # Physics conservation and mechanic tests
└── docs/
    ├── index.html # Standalone HTML5 replay served via GitHub Pages
    └── notes/     # Devlogs, design RFCs, and earlier milestone / language notes
```

If you want to dig into the messy engineering logs and older notes, they are archived in [`docs/notes/`](docs/notes/) (see [`DEVLOG.md`](docs/notes/DEVLOG.md), [`DECISIONS.md`](docs/notes/DECISIONS.md), and [`WORLD_REDESIGN_RFC.md`](docs/notes/WORLD_REDESIGN_RFC.md)).

---

## Contact & License

This is very much an ongoing, rough-around-the-edges experiment. If you're also interested in artificial life, emergent phenomena, intrinsic motivation, or cognitive science, feel free to open an issue or email me at **zl2628428766@gmail.com**.

Licensed under **[MIT No Claude (MITNC)](LICENSE)** © 2026 Abgiant (a source-available MIT derivative excluding Anthropic / Claude products and automated workflows).
