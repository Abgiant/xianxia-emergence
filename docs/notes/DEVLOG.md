# Xiuzhen-Core Engineering & Research Devlog

> **Project Goal**: Build a pure Artificial Life (ALife) cultivation ("修仙") world simulation with **strict physical conservation (`< 1e-9` relative error)**, **zero hardcoded human morality/sect scripts**, and **emergent social & strategic reasoning** on a single consumer GPU (NVIDIA RTX 3060 12GB).

---

## 1. Repository & Workflow Map

| Layer | Key Files | Role |
| :--- | :--- | :--- |
| **World & Physics** | `world/grid.py`, `world/genesis.py`, `sim/engine.py`, `sim/realmtable.py`, `obs/selfcheck.py` | 128×128 mountain-basin terrain, 5 spiritual eyes, strict qi/energy conservation ledger, HP/MP separation, realm power scaling (凡人→元婴), 3-tier spirit stones, decoupled Gong (cultivation) & Mifa (combat) slots. |
| **Perception** | `body/sensing.py` (60-dim flat), `body/entity_sense.py` (Entity Tokens) | Local vision-bounded perception. `entity_sense.py` strictly isolates private states (never leaks other agents' MP, memory, or genes). |
| **Cognition / Brains** | `brain/net.py` (MLP), `brain/world_model.py` (WM v2), `brain/entity_cortex.py` (Stage 1 Entity-Transformer) | Modular brain backends selectable via `brain.type` in YAML configs. |
| **Visualization & Audit** | `tools/record_replay.py`, `tools/build_viewer.py`, `viewer/xiuzhen_replay.html`, `tools/audit_world_model.py` | Standalone HTML5 Canvas replay viewer (modular sprites, lineage tinting, protagonist biography, event auto-slowdown) + deep behavioral audit. |
| **Configs & Tests** | `configs/m2_route_a.yaml`, `configs/m2_entity_cortex.yaml`, `tests/` | Reproducible YAML configs + 39 automated unit tests (`pytest tests -q`). |

---

## 2. Iterative Engineering Milestones

### Phase 0 — Baseline ALife & Environment Setup
- **Setup**: Dedicated Conda GPU environment (`Python 3.11`, `PyTorch 2.6.0+cu124`, `RTX 3060 12GB`).
- **Baseline**: Per-agent tiny MLP (`brain/net.py`) with GPU batched inference.
- **Finding**: Pure reactive MLP agents lacked foresight, died mostly to blind skill spam, and could not sustain multi-tick cultivation.

### Phase 1 — Cultivation Physics & Energy Economics (`configs/m2_route_a.yaml`)
- **Implemented**:
  - Separated HP (`vit`) and Mana (`mp`) with passive regen (`1.5%/tick`) and 10-tick rest recovery.
  - Multi-tick cultivation channeling & immobility (`ag.cycle`) with delayed credit assignment.
  - Decoupled Gong (`skills[0]`) and Mifa (`skills[1..2]`); percentage-of-`mp_cap` Mifa cost (5% low-grade → 100% ultimate); dynamic realm-scaled radius & empty-air practice proficiency.
  - 5-realm hierarchy (`凡人 → 炼气 → 筑基 → 金丹 → 元婴`) with sharp mortal-vs-cultivator gap, 3-tier MP-only spirit stones (`20 / 60 / 180`), vein-hit stone drops, and elder death legacies.
  - 128×128 5-valley mountain-basin terrain with center spiritual eye (`24/tick`) + 4 outer basin eyes (`14/tick`) + concentration-scaled `ambient_gain`.
- **Validated**: Strict energy conservation (`1.71e-14` relative error over 12,000 ticks).

### Phase 2 — Per-Agent Lightweight World Model v2 (`brain/world_model.py`)
- **Implemented**: ~8,033 params/agent GPU online World Model (`M_act`, `M_dir`, 1-step TD `Q`, zero-mean evolvable drives, physical affordance masking).
- **Flagship 12,000-tick Run (`runs/m2_wm_final_12k`, `49.8 ticks/s`)**:
  - Emerged 129/147 Mifa holders, 41 Gong holders, 6 Foundation + 2 Golden Core elders, 135 mid-grade + 191 high-grade stones, a 13-kill serial killer, and organic empty-air practice (`5.7%` hit rate vs `23.3%` random).
  - Built standalone interactive replay viewer (`viewer/xiuzhen_replay.html`).
- **Diagnostic Bottleneck Identified**:
  - 8K per-agent independent weights hit a hard reasoning ceiling ("beast survival ecology" rather than strategic society).
  - Flat 60-dim directional sensing could not represent multi-entity relational geometry (e.g., "1 wounded elder + 2 opportunists").
  - Short individual lifespans caused sample starvation and action-outcome superstition.

### Phase 3 — Stage 1: Shared Entity-Transformer Cortex + Causal Residual WM (`brain/entity_cortex.py`)
- **Design Principles (Zero LLM, Zero Human Moral Priors)**:
  1. **Shared Physical Cortex + Strict Individual Isolation**: A single ~292K-parameter PyTorch Entity-Transformer (`d_model=96, nhead=4, n_layers=2`) learns objective world physics across all agents' experiences via a GPU ring replay buffer (16,384 transitions, AdamW), while every agent maintains strictly isolated **local entity vision (`entity_vision=4`)**, **private GRU episodic memory (`64-dim`)**, and **evolvable biological gene vector `g^i` (`9-dim`)**.
  2. **Entity-Centric Self-Attention (`body/entity_sense.py`)**: Encodes `1 self + up to 6 visible agents + up to 3 local resource hotspots` as 16-dim tokens. Strictly hides other agents' internal MP, memory, and genes; exposes only physically observable cues (relative position, realm diff, coarse injury appearance, channeling flag, carrying-stones indicator, kill-aura, bond, tag distance).
  3. **Causal Residual World Model**:
     `y_hat(z, a) = f_env(z) + m(z, a) * f_act(z, a)` with L1 sparsity penalty on gate `m` (`causal_l1=0.015`) to prune spurious action-outcome correlations (superstition).
  4. **Baldwin-Effect Dual Learning**: Self-supervised MSE trains the physics world model; FiLM gene-conditioning + TD Q-learning trains the shared cortex to maximize each individual's own evolvable `g^i`, while natural selection evolves `g^i` across generations.
- **Verification & Iterative Diagnostics (RTX 3060 CUDA)**:
  - **Run 1 (`runs/m2_entity_cortex_5k`, `causal_l1=0.015`, `a_log*4.0`)**: `86.5 ticks/s`, `MSE=0.00448`, but **Causal Gate Collapse (`gate=0.0033`)** + greedy logit scaling locked all agents into `move/rest` (`pop=13`, `gong=0`).
  - **Run 2 (`runs/m2_entity_cortex_5k_v3`, fixed `causal_l1=0.0002`, removed `*4.0` logit scaling, added online `act_err_ema` curiosity)**: `65.8 ticks/s`, `MSE=0.00942`, healthy `gate=0.1008`, **`gong=37/37` (100%), `mifa=37/37` (100%)**, top cult `36.5`.

### Phase 4 — Stage 2: Zero-Cheating Level-1 Theory of Mind (`configs/m2_entity_cortex_tom.yaml`)
- **Implemented (`brain/entity_cortex.py`, `tom_enabled: true`)**:
  - For every agent with a visible neighbor `B`, constructs `B`'s estimated local entity view **strictly from `A`'s observable cues** (never reads `B`'s private MP, memory, or genes), infers `g_est_B` from `B`'s kill-aura, and queries the shared cortex to predict `B`'s retaliation probability `p_B_atk`.
  - Applies interactive 2nd-step risk/opportunity adjustment weighted by `A`'s own evolvable survival & pain-aversion genes (`g_i[0], g_i[5]`), enabling tactical evasion and `drop`/`give` stone diversion near stronger threats.
- **Verification (`runs/m2_entity_cortex_tom_10k`, 10,000 ticks, RTX 3060)**:
  - Automated tests: **`40 passed, 2 skipped, 0 failed`** (`tests/test_entity_cortex.py` verifies information boundaries, Stage 2 ToM, and `< 1e-9` qi conservation).
  - Throughput: **`56.0 ticks/s`** (`178.7s` for 10,000 ticks with live Level-1 ToM every tick!), `MSE=0.00687`, `gate=0.0449`.
  - **Stage 2.1 (`runs/m2_entity_cortex_tom_v2_10k`, 10,000 ticks, RTX 3060)**: Added 50% action-stratified replay sampling, soft causal gate floor (`>= 0.12`), and non-negative biological reproduction impulse (`g[7] >= 0.05`).
    - Verified: `54.5 ticks/s`, `gate` stabilized at `0.0929` (no more collapse), `reproduce` rose `+42%` (`3,240 → 4,615`), `pop` rose `27 → 38`, `40 passed, 2 skipped, 0 failed`, exact qi conservation.
    - Remaining diagnostic finding: `execute_1` (Gong) was still suppressed in the 10k ToM run (`gong=0/38` vs `37/37` in Stage 1 v3) because the Stage 2 ToM heuristic directly subtracted `tw * 0.8` from `execute_1` whenever any neighbor was visible, causing the shared Q-head to lock out Gong cultivation globally.

  - **Stage 2.2 (`runs/m2_entity_cortex_tom_v3_10k`, 10,000 ticks, RTX 3060)**: Tightened Level-1 ToM deterrence to strike-range (`<= 2 cells`) + observable danger (`realm_adv + kill_aura`).
    - Verified: `54.5 ticks/s`, `MSE=0.01121`, `gate=0.0914`, `40 passed, 2 skipped, 0 failed`, exact qi conservation.
    - Root-cause confirmed via ablation: `execute_explore=45,967` vs `execute_buffer=0` proves the Gong bottleneck is **not** ToM, but **rarely-unmasked action starvation** (`execute_buffer` is only unmasked right after `execute_explore` succeeds, so its untrained `Q(execute_buffer) ≈ 0` loses to trained `move/rest` under `tau=0.25`).

  - **Stage 2.3 (`runs/m2_entity_cortex_tom_v4_5k`, 5,000 ticks, RTX 3060)**: Added UCB visit-count exploration (`0.6 / sqrt(1 + N(a))`).
    - Verified: `51.9 ticks/s`, `gate` stabilized in the ideal sparse band **`0.1439`**, `40 passed, 2 skipped, 0 failed`, exact qi conservation.
    - Diagnostic insight: `execute_2` ran `919` times during the run, yet `mifa=0/37` at tick 5,000 — proving that with `pop≈37` (`reproduce≈2.0%` of actions), lineages that discover skills die out before reaching Realm 1 and get replaced by zero-skill extinction-guard respawns.

  - **Stage 2.4 (`runs/m2_entity_cortex_tom_v5_6k`, 6,000 ticks, RTX 3060) — BREAKTHROUGH**: Lowered mortal `reproduce_min_vit` (`36 → 30`) and `reproduce_cost = child_vit` (`25 → 20`, strictly qi-conserved) + initialized evolvable reproduction vitality `g[7] ∈ [0.3, 1.2]`.
    - **Verified**: `51.6 ticks/s`, `gate=0.1068`, `40 passed, 2 skipped, 0 failed`, exact qi conservation.
    - **Full 15-Action Ecosystem Awakened**: **`gong=22/22` (100%)**, **`mifa=22/22` (100%)**, `hof_top5_cult` surged from `0.0` → **`[566.0, 473.7, 270.8, 220.0, 188.9]`**, `alive_kills=17`.
    - Action breakdown: `execute_2=11,264`, `execute_1=6,944`, `reproduce=4,894`, `drop=3,482`, `teach=1,045`, `give=796`, `execute_3=70`, `execute_buffer=31` — every single cultivation, combat, teaching, and resource-transfer action is now actively used under the shared Entity-Transformer + Level-1 ToM cortex!

  - **Stage 2.5 (Directional Level-1 ToM Evasion + Micro-Audit)**: Wired Level-1 ToM threat avoidance into the directional head `d_log` (away-vector `(dx, dy)` scoring) and tuned mortal reproduction threshold (`30 → 26`, `cost = child_vit = 16`, strictly qi-conserved).
    - Verified (`tools/audit_stage2_and_replay.py`, 3,500 warmup + 1,000 audit ticks): `57.1 ticks/s`, `40 passed, 2 skipped, 0 failed`, `gate=0.1708`, threat exposure doubled (`2.80% → 5.99%`), and **Move/Evade under threat flipped positive (`0.92× → 1.04×`)**.

### Phase 5 — Stage 3: Batched 2-Step Latent Rollout (`configs/m2_entity_cortex_plan.yaml`)
- **Implemented (`brain/entity_cortex.py`, `rollout_k=4`, `rollout_w=0.5`)**:
  - Added a self-supervised residual latent transition head `z_{t+1} = LayerNorm(z_t + f_trans(z_t, a_onehot))` trained with latent consistency MSE against actual encoded `z_next`.
  - Every tick, expands the top-4 candidate actions per agent in parallel on GPU for 2 imagined steps + bootstrapped `Q(z_2, g_i)` value, then overlays zero-cheating Level-1 ToM directional evasion.
- **Verification (`tools/audit_stage2_and_replay.py configs/m2_entity_cortex_plan.yaml`, RTX 3060)**:
  - Automated tests: **`41 passed, 2 skipped, 0 failed`** (`test_entity_cortex_stage3_latent_rollout` added), exact qi conservation.
  - Throughput: **`51.8 ticks/s`** with live Entity-Transformer + 2-step latent rollout + Level-1 ToM running every tick!
  - Micro-audit (1,000 ticks, `37,167` decisions): `gate=0.2149`, `Drop/Give under threat = 1.16×` (`5.35%` vs `4.62%` base), `Move/Evade = 1.00×`.

---

## 3. Roadmap (Next Stages)

- **Stage 3.1 (Longer Horizon Convergence & GitHub Pages Demo)**: Train the latent transition head over 20,000+ ticks (so 2-step imagined rollouts reach low latent prediction error), then export an updated standalone HTML5 replay (`docs/index.html`) and refresh `README.md`.
- **Stage 3 (Hierarchical Slow-Timescale Planning)**: Add a coarse-grained strategic goal layer (every 20–30 ticks) for long-horizon cultivation, migration, and revenge.

---

## 4. Quick Maintenance & Verification Commands

```powershell
# Run full automated test suite (39 tests)
E:\conda-envs\xiuzhen\python.exe -m pytest tests -q

# Quick 300-tick GPU smoke test for Stage 1 Entity-Transformer Cortex
E:\conda-envs\xiuzhen\python.exe -c "import time; from sim.config import load; from sim.engine import Engine; cfg = load('configs/m2_entity_cortex.yaml'); cfg['obs']['events']=False; cfg['obs']['lang_log']=False; eng = Engine(cfg, seed=42); [eng.spawn_at_random(cfg['physics']['init_agent_vit']) for _ in range(cfg['init']['population'])]; t0=time.perf_counter(); eng.run(300); dt=time.perf_counter()-t0; print(f'device={eng.bank.device} params={eng.net_params_count()} tps={300/dt:.1f} mse={eng.bank.last_mse:.5f} gate={eng.bank.last_gate_mean:.4f}')"
```


### Phase 5.1: Surgical Root-Cause Diagnosis & Stage 3.1 15,000-Tick Flagship Run (2026-12-30)

- **Root-Cause Audit**: Identified 6 concrete bottlenecks neutralizing earlier Stage 2–3 gains:
  1. **Survivorship bias**: Fatal transitions (`done=1`) were dropped before entering replay, so the cortex never saw death penalties.
  2. **Illegal-action rollout waste**: `_affordance_mask` ran *after* `forward_batch`, while `ucb_c=0.6` gave untried illegal actions `+0.60` bonus, hijacking Top-K rollout and forcing newborns to spam `execute_explore` until self-destruct (`63.3%` skill deaths).
  3. **Action-direction decoupling**: `f_trans` lacked `dir`, `f_dir/q_dir` trained on directionless actions (`REST`/`EX1`/`REPRO`), and wilderness cells (`score <= 0.25`) dropped all resource tokens.
  4. **Hardcoded ToM bias**: Replaced manual `a_log`/`d_log` heuristics with opponent attack probability `p_b_atk` fed directly into `step_latent(z, a, d, p_b_atk)`.
  5. **Target Q stability**: Added Polyak-averaged `target_net` (`ema=0.02`) + masked `Q_next.max` + `(1 - done)` terminal mask.
  6. **Melee energy loophole**: Added realm-scaled `melee_dmg_cost_ratio: 0.25` (conserving qi strictly) so high-realm melee obeys the same energy economics as Mifa.
- **Calibration**: Lowered `ucb_c: 0.6 -> 0.02`, `tau: 0.25 -> 0.06`, restored healthy reproduction thresholds (`34/20/20`), and relaxed mortal `rest_vit_gain: 0.20 -> 0.60` (still far below Qi-Refining `2.5` and Foundation `10.0`).
- **15,000-Tick Flagship Run (`configs/m2_entity_cortex_plan.yaml`, `seed=42`, RTX 3060, `46.7 ticks/s`)**:
  - **Realm 3 (Golden Core / 金丹期) emerged**: Hall-of-Fame Top-5 cultivation reached `[8668.8, 6839.6, 5216.4, 5086.1, 4251.0]` (15× higher than Stage 2.4's `566.0`).
  - **Extinction-guard interventions dropped 27×**: `269 -> 10` over 15,000 ticks; `gong=100%`, `teach=5.0%`, `attack_melee` dropped from `10.4% -> 0.8%`.
  - **World-model convergence**: `MSE = 0.00422` (48× lower than `WorldModelBank`'s `0.205`), `trans_mse = 0.00250`, strict qi conservation passed at tick 16,000 (`41 passed, 2 skipped, 0 failed`).
  - **Zero-bias behavioral audit (1,000 ticks)**: `Drop/Give under threat = 1.49×` (`48.50%` vs `32.48%` base, `437/901`). `Move/Evade` remains `0.86×` (open target for future spatial-escape / strategic-layer work).


### Phase 6 — Stage 4/5 & World v2.0 (Phase 2A & 2B) (2026-12-31 ~ 2027-01-02)

- **Stage 4–5 (`brain/counterfactual.py`, `configs/m2_entity_cortex_stage4.yaml`, `configs/m2_entity_cortex_stage5.yaml`)**:
  - Added explicit entity-level counterfactual transition and zero-cheating perspective flipping (Level-1 & Level-2 recursive reasoning) plus a slow-timescale strategic intent layer.
- **World v2.0 Phase 2A (`configs/v2_phase2a.yaml`, `tests/test_v2_phase2a.py`)**:
  - Rebuilt vitality/mana metabolism with qi-to-vit auto-recovery and a parallel 2-way active shield stance.
  - Upgraded spiritual sense to exponential realm-scaled perception radii with unified distance scaling and 4-way local qi gradients.
  - Added mutual protector resonance sharing and symmetrical benevolence cues.
- **World v2.0 Phase 2B (`configs/v2_phase2b.yaml`, `tests/test_v2_phase2b.py`)**:
  - Added distinct physical terrain layers: mist forests (sense attenuation), outer ore veins, and high-qi/high-danger hazard zones.
  - Added contextual ore forging & stone compression specialization with strictly energy-conserved solid-qi weapons/artifacts (durability decay + drop on death).
  - Updated standalone HTML5 replay (`docs/index.html`) to v2.0.
- **Current Research Pivot (Active)**:
  - Observed that reactive/short-horizon brains still hit a behavioral ceiling ("clever animal ecology" rather than long-horizon strategic society).
  - Next experimental track: testing whether a native, zero-human-prior Event-Stream Small Language Model (SLM) trained from scratch on world event streams can pass single-agent OOD long-memory & delayed-gratification tests, before coupling it as System 2 with the fast World Model (System 1).
