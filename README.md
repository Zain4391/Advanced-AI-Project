# Zombie Outbreak: World Models for Intelligent Game Agents

![Zombie Outbreak gameplay: the A* agent plays both survivors. The orange survivor has a zombie in its crosshair, and the blue survivor's planned route leads to the helipad.](docs/images/gameplay.png)

Two survivors must escape a zombie-infested city block together. Infection spreads tile by tile and zombies hunt the survivors. The evacuation gate opens only when **both** survivors stand next to the helipad.

This is a course project on **learning to play by imagining**. Can an agent learn a model of the game world, imagine future states with it, and make better decisions than conventional agents? We compare:

| # | Agent | Idea | Status |
|---|---|---|---|
| 1 | **A\*** | Plans a route on the current map each step; one planner per survivor | ✅ done |
| 2 | **Q-learning** | Two independent tabular learners sharing a team reward | ✅ done: 9.1% both escape on 500 test maps (mean of 3 training seeds, range 7.4–10.4%; 0% untrained) vs A\* 47.0% |
| 3 | **True-dynamics MPC** | Random-shooting planner over joint actions using the real simulator | ✅ done: planner v3 68% both escape on 500 test maps vs A\* 47% (+21 ± 3 points, paired) |
| 4 | **Learned-model MPC** | The same planner, imagining futures with a learned (STORM-inspired) world model | ✅ done: 41.2% both escape on 500 test maps vs A\* 47.0% (−5.8 ± 2.8 points, paired) and the real-simulator planner 68.4% |
| 5 | **Uncertainty-aware MPC** | Agent 4 plus an ensemble-disagreement penalty (our improvement) | ✅ done: 46.4% both escape on 500 test maps vs 41.2% for agent 4 (+5.2 ± 2.3 points, paired, CI [0.7, 9.7]); ties A\* 47.0% |

Base paper: *STORM: Efficient Stochastic Transformer based World Models for Reinforcement Learning* (Zhang et al., NeurIPS 2023), simplified to a grid-state CNN world model with MPC. Full spec: [`Requirements.md`](Requirements.md).

---

## Quick start

```bash
python -m venv .venv
.venv/Scripts/activate              # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -e ".[dev,model]"
pytest -q                           # rule, determinism, agent and render tests
python scripts/play.py              # play it yourself
```

> Name the virtual environment `.venv`, **not** `env`. `env/` is the game package.

## Play it yourself (2 players, one keyboard)

```bash
python scripts/play.py --seed 0
```

| | Move | Shoot | Wait |
|---|---|---|---|
| **Survivor 1** (blue) | Arrow keys | Space | Enter |
| **Survivor 2** (orange) | W A S D | F | Q |

Turns are **simultaneous**: the game advances once both players have chosen an action. R restarts, N loads the next map, Esc quits. Use `--cell 64` for a smaller window.

## Watch an agent play

```bash
python scripts/watch.py --agent astar --seed 2000 --auto
```

The agent controls both survivors, and each survivor's planned route is drawn on the map. To watch a trained Q-learning agent, pass its checkpoint (without `--checkpoint` it plays untrained, which is the "before" of the before/after demo):

```bash
python scripts/watch.py --agent qlearning --checkpoint checkpoints/qlearning/default_seed0.pkl --seed 2000
```

Write the command on one line. `demo_quick_seed3.pkl` in the same folder is a briefly trained agent for a first look.

| Key | Action |
|---|---|
| Space | Pause / resume |
| → | Advance one step while paused |
| ↑ / ↓ | Change speed |
| P | Show / hide routes |
| N | Next map |
| R | Restart map |

## Game rules

| | |
|---|---|
| **Map** | 8x8 city grid, procedurally generated from a seed. Buildings are walls. A route to the exit is guaranteed at the start. |
| **Survivors** | 2, each with health 0–5 and ammo 0–3 |
| **Actions** | Up, down, left, right, wait, shoot (per survivor, so 36 joint actions) |
| **Shooting** | Kills the nearest zombie in a straight line within 2 tiles. Walls block shots. Costs 1 ammo. |
| **Zombies** | Scripted. Each step a zombie chases the nearest survivor with probability 0.7, otherwise wanders. |
| **Infection** | Spreads to neighbouring tiles each step. Standing on it costs 1 health. |
| **Damage** | −1 health per step on an infected tile, and −1 per step next to a zombie |
| **Pickups** | Medkit gives +2 health. **If your partner is next to you, it heals both of you.** Ammo crate gives +1 ammo. Supplies drop every 10 steps. |
| **Gate** | Opens only when **both** survivors are within 1 tile of the helipad. Step onto the open pad to evacuate. |
| **Death** | A survivor at 0 health is down for good; the partner can still escape alone. |
| **End** | Both escape → **win**. One escapes → **partial**. Both die, or 100 steps pass → **loss**. |
| **Reward** | Shared team reward: +20 both escape, +10 one escapes, −10 per death, −1 per damage, +2 per kill, +1 per pickup, −0.1 per step |

The exact step order and edge cases are in [`docs/interfaces.md`](docs/interfaces.md).

## Run experiments (headless)

```bash
python -m experiments.run_benchmark --agent astar --split test                          # Exp 1
python -m experiments.run_benchmark --agent astar --split test --config no_coord        # coordination ablation
python -m experiments.run_benchmark --agent astar --split shifted --config infection_2p --exp exp6
python -m experiments.run_benchmark --agent qlearning --checkpoint checkpoints/qlearning/default_seed0.pkl --split test --exp exp2
python -m experiments.run_benchmark --agent qlearning --checkpoint checkpoints/qlearning/default_seed0.pkl --split shifted --config infection_2p --exp exp6
```

**Flags for trained agents:**

| Flag | Meaning |
|---|---|
| `--checkpoint <file>` | Load a trained agent (for Q-learning, the Q-tables saved by `train_qlearning`). Without it, `--agent qlearning` plays untrained, which is the "before" baseline. Write the whole command on one line, with a file path after the flag. |
| `--agent-seed <k>` | Seed for the agent's own random choices (tie-breaking). The result file name gets a `_seed<k>` suffix. Give each trained checkpoint its own value (for example `--agent-seed 1` for `default_seed1.pkl`), otherwise the CSVs of different checkpoints overwrite each other. `--out` also sets the file name. |
| `--exp <name>` | Prefix for the result file (`exp1` by default). Use `exp2` for Q-learning and `exp6` for the generalization runs. |
| `--episodes <n>` | Play only the first n maps of the split (a quick check). |

The checkpoint remembers how it was trained (feature set, shooting mask, exit-direction head start), so you don't pass any of that when you load it. Checkpoints trained before 2026-11-24 are stale; retrain them with `--curriculum`. For the trained-agent runs in `watch.py`, use the same `--checkpoint` flag.

Each run plays one full game per map seed in the split and writes one CSV row per game to `results/`. Columns include return, success, steps, deaths, damage, kills and ms per decision.

**Map splits** (`--split`), defined in `experiments/seeds.py`:

| Split | Seeds | Use |
|---|---|---|
| `train` | 0–999 | Training learning agents and collecting world-model data |
| `val` | 1000–1099 | Tuning |
| `test` | 2000–2099 | Final reported numbers |
| `shifted` | 3000–3099 | Generalization tests (Exp 6) |

**Rule variants** (`--config`), defined in `env/config.py`:

| Config | What changes |
|---|---|
| `default` | The normal game |
| `no_coord` | Cooperation rules off: gate always open, medkits heal one survivor (ablation) |
| `infection_2p` | Infection spreads twice as fast |
| `more_zombies` | 5 zombies instead of 3 |
| `faster_zombies` | Zombies move twice per step |
| `fewer_supplies` | No starting items; supply drops every 25 steps |
| `dense_walls` | 25% walls instead of 15% |

### Train the Q-learning agent (Exp 2)

```bash
python -m experiments.train_qlearning --curriculum --episodes 7000 --run-seed 0    # then --run-seed 1 and 2
python -m analysis.plots curve                                                     # mean ± std learning curve
```

Each run takes roughly 6–10 minutes on CPU, and the three seeds can run in parallel in separate terminals. It writes the learning curve to `results/exp2_qlearning_curve_default_seed<k>.csv` and the Q-tables to `checkpoints/qlearning/`. Evaluate a trained agent on any split with `python -m experiments.run_benchmark --agent qlearning --checkpoint <file> --split test`.

What makes it learn (details in `docs/progress.md`, 2026-11-24):
- **Absorbing state:** a survivor that has evacuated or died keeps learning, so the shared win reward reaches it too.
- **Curriculum (`--curriculum`):** no hazards, then infection, then zombies, then the full game, keeping the Q-tables between stages.
- **Features:** the `compact_t` set (neighbour hazards, exit direction, zombie direction, hp and time buckets, partner status).
- **Training-only aids:** potential-based shaping on exit distance, `SHOOT` masking when there is no target, a head start for the exit-direction action in new states, and a decaying learning rate. Evaluation always uses the unshaped game reward, so results are comparable with A\* and the planners.

### Results so far (validation maps, 100 games)

| Agent | Both escape | One escapes | Both die | Return | Steps | ms / decision |
|---|---|---|---|---|---|---|
| Random | 0% | 0% | 99% | −30.7 ± 1.4 | 18 | <0.1 |
| A\* | 46% | 40% | 14% | 4.2 ± 17.6 | 21 | 0.4 |
| Q-learning (preliminary, one seed) | 12–18% | 33–44% | 44–52% | −11 to −14 | 25 | 0.1 |
| True-dynamics MPC, planner v1 | 44% | 30% | 19% | 1.7 ± 20.4 | 38 | 608¹ |
| True-dynamics MPC, **planner v2** (reactive rollouts) | 61% | 26% | 9% | 10.2 ± 17.7 | 36 | 445 |

The Q-learning row comes from single early runs on 100 maps. The final numbers (3 training seeds, val_large and test_large) are in the large-splits table below.

¹ Measured with 8 worker processes sharing the CPU; 355 ms with 4 workers on test.

### Large splits (paired over the same maps; `experiments/compare.py`)

| Agent | Split | Both escape | One escapes | Both die | Out of time | Steps | ms / decision |
|---|---|---|---|---|---|---|---|
| A\* | val_large (300) | 44.0% | 42.0% | 14.0% | 0% | 19.5 | 0.4 |
| MPC planner v2 | val_large (300) | 59.3% | 20.7% | 11.7% | 8.3% | 38.8 | 388 |
| MPC v2 + mask_bumps (not adopted) | val_large (300) | 55.3% | 25.3% | 11.3% | 8.0% | 41.4 | 388 |
| MPC v2 + dynamic_hint + mask_bumps (not adopted) | val_large (300) | 68.7% | 17.7% | 9.7% | 4.0% | 34.4 | 397 |
| MPC **planner v3** (v2 + dynamic_hint) | val_large (300) | 68.3% | 19.7% | 9.0% | 3.0% | 34.7 | 390 |
| A\* | **test_large (500)** | 47.0% | 40.2% | 12.8% | 0% | 20.1 | 0.8 |
| MPC **planner v3** | **test_large (500)** | **68.4%** | 22.8% | **6.0%** | 2.8% | 32.0 | 421 |
| Q-learning, mean of 3 training seeds (range) | val_large (300) | 11.4% (9.7–12.7) | 36.8% | 50.8% | 1.0% | 34.5 | 0.1 |
| Q-learning, mean of 3 training seeds (range) | **test_large (500)** | 9.1% (7.4–10.4) | 37.3% | 53.0% | 0.7% | 33.7 | 0.1 |
| **Learned-model MPC** (Model D ensemble, N=200, H=8) | val_large (300) | 45.0% | 26.3% | 26.0% | 2.7% | 28.6 | 383 |
| **Learned-model MPC** (Model D ensemble, N=200, H=8) | **test_large (500)** | **41.2%** | 32.6% | 24.8% | 1.4% | 29.0 | 368 |
| **Uncertainty-aware MPC** (Exp 5, disagreement penalty lam = 1, adopted) | val_large (300) | 48.0% | 30.0% | 20.0% | 2.0% | 28.9 | 633 |
| Uncertainty-aware MPC, lam = 2 (not adopted) | val_large (300) | 47.7% | 26.0% | 23.0% | 3.3% | 30.2 | 615 |
| **Uncertainty-aware MPC** (Exp 5, lam = 1) | **test_large (500)** | **46.4%** | 31.6% | 20.6% | 1.4% | 29.6 | 618 |

**Planner v3** fixes how the rollouts steer: in v2 every simulated step used the exit direction measured once at the current position, which is wrong after the first corner, so v2 bumped into walls on 19% of survivor-steps and timed out on 8% of maps. v3 re-measures the exit direction at each simulated step (a rule on positions, walls and the static exit-distance map, which the learned model can use too). On test_large, run once after freezing v3 on val_large, it beats A\* by **21.4 ± 2.9 points** both escape (95% CI [15.8, 27.0]; 168 maps won only by v3, 61 only by A\*; sign test p < 0.0001) and has half as many maps where both die (6.0% vs 12.8%). It is still slower (32 steps vs 20) and times out on 2.8% of maps. Like v2, it builds in two hand-written rules (A\*'s reactive shot and the exit hint), so this is planning plus domain rules against A\*.

**Learned-model MPC (Exp 4)** is the same v3 planner with the real simulator replaced by a learned world model: Model D, a direct CNN on the grid state (our variant; Model S, the STORM-style latent model, is a reported ablation). Each imagined rollout uses a randomly chosen member of a 3-model ensemble, and imagined rewards come from the game's own reward rule applied to the predicted states, because a learned reward head was exploited by the planner. Run once on test_large, it reaches **41.2%** both escape: **−5.8 ± 2.8 points vs A\*** (95% CI [−11.3, −0.3]; 86 maps won only by the learned planner, 115 only by A\*) and **−27.2 ± 2.6 vs the real-simulator planner** (CI [−32.2, −22.2]; 33 vs 169). On val_large it tied A\* (+1.0 ± 3.7). Learning the model costs most of the real simulator's advantage, mainly through deaths (both die 24.8% vs 6.0%), at a similar cost per decision (368 vs 421 ms).

**Uncertainty-aware MPC (Exp 5)** adds an ensemble-disagreement penalty to the learned planner's score: u is the generalized Jensen-Shannon divergence between the 3 members' predictions on the same imagined state, summed over the rollout and normalised by its median, and each sequence's score is reduced by lam * u. lam = 1 was chosen on val_large under a rule fixed beforehand (lam = 2 was not adopted). Run once on test_large, it reaches **46.4%** both escape: **+5.2 ± 2.3 points over the learned planner without the penalty** (95% CI [0.7, 9.7]; 79 maps vs 53; sign test p = 0.015), with fewer maps where both die (20.6% vs 24.8%). It ties A\* (−0.6 ± 2.9) and is still 22.0 ± 2.6 points behind the real-simulator planner. It costs 618 ms per decision. The disagreement is a moderate signal of model error (AUROC about 0.7 for a large imagined-vs-real error).

**Generalization (Exp 6)** runs every agent unchanged (no tuning or retraining; models and planners were built on 8x8 at the default rules) on 100 `shifted` maps (seeds 3000–3099) per config. infection_2p doubles the infection rate. grid10_scaled is a 10x10 grid with zombie density and the step limit scaled (5 zombies, 130 steps; the rule was fixed before any result). grid10 is 10x10 with the default 3 zombies and 100 steps.

| Agent | default (test_large seeds 5000–5099) | infection_2p | grid10_scaled | grid10 |
|---|---|---|---|---|
| A\* | 58% | 35% (17% both die) | 9% (56%) | 42% (8%) |
| MPC planner v3 (real simulator) | 74% | 43% (29%) | 15% (42%) | 63% (12%) |
| Learned-model MPC (Exp 4) | 49% | 30% (45%) | 4% (71%) | 33% (29%) |
| Uncertainty-aware MPC (Exp 5) | 57% | 34% (43%) | 5% (72%) | 42% (23%) |

The table shows both escape, with both die in brackets. The maps differ between columns (the map generator depends on the config), so the drop from left to right is unpaired. Within a column, all agents play the same maps. Paired results (`results/exp6_paired.csv`):
- **infection_2p:** Exp 5 vs Exp 4 is +4.0 ± 4.5 points (n.s.; the direction of the test_large gain).
- **Learned planners vs A\*:** they tie A\* in both escape on both shifted configs but die far more often (both die +15 to +28 points).
- **grid10_scaled:** Exp 5 trails the real-simulator planner by 10.0 ± 3.9 points.
- **grid10:** v3 keeps its lead over A\* (+21.0 ± 6.2, p = 0.001). The learned planners keep their 8x8 standing: Exp 4 trails A\* by 9.0 ± 6.4 and Exp 5 ties it (0.0 ± 6.4). The disagreement penalty gives its largest gain here: Exp 5 vs Exp 4 is +9.0 ± 5.1 (p = 0.06), with both die 23% vs 29%. Exp 5 is still 21.0 ± 5.4 points behind v3.
- **grid10_scaled vs grid10:** the learned planners' collapse on grid10_scaled therefore comes mainly from the added zombies, which make the game harder for every agent, not from the bigger grid.

The zero-shot world model (round-2 Model D, `results/exp4_model_eval_round2_shifted.csv`) still tracks survivor positions on every shifted config (one-step match 0.98–1.00). Its one-step reward error is 3–6 times the irreducible floor on 10x10, and its zombie predictions are weaker. Ensemble disagreement grows with the shift: about 1.5x the 8x8 level on grid10 and about 3x on grid10_scaled.

```bash
python -m experiments.run_benchmark --agent mpc --split test_large --exp exp3 --workers 4 --agent-kwargs "preset=v3" --out results/exp3_mpc_v3_default_test_large.csv
python -m experiments.compare results/exp3_mpc_v3_default_test_large.csv results/exp3_astar_default_test_large.csv --names v3 astar
python scripts/watch.py --agent mpc --agent-kwargs "preset=v3" --seed 2000 --auto
```

### Test maps (100 games, final configs)

| Agent | Both escape | One escapes | Both die | Out of time | Return | Steps | ms / decision |
|---|---|---|---|---|---|---|---|
| A\* | 50% | 45% | 5% | 0% | 7.7 ± 14.7 | 19 | 0.5 |
| Q-learning (seed 0) | 12% | 41% | 47% | 0% | −13.3 | 32 | 0.1 |
| True-dynamics MPC, planner v1 (N=200, H=8, iters=1, p_hint=0.5) | 36% | 34% | 22% | 8% | −1.3 ± 20.2 | 40 | 355 |
| True-dynamics MPC, **planner v2** (v1 + reactive rollouts) | **57%** | 23% | 10% | 10% | 9.2 ± 18.6 | 39 | 391 |

MPC plans both survivors together in a copy of the real simulator. **Planner v1** samples fixed action lists; it trails A\* by 14 ± 6 points (paired over the same maps) because a simulated shot only happens if the random sample picks SHOOT at the right moment, so it avoids zombies and is slow (30 steps per win against 19). **Planner v2** adds A\*'s reactive shot inside the rollouts (a survivor with ammo and a zombie in its line of fire shoots). On test it beats v1 by 21 ± 5 points (26 maps won only by v2, 5 only by v1). Against A\* it is 7 ± 6 points ahead (24 maps won only by v2, 17 only by A\*), which is **not statistically significant**; it also has more maps where both die (10% vs 5%) and more time-outs (10% vs 0%). Planner v2 was superseded by v3 (above). Run it with:

```bash
python -m experiments.run_benchmark --agent mpc --split test --exp exp3 --workers 4 --agent-kwargs "preset=v2" --out results/exp3_mpc_v2_default_test.csv
python scripts/watch.py --agent mpc --agent-kwargs "preset=v2" --seed 2000 --auto
```

Without `preset` the planner is v1, so the old CSVs reproduce. v2 borrows A\*'s shooting rule, so part of its gain is that domain knowledge rather than planning alone.

**Tried and not adopted (val, 100 maps):** a stronger pull toward the exit in the leaf score (`leaf_dist_weight` 1.5 or 3), with and without counting a dead survivor at the maximum exit distance (`dead_dist=max`, which closes a loophole where letting a far-away survivor die looked good). The best, weight 1.5 with the fix, removed the time-outs (7% to 1%) and cut the steps per game from 38 to 31, but success stayed at 43% vs 44%. Weight 3 rushes through zombies (19% both escape, 45% both die). Details in `docs/progress.md`.

| Leaf variant (val) | Both escape | One escapes | Both die | Out of time | Steps |
|---|---|---|---|---|---|
| weight 0.5, v1 (**final**) | 44% | 30% | 19% | 7% | 38 |
| weight 0.5, dead = max | 45% | 28% | 22% | 5% | 37 |
| weight 1.5, v1 | 37% | 45% | 17% | 1% | 30 |
| weight 1.5, dead = max | 43% | 37% | 19% | 1% | 31 |
| weight 3, v1 | 14% | 53% | 32% | 1% | 22 |
| weight 3, dead = max | 19% | 35% | 45% | 1% | 27 |

## Project layout

```
env/            the game, pure NumPy (no pygame)
  config.py       EnvConfig, action/channel constants, shifted + ablation configs
  outbreak_env.py OutbreakEnv: Gymnasium API, step rules, get_state/set_state/clone
  map_gen.py      seeded map generation + BFS reachability
  state_encoding.py  full grid tensor, Q-learning features, world-model input
  sprites.py      pixel-art sprite data
  render_pygame.py   Renderer: sprites, animation, effects, HUD (drawing only)
agents/         base (Agent API), random_agent, astar_agent, qlearning_agent, [mpc_planner]
world_model/    [dataset, model, train, eval_prediction, rollout]
experiments/    seeds, harness (evaluation + CSV), run_benchmark, train_qlearning, [generalization, accuracy_vs_decision]
analysis/       plots (learning curves), [tables]
scripts/        play, watch, make_assets, [collect_data, demo_side_by_side]
assets/         PNG sprites (reskinnable)
tests/          rule, determinism, A*, Q-learning and render tests
results/        experiment CSVs and figures
checkpoints/    trained agents (Q-tables; later world-model weights)
docs/           interfaces.md (frozen contracts), progress.md (status + handoff log), images/
report/         report and slides
```
`[...]` = planned.

## For contributors

- **Start with [`docs/progress.md`](docs/progress.md)** for the current status, who owns what, and open decisions. Add an entry at the end of each work session.
- **[`docs/interfaces.md`](docs/interfaces.md)** holds the agreed contracts: env API, action ids, tensor shapes, step order, dataset and CSV formats. Don't change them without telling the team.
- **Game logic stays in `env/` and stays pygame-free.** Every rule change needs a test in `tests/test_rules.py`.
- **New agents** subclass `agents.base.Agent`, return a joint action `(a1, a2)`, and get registered in `agents/__init__.py` so `watch.py` and `run_benchmark.py` can use them.
- **All seeds come from `experiments/seeds.py`.**

## Assets

All sprites are original pixel art, generated from `env/sprites.py` and saved to `assets/*.png` (16x16; HUD icons 8x8). To reskin the game, edit or replace a PNG and keep its file name. Delete it to fall back to the built-in sprite, or run `python scripts/make_assets.py --force` to regenerate all of them.

## References

- Zhang et al., *STORM: Efficient Stochastic Transformer based World Models for Reinforcement Learning*, NeurIPS 2023. [arXiv:2310.09615](https://arxiv.org/abs/2310.09615)
- Chua et al., *Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models* (PETS), NeurIPS 2018
- Yu et al., *MOPO: Model-based Offline Policy Optimization*, NeurIPS 2020
- Hafner et al., *Mastering Diverse Domains through World Models* (DreamerV3), context only

_Citations to be verified before the final report._
