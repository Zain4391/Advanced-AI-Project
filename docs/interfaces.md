# Frozen Interfaces (Day 1)

These contracts are shared by all three team members. **Do not change any of them without telling the team.** Changes break saved datasets, Q-tables and model checkpoints. Constants live in `env/config.py`; this file explains them.

Status: _proposed by the scaffold, team to confirm on Day 1._ Mark each section ✅ once agreed.

---

## 1. Environment API

```python
from env import OutbreakEnv, EnvConfig
env = OutbreakEnv(EnvConfig())                  # frozen dataclass; use cfg.with_(...) for variants
obs, info = env.reset(seed=123)                 # seed fixes map, zombie starts AND all random events
obs, reward, terminated, truncated, info = env.step((a1, a2))   # or env.step(joint_idx)

snap = env.get_state()      # deep copy incl. RNG state
env.set_state(snap)         # restores exactly; replay is identical
sim = env.clone()           # independent env (for true-dynamics MPC)
sim.reseed_dynamics(k)      # different sampled future from the same state
```

- `env.step(action, build_obs=False)` skips building the observation and info dicts and returns `(None, reward, terminated, truncated, None)`. The transition and RNG use are identical (tested in `tests/test_rules.py`). Planner rollouts use it; building obs took about 38% of step time. The default (`True`) is unchanged.
- `reward` is a single shared team reward (float).
- `info = {seed, t, won, lost, gate_open, events}`, where `events = {kills, pickups, damage[2], shots[2], shot_targets[2] (zombie slot hit, -1 = miss), zombie_moves[(moves_per_step, max_zombies)]}`. `env.outbreak_env.shot_target(state, cfg, i)` returns what survivor i would hit right now.
- `info["events"]["zombie_moves"]` holds the realized 0..4 move per zombie slot. **This is the world-model training target.**

## 2. Actions

| id | 0 | 1 | 2 | 3 | 4 | 5 |
|----|---|---|---|---|---|---|
| action | UP | DOWN | LEFT | RIGHT | WAIT | SHOOT |

Joint action index: `a1 * 6 + a2` (0..35), via `joint_action()` / `split_joint_action()`.
Zombie moves use 0..4 = UP, DOWN, LEFT, RIGHT, STAY.
Coordinates are `(row, col)` with row 0 at the top.

## 3. Observation / state representations (`env/state_encoding.py`)

| Key | Shape | Content |
|-----|-------|---------|
| `obs["grid"]` | `(8, H, W)` float32 | channels: `wall, infection, zombie, medkit, ammo, survivor1, survivor2, exit` |
| `obs["scalars"]` | `(8,)` float32 | `hp1, ammo1, hp2, ammo2, evac1, evac2, gate_open, t/max_steps` |
| `obs["agent_0"]`, `obs["agent_1"]` | 16-tuple of int | Q-learning features (below) |
| `zombie_array(state)` | `(max_zombies, 3)` int | `row, col, alive`; **slot identity is stable** |

Q-features for survivor i:
`(exit_hint, infU, infD, infL, infR, wallU, wallD, wallL, wallR, zombie_dr, zombie_dc, own_hp, own_ammo, partner_dr, partner_dc, partner_hp)`.
The offsets are clipped to ±3. A value of 4 means none (no zombie, or the partner has evacuated). `exit_hint` is a BFS-based direction 0..3, or 4 when on the exit or evacuated.

**Compact Q-features (`state_encoding.q_features_compact`, the Q-learning default).** This is the Requirements §14 fallback, "Q-learning does not learn → simplify features". The spec set above has about 7.5×10⁸ possible values: after 10k training episodes, 25–30% of greedy decisions landed in never-seen states, and the learners did not improve. The compact set is a 13-tuple:
`(exit_hint, nbr_U, nbr_D, nbr_L, nbr_R, here_hazard, can_shoot, zombie_dr_sign, zombie_dc_sign, hp_low, near_exit, partner, gate_open)`
- `nbr_*`: 0 = free, 1 = hazard (infected or next to a zombie), 2 = blocked (wall, edge, zombie or partner).
- Zombie direction is the sign of the offset to the nearest zombie, only if it is within 3 tiles (otherwise 0, 0).
- `partner`: 0 = far from the exit, 1 = within 1 tile of it, 2 = evacuated or dead.

It still contains no partner *action* or plan, so the learners stay independent. Choose with `QLearningAgent(features="spec"|"compact"|"compact_t")` or `train_qlearning.py --features`.

**Extended compact set (`q_features_compact(..., extended=True)`, feature set `compact_t`, the training default).** Appends two slots to the 13-tuple: `hp_bucket` (0: hp ≤ 2, 1: hp 3-4, 2: hp 5) and `time_bucket` (0: first 25% of `max_steps`, 1: up to 60%, 2: the rest). The infection keeps spreading, so the best trade-off between safety and speed changes over the episode; without a time signal the learners dawdle around hazards until the infection covers the map.

**Absorbing key for inactive survivors.** A survivor that has evacuated or died keeps its own Q-table entries so that the shared team reward (the +20 win, the +10 partial win) reaches it too. For an inactive survivor `q_features_compact` returns `(WAIT, 2, 2, 2, 2, status, 0, 0, 0, 0, 0, partner, gate_open)`, where `status` sits in the `here_hazard` slot (2 = evacuated, 3 = dead). Its only legal action is WAIT, so its bootstrap value is `Q(s', WAIT)`.

**Training-only helpers (not part of the evaluation contract).** Exit-distance potential shaping (`--shaping`), `SHOOT` masking when `can_shoot = 0`, a head start for the exit-hint action in new Q rows (`--hint-prior`), per-(state, action) learning-rate decay (`--alpha-decay`) and the easy-to-hard `--curriculum`. Evaluation always uses the unshaped env reward and the greedy policy, so results stay comparable with A\* and the planners.

**Fairness rule**

| Agent | Sees |
|---|---|
| A\* | current snapshot (full grid, no future) |
| Q-learning | only its own egocentric features: `obs["agent_i"]` (spec set) or `q_features_compact(state, i, cfg)` (compact set, default) |
| MPC (all variants) | full state + a dynamics model (true sim or learned) |

## 4. Step order (resolution within one `step`)

1. **Shots:** fired from start-of-step positions. Each shot needs ammo ≥ 1 and costs 1 ammo. It hits the nearest alive zombie in a straight line within `shoot_range`. Walls block shots. Ties go to the closer zombie, then direction order U, D, L, R. Shooting with 0 ammo acts as WAIT.
2. **Movement:** simultaneous. A move is cancelled if it hits a wall, the edge, a zombie, or the partner's start tile (so swaps are impossible). If both survivors target the same tile, both stay. The one exception: both may step onto an *open* exit together.
3. **Pickups:** a medkit gives +2 hp, capped at 5. With `coop_medkit`, a partner within Manhattan distance 1 is healed too. An ammo crate gives +1 ammo, capped at 3. Each pickup gives +1 reward.
4. **Gate:** with `coop_gate`, the gate opens (and stays open) once both survivors are within Manhattan distance 1 of the exit, or already evacuated. An active survivor on the open exit **evacuates**: they leave the board, stop acting and take no more damage. With `coop_gate=False` the gate is open from the start.
5. **Zombies:** move in slot order. With probability `zombie_chase_prob`, a zombie takes the greedy Manhattan step toward the nearest active survivor. Otherwise it picks uniformly from the 5 moves. Blocked moves become STAY. Zombies never move onto walls, other zombies or survivors. Each zombie slot always uses two RNG draws, so RNG consumption doesn't depend on outcomes. Repeated `zombie_moves_per_step` times per step.
6. **Infection:** each clean, non-wall tile becomes infected with probability `1 - (1-p)^(number of infected 4-neighbours)`. **The exit tile is never infected.**
7. **Damage** (active survivors only): −1 for standing on an infected tile, and −1 if any zombie is 4-adjacent. Each health point lost costs −1 reward.
8. **t += 1.** If `t % K == 0`, one supply drop (medkit or ammo, 50/50) appears on a random clean, empty tile.
9. **Deaths and end of episode** (default, `end_on_first_death=False`): a survivor reaching hp 0 is **dead**. They stay on the map as a body, can't act, take no damage, are ignored by zombies, don't block movement, and count as "accounted for" at the gate. Each death costs −10. The episode terminates when no survivor is active:
   - both evacuated → **win** (+20, `info["won"]`)
   - one evacuated, one dead → **partial** (+10, `info["partial"]`)
   - both dead → **lost** (`info["lost"]`)

   Otherwise `t >= max_steps` → truncated. With `end_on_first_death=True` (the original spec), the first death ends the episode as lost (−20).
   Every step costs −0.1, and each kill gives +2. `info["dead"]` is a 2-list of bools, and `events["deaths"]` marks deaths that happened this step. `state.active` = not evacuated and not dead.

**Reward and termination code (2026-11-29):** step 9 is one pure function, `env.rewards.step_outcome(cfg, prev_active, next_health, next_evacuated, damage, kills, pickups) -> (reward, terminated, won, lost, partial, died)`. It is shared by `OutbreakEnv.step` and the planner's learned backend. No value or rule changed: on 9,487 recorded transitions (9 configs) the rewards, flags and states are bit-for-bit identical to before, and `tests/test_rules.py` checks it against a verbatim copy of the old code on 5,000+ transitions. It works on scalars or batched numpy/torch arrays. Truncation stays with the caller.

Map generation: the exit is in a random corner and the survivors start in the opposite corner, next to each other. A BFS check guarantees both can reach the exit through walls at step 0. Zombies and the initial infection start at least 3 tiles from the survivors, and the initial infection starts at least 3 tiles from the exit.

**Grid size (Exp 6, 2026-12-03):** `grid_size` is an `EnvConfig` field, not a frozen constant; all channels, scalars and actions are unchanged at any size. `run_benchmark` configs `grid10` (`grid_size=10`, everything else default) and `grid10_scaled` (`grid_size=10, n_zombies=5, max_steps=130`). Rule for `grid10_scaled`, fixed before any result: zombie density per cell stays constant (3 x 100/64 = 4.7 -> 5, within the 6 zombie slots) and `max_steps` scales with the corner-to-corner route (100 x 18/14 = 129 -> 130). The models and planners run unchanged and are trained or tuned on 8x8 only.

## 5. Agent API (`agents/base.py`)

```python
class Agent:
    def reset(self, seed=None): ...
    def act(self, obs, env) -> tuple[int, int]: ...            # always a JOINT action
    def observe(self, obs, action, reward, next_obs, terminated, truncated): ...  # learners only
```
Decentralized agents wrap two per-survivor policies in one `Agent`. Only planners may call `env.get_state()` or `env.clone()`.

## 6. Dataset format (`world_model/dataset.py`, written by `scripts/collect_data.py`)

One compressed `.npz` per collection run, stored in `data/` (gitignored; share via Drive or Kaggle). N = number of transitions.

| array | shape | dtype |
|---|---|---|
| `grid`, `next_grid` | `(N, 8, H, W)` | uint8 |
| `scalars`, `next_scalars` | `(N, 8)` | float32 |
| `zombies`, `next_zombies` | `(N, max_zombies, 3)` | int8 |
| `action` | `(N, 2)` | int8 |
| `zombie_moves` | `(N, moves_per_step, max_zombies)` | int8 |
| `reward` | `(N,)` | float32 |
| `terminated`, `truncated` | `(N,)` | bool (kept separate) |
| `episode_seed`, `t` | `(N,)` | int32 |
| `policy` | `(N,)` | str: `random` / `qlearning` / `astar` / `mpc` |

**Added 2026-11-29 (additive; older readers ignore them), written by `experiments/collect_data.py`:**

| array | shape | dtype | meaning |
|---|---|---|---|
| `episode_id` | `(N,)` | int32 | unique per episode within a file (`world_model.dataset.load_npz` re-numbers across files) |
| `epsilon` | `(N,)` | float32 | A\* action noise of the episode (U[0.1, 0.3]); 0 for the other policies |
| `surv_pos`, `next_surv_pos` | `(N, 2, 2)` | int8 | raw survivor cells; needed because `grid` drops a survivor once it dies or evacuates |
| `config_name`, `grid_size`, `config_json` | scalars | str / int / str | file-level metadata (`config_json` = the full `EnvConfig`) |

`policy = "astar"` rows are A\* with epsilon noise; `"mpc"` rows are the planner with the v3 rules at a cheap setting (N=32, H=4, true simulator). Files: `data/{split}_{config}_{H}x{W}.npz`.

## 7. World-model I/O

- **Input:** `grid` + `scalars` + `zombies` + one-hot joint action (36).
- **Outputs:** per-cell infection probability; a 5-way categorical per zombie slot (dead slots masked out of the loss); both survivors' positions, health and ammo; reward; done. Walls and the exit are copied through.
- **Supply drops:** these are random and hard to predict, so they are excluded from the loss. The model copies the item maps forward minus picked-up items. This simplification is stated in the report.
- **Input planes (added 2026-11-29, `env/state_encoding.wm_state_planes` / `wm_action_planes`; the torch copy in `world_model/tensors.py` is tested equal):** 16 state planes = the 8 grid channels, then hp1/max_health, ammo1/max_ammo, hp2/max_health, ammo2/max_ammo, evac1, evac2, gate_open broadcast over the grid, then a constant 1 plane. `t_frac` is left out (no learned rule depends on t; truncation is applied by the caller). 12 action planes = one-hot(a1) then one-hot(a2), broadcast (the 36-way joint one-hot factorized). `world_model.tensors.TState` is the batched decoded state both models return (walls, exit, infection, items, survivor cells, hp, ammo, evac, gate, zombie slots, t).
- **Two models (Exp 4), both fully convolutional (any grid size):** Model D (our variant, a direct two-stage CNN with no latent) and Model S (STORM adapted to a grid game: per-cell categorical latents G=4 x C=16, straight-through sampling with 1% unimix, KL balancing 0.5 / 0.1 with free bits 1). Rollout API: `carry = model.init_carry(s, noise, stochastic, cfg=cfg)`, then `s1, carry, reward, terminated = model.step(s, carry, a, noise, stochastic, cfg=cfg)`, where `noise` holds uniforms (`model.noise_shapes(s)`) so callers get common random numbers. Checkpoints: `checkpoints/world_model/{d,s}_m{k}.pt` (best epoch) plus `_last.pt` (resume state) and `.json` (per-epoch log).

## 7b. Planner dynamics contract (`agents/mpc_planner.py`, Exp 3/4/5)

One `MPCAgent` serves Exp 3, 4 and 5; only its `dynamics` backend changes. A backend implements

```python
def rollout(self, env, sequences, seeds, reactive_shoot=False) -> RolloutBatch: ...
# sequences: [N, H, 2] int joint actions; seeds: [N] int, one sampled future per row
# reactive_shoot: apply the reactive shot rule (below) at every rollout step
# entries >= HINT (6) are hint tokens: resolve them with resolve_hints() at every step,
# from the current simulated / predicted positions, before the reactive shot rule
```

It rolls every row out from the env's current state for up to H steps, stopping at `terminated` or `truncated`, and must not mutate the live env. Rows with the same seed and the same actions must give the same result, because the planner relies on common random numbers. `TrueSimDynamics` (Exp 3) is the only backend allowed to call `env.clone()`, `get_state()` and `reseed_dynamics()`. A learned backend may read `env.state` at the root, like any planner, but has no RNG state and no future.

| `RolloutBatch` field | shape | meaning |
|---|---|---|
| `rewards` | `[N, H]` float | team reward of step t; 0 after the rollout ended |
| `dones` | `[N, H]` bool | True from the step on which the rollout ended |
| `final_pos` | `[N, 2, 2]` int | survivor positions at the last state |
| `final_hp` | `[N, 2]` int | health at the last state |
| `final_evacuated` | `[N, 2]` bool | evacuated at the last state |
| `final_done` | `[N]` bool | the rollout ended (terminated or truncated) within H |
| `disagreement` | `[N]` float | ensemble disagreement; zeros for the true simulator (Exp 5 fills it) |
| `pos` (optional) | `[N, H, 2, 2]` int | positions after each step, only for drawing the plan |
| `final_states` (optional) | list of N `EnvState` | the last state of each row; only needed by `leaf_cost="astar"` (not adopted). A learned backend builds them from its predictions |

Scoring (`score_rollouts`) uses only the batch and the static `exit_dist`: `sum_t gamma^t r_t`, plus, if the rollout did not end, the leaf `-0.5 * (d1 + d2) + 2 * (hp1 + hp2)` (d = BFS distance to the exit, 0 once evacuated, 0 for a dead survivor, whose hp counts as 0), minus `lam * disagreement` (Exp 5 variant A). Variant B, confidence shrinkage (`MPCAgent(beta=...)`, default 0 = off; a WIMLE-inspired adaptation): `score_i' = b + exp(-beta * u_i) * (score_i - b)`, where b is the score of `baseline_sequence(state)` (root exit hint, then hint tokens) rolled out in the same batch with the same future; with both set, the penalty is subtracted after shrinking. The distance weight 0.5 is `leaf_dist_weight` (default 0.5; 1.5 and 3 were worse on val, see `docs/progress.md` 2026-11-25). `dead_dist` sets a dead survivor's distance: `None` (default, "leaf v1") counts it as 0, so a far-away survivor dying removes its distance penalty; `"max"` ("leaf v2") counts it as the largest finite `exit_dist` on the map, so a dead survivor never scores better than a live one. Leaf v2 was tried on val and not adopted (`docs/progress.md` 2026-11-27); Exp 3, 4 and 5 use leaf v1 with weight 0.5.

Sampler: an independent categorical per (step, survivor) over the 6 actions, starting with `p_hint` on the root exit-hint direction (`state_encoding.exit_hint`) and the rest uniform. `SHOOT` gets probability 0 without ammo at the root, and inactive survivors always `WAIT`. With `dynamic_hint=True` (planner v3), steps t ≥ 1 get a 7th category, the hint token, with probability `p_hint`, and the other `1 - p_hint` is uniform over the allowed actions; step 0 keeps the root hint. With `mask_bumps=True`, step 0 never samples a move off the grid, into a wall or onto the partner's current tile (`bump_mask`). `iters > 1` refits the categoricals to the top `elite_frac` sequences (`smoothing` keeps that share of the old ones): this is the CEM variant. The executed action is the first joint action of the best-scoring sequence over all iterations.

**Reactive shot rule (`reactive_shoot=True`, planner v2).** At every rollout step, an active survivor with ammo ≥ 1 and an alive zombie in its line of fire plays `SHOOT` instead of its sampled action. "In its line of fire" means: in a straight line up, down, left or right, within `shoot_range` tiles (+1 with `cover_fire` when the active partner is within Manhattan distance 2), with no wall or map edge in between. This is A\*'s reactive rule and agrees with `env.outbreak_env.shot_target(...) is not None` (tested on 200 random states). It is implemented in `mpc_planner.zombie_in_line` / `reactive_actions` using only state arrays (survivor positions, active flags, ammo, zombie positions and alive flags, walls) and two game constants (`shoot_range`, `cover_fire`), never the simulator, so a learned backend applies the same rule to its predicted state in Exp 4. The rule depends only on the current state, not on the sampled future, so the planner applies it to the executed root action as well: the action taken is the one that was simulated.

**Dynamic hint (`dynamic_hint=True`, planner v3).** A sequence entry `HINT + r` (`HINT` = 6, 0 ≤ r < `HINT_TIES` = 12) means "the move to a neighbour with a lower `exit_dist` than the survivor's current position", choosing `r % n` among the n such moves in the order UP, DOWN, LEFT, RIGHT (`WAIT` if there is none or the survivor is inactive). The tie index is part of the token, so sequences stay fixed int arrays: de-duplication and common random numbers stay valid, and the same sequence always resolves the same way under the same future. `mpc_planner.hint_move` / `resolve_hints` read only the survivor positions, active flags, static walls and the static `exit_dist` field, so a learned backend resolves tokens from its predicted positions (tested: identical decisions from `grid_tensor` + `scalar_vector` and from `EnvState` on 200 random states). Tokens never reach `env.step`: the executed action comes from step 0, which has no tokens.

**Learned backend (Exp 4/5, `world_model/rollout.LearnedDynamics`, agent `mpc_learned`).** It implements this protocol with one batched torch forward pass per step. Common random numbers come from uniforms seeded by the row's seed. It reads only `env.state` and `env.config` at the root. Hint tokens and the reactive shot are resolved by batched torch copies of the rules above (tested identical on 200 states and on Model S decoded states). `reward="events"` is the default: each imagined step's reward and termination come from `env.rewards.step_outcome` applied to the previous and the predicted next state. The events are rebuilt from the two states (`events_from_states`: pickups under the next cell, medkit healing in survivor order, damage = hp after healing − next hp, kills = drop in alive zombies), and on real transitions this reproduces the simulator's reward exactly (5,000+ tested). Truncation is `t >= max_steps`. `reward="learned"` uses the model's reward and termination heads instead (ablation). This is a deviation from STORM, which learns its reward: the learned head's errors (noisy quiet steps, deaths under-predicted by about 3 points) were exploited by the argmax over 200 sequences (6% both escape on val, `docs/progress.md`). Exp 4 rolls out with ensemble member 0 (headline: `members="trajectory-sample"`, one member per row). `disagreement` (Exp 5, added 2026-12-01, `dis_measure="jsd"`, the default) is `sum_t gamma^t u_t / dis_scale`, where u_t is the generalized Jensen-Shannon divergence (mean KL of each member to the mixture) of the K members' categorical heads on the same imagined state, averaged over the entities of each head and then over the heads (`world_model/uncertainty.py`). gamma is the planner's gamma. `dis_scale` = `agents.mpc_learned.DIS_SCALE` (0.0807 for round-2 Model D: the median u_i over held-out root states). `dis_measure="variance"` is the earlier measure: the undiscounted sum over steps of the across-member variance of the predicted next-state probabilities. The pass is skipped when `compute_disagreement=False` (lam = beta = 0 makes scores and decisions identical either way, tested). The pass runs once per step over all N rows (all trajectory-sample groups concatenated; a row's u does not depend on the other rows, tested) and costs about +150 ms/decision at N=200, H=8. **Exp 5 headline (adopted on val_large 2026-12-02): `lam=1`, `beta=0`**, with `compute_disagreement=true`, on the Exp 4 headline config. CSV columns added for Exp 5: `beta`, `wm_dis_measure`, `wm_dis_scale`. CSV columns: `wm_model, wm_checkpoint, wm_ensemble, wm_members, wm_head, wm_disagreement, wm_reward`.

**Planner presets (`MPCAgent(preset=...)`, `--agent-kwargs "preset=v2"`).** Frozen versions in `PLANNER_PRESETS`:

| preset | settings | status |
|---|---|---|
| `v1` | N=200, H=8, iters=1, n_futures=1, p_hint=0.5, gamma=0.98, leaf on, `leaf_dist_weight`=0.5, `dead_dist`=None, `leaf_cost`=None, lam=0, `reactive_shoot`=False | the defaults; first Exp 3 result |
| `v2` | v1 + `reactive_shoot=True` | adopted 2026-11-28 |
| `v3` | v2 + `dynamic_hint=True` | adopted 2026-11-29 on val_large; the Exp 4/5 planner |

Passing a setting that contradicts the preset raises an error. The default (no preset) stays v1, so old CSVs reproduce. CSVs record `preset`, `reactive_shoot`, `leaf_cost`, `dynamic_hint` and `mask_bumps` columns.

**Not adopted, kept behind kwargs:** `mask_bumps` (val_large: −4.0 points vs v2 alone, +0.3 on top of `dynamic_hint`), `n_futures` > 1 (val, N100 f3: same success as f1, more time-outs) and `leaf_cost="astar"` (the leaf uses the A\* hazard cost to the exit from `agents.astar_agent.hazard_cost_map` / `exit_goals` instead of the BFS distance; requires `dead_dist="max"`; built and unit-tested, not evaluated).

## 8. Results CSV (`experiments/harness.py`)

One row per episode with the columns:
`seed, agent, return, success, steps, lost, truncated, kills, damage, pickups, mean_partner_dist, gate_open_step, ms_per_decision`, plus any extra keys passed to `evaluate(...)` (e.g. `run_seed`, `condition`, `lambda`, `H`, `N`).
`run_benchmark.py` also writes `workers` and, for agents with a `csv_extra` property, its settings. The MPC adds `preset, N, H, iters, lam, p_hint, n_futures, leaf, leaf_dist_weight, dead_dist, reactive_shoot, leaf_cost, dynamic_hint, mask_bumps, dynamics`. With `--workers K` the map seeds are split across K spawn processes, and the merged rows are sorted by seed and identical to `--workers 1` apart from `ms_per_decision` and `workers`.
File naming: `results/exp{N}_{agent}_{condition}.csv`.

## 9. Seed splits and paired comparison (`experiments/seeds.py`, `experiments/compare.py`)

| split | seeds | use |
|---|---|---|
| `train` | 0–999 | training (Q-learning, world-model data) |
| `val` | 1000–1099 | quick tuning |
| `test` | 2000–2099 | first final numbers |
| `shifted` | 3000–3099 | generalization (Exp 6) |
| `val_large` | 4000–4299 | tuning with enough maps for paired tests |
| `test_large` | 5000–5499 | final numbers; run once per frozen config, no tuning after |

All splits are disjoint (`tests/test_seeds.py`). World-model data (added 2026-11-29): `WM_TRAIN = TRAIN[:900]` (training transitions) and `WM_VAL = TRAIN[900:]` (model validation: early stopping and Phase C; never trained on). They are subsets of `TRAIN`, so they are not in `SPLITS`. `val_large` / `test_large` stay for agent evaluation only. `python -m experiments.compare A.csv B.csv --names a b` pairs two result CSVs by seed and reports, per metric, mean(A − B) with its standard error and 95% normal CI; for both-escape it also gives the maps won only by A and only by B and a one-sided exact sign test (McNemar) p-value for A > B.
