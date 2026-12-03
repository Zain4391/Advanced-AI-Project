# Progress Log

Newest entry at the top. At the end of every work session (human or Claude), add an entry: what changed, what's next, and any open problems. Keep entries short.

---

## Status board

| Component | Owner | Status |
|---|---|---|
| Env + rule tests | P1 | ✅ scaffold done; 34 tests pass; rules await team sign-off |
| Pygame play (`scripts/play.py`) | P1 | ✅ basic version |
| A\* agent | P1 | ✅ `agents/astar_agent.py`; val: 46% success / 40% partial / 14% lost |
| Eval harness + seeds | P2 | ✅ `harness.py`, `seeds.py`, `run_benchmark.py` (CLI → CSV) |
| Q-learning (2 independent learners) | P2 | ✅ 3 training seeds (same settings, verified 2026-12-03). test_large: **9.1 ± 1.5% both escape (range 7.4-10.4)**, 37.3% one escapes, 53.0% both die; A\* 47.0%. Pooled vs A\* -37.9 points, CI [-41.7, -34.1]. See the 2026-11-30 Exp 2 entry |
| Plots / tables | P2 | ✅ `python -m analysis.plots all`: 8 report figures + the Q-learning curve in `results/figures/`, captions in `results/figures/CAPTIONS.md`; accuracy_vs_decision made after the per-member model evaluation (no relationship between member error and success, r = 0.06) |
| Data collection | P3 | ✅ round 1: 54,220 train + 7,446 model-val transitions (`experiments/collect_data.py`); round 2 waits for the learned planner (Phase D) |
| World model (CNN + ensemble) | P3 | 🟡 Model D (direct CNN) and Model S (STORM-style latents), K=3 each, trained; Phase C evaluated (`results/exp4_model_eval.csv`); planner backend (Phase D) next |
| MPC: true dynamics / learned / uncertainty | P3 | ✅ true dynamics (Exp 3), **planner v3** (`preset=v3` = v2 + dynamic exit hint): test_large (500 maps) 68.4% / 22.8% / 6.0% (2.8% truncated) vs A\* 47.0% / 40.2% / 12.8%, paired +21.4 ± 2.9 points, CI [15.8, 27.0], 168 vs 61 maps, p < 0.0001; 32 steps vs 20; 421 ms/decision. Learned (Exp 4) ✅ test_large: **41.2% both escape** vs A\* 47.0% (-5.8 ± 2.8 points, CI [-11.3, -0.3]) and real-sim v3 68.4% (-27.2 ± 2.6); 368 ms/decision. Uncertainty (Exp 5) ✅ lam = 1 (adopted on val_large: +3.0 vs lam = 0). test_large: **46.4% both escape**, 20.6% both die; vs Exp 4 **+5.2 ± 2.3 points, CI [0.7, 9.7]**, p = 0.015; vs A\* -0.6 (tie); vs real-sim v3 -22.0; 618 ms/decision. Signal check: AUROC of u for a big model error about 0.7 |
| Generalization (Exp 6) | P3 | ✅ 100 shifted maps per config, fixed settings. infection_2p: A\* 35%, v3 43%, Exp 4 30%, Exp 5 34% both escape (Exp5 - Exp4 +4.0, n.s.). grid10_scaled (5 zombies, 130 steps): 9 / 15 / 4 / 5%. grid10: A\* 42%, v3 63% (+21.0, p 0.001), Exp 4 33%, Exp 5 42% (Exp5 - Exp4 +9.0, p 0.06). The learned planners lose mostly through deaths; the grid10_scaled collapse comes from zombie density, not grid size. Round-2 Phase C on the shifted configs: `results/exp4_model_eval_round2_shifted.csv`. See the 2026-12-03 evening and night entries |
| Side-by-side demo viewer | P1 | ⬜ |
| Report / slides | All | ⬜ |

## Open decisions
- [ ] Team sign-off on `docs/interfaces.md` (step order, gate/evacuation rule, supply drops excluded from WM loss)
- [x] Grid 8x8 (current default) vs 10x10: 8x8 stays the default; 10x10 is an Exp 6 generalization config (`grid10`, `grid10_scaled`)
- [ ] Difficulty tuning: the random agent dies in ~12 steps (0% success). Check with A\*; if A\* success is below ~50%, consider `n_zombies=2` or `zombie_chase_prob=0.5`.
- [ ] Confirm the STORM-reproduction framing with the instructor

## Known performance notes
- True simulator: ~3.4k steps/s, so MPC with N=200, H=6 takes about 350 ms per decision on CPU. Optimize later if needed (vectorize zombie moves, or roll out N states as a batch).

---

## 2026-12-03 (late): Figure 9, accuracy vs decision
**What ran (nothing committed):** only the per-member world-model evaluation. No benchmark, no training. Torch ran one job at a time on 1 worker; free memory stayed at 2.9 GB or more.
- **What was missing:** members 1 and 2 of both rounds on model_val / planner_learned. Member 0 was already saved as rows `d_r1` / `d_r2` of `exp4_model_eval_round2.csv`. `eval_world_model` rolls out `ms[0]` under a fixed seed, so those rows are the member-0 error; they were reused, not rerun.
- **Ran:** `eval_world_model --models d --members 1 --ckpt-pattern <member file> --label d_r{1,2}_m{1,2} --conditions model_val --policies planner_learned --no-reference --no-disagreement --workers 1 --append --out results/exp4_model_eval_members.csv` (a new file). Round-1 members came from `checkpoints/world_model/d_round1/`, round-2 from `checkpoints/world_model/`. The learned-planner trajectories were already cached, so no planner ran. Four runs, about 4-5 s each.
- `analysis/plots.py accuracy_vs_decision` was rewritten for the brief:
  - x = 8-step return MAE on model_val; y = both escape of the planner using only that member, 100 val maps, Wilson 95% CI.
  - Round 1 is open circles, round 2 filled squares.
  - The ensemble policy (trajectory sampling) is a horizontal line with a Wilson band per round. No trend line.
- `tests/test_plots.py` now covers this figure too (5 tests).

**Result:**

| member | model error (8-step return MAE) | both escape (100 val maps) |
|---|---|---|
| round 1, m0 / m1 / m2 | 4.33 / 4.17 / 3.97 | 52 / 40 / 55% |
| round 2, m0 / m1 / m2 | 3.49 / 3.34 / 3.68 | 38 / 53 / 50% |
| ensemble policy r1 / r2 | – | 39 / 45% |

- **No relationship:** across the 6 members, Pearson r = 0.06 and Spearman 0.03.
- **Round 2 is more accurate** (3.3-3.7 vs 4.0-4.3) but not better at planning.
- **The member spread within a round is 15 points,** about the size of a Wilson 95% interval on 100 maps (±10), so single-member differences are at noise level.

**Data check:** the round-1 member-0 planner CSV (`exp4_mpc_learned_d_events_killrule_default_val.csv`) records `wm_checkpoint=checkpoints/world_model/d_m0.pt`. It was written at 22:11 on 2026-11-29, before round 1 was copied to `d_round1/` (22:16) and before the round-2 retrain (22:58), so it is round-1 member 0, as the 2026-11-29 entries say.

**Full pytest: 178 pass.**

---

## 2026-12-03 (late): report figures from saved results
**What changed (nothing committed; no benchmark, training or world-model evaluation; torch never imported):**
- `analysis/plots.py` has one subcommand per report figure plus `all`; `curve` and `accuracy` still work.
  - **Style:** matplotlib Agg; PNG at 200 dpi plus SVG in `results/figures/`. One fixed style everywhere (`STYLE`: Okabe-Ito colour, marker and hatch per agent, in the order Random, A\*, Q-learning, v3, Exp 4, Exp 5).
  - **Statistics:** paired differences use `experiments.compare.compare`; single-agent rates use Wilson 95% intervals.
  - **Outcomes:** from the harness columns success / partial / lost / truncated. These partition every episode (checked on the headline CSVs).
  - **Footnotes:** each one is placed below the lowest axes element, so it cannot overlap.
  - **Missing inputs:** a missing file raises `MissingData`, and `all` reports the figure as skipped.
- **Figures made, each opened and checked for overlap:** headline_outcomes, paired_differences, exp5_lambda, generalization, cost_vs_performance, model_error, signal_validation, training_curves. `results/figures/CAPTIONS.md` has one finding-sentence caption per figure, with map counts and source CSVs.
- **Skipped: accuracy_vs_decision.** The per-member planner CSVs (val, 100 maps, 6 members) are saved, but the per-member model error `results/exp4_model_eval_members.csv` (rows d_r1_m0..m2 and d_r2_m0..m2 on model_val / planner_learned) was never produced. The round-2 shifted rows d_r2_m1/m2 have no matching per-member planner runs.
- `tests/test_plots.py` (4 tests): every figure on synthetic data in a temp folder; `analysis.plots` does not import torch; a missing file is named; the Wilson interval. **Full pytest: 177 pass.**

**Found while plotting:**
- **On val_large, lam = 1's both-escape gain is not significant on its own:** +3.0, CI [−2.7, 8.7]. The both-die cut is: −6.0, CI [−10.9, −1.1]. The adoption rule (+3 points or more and both die not higher) was met exactly at its threshold. The figure title now says which CI excludes 0.
- On test_large, Exp 5 − Exp 4 both die is −4.2 with a CI upper bound at 0.0 (borderline). Both escape (+5.2, CI [0.7, 9.7]) is the significant result.
- **A\* and v3 test_large ran with 4 workers, Exp 4/5 and Q-learning with 1,** so ms per decision is not measured under the same load (noted in the figure).
- **The signal-validation CSV has no error-AUROC within the "near zombie" and "before damage" subsets.** It has the AUROC of u for those events. The figure plots what is saved and says so. There are no grid10 rows (only model_val, more_zombies, infection_2p).
- The model_val Phase C rows for round 2 have member 0 only (no d_r2_m1/m2), so the member markers appear only on the shifted configs.

**Next:** the report and slides. Optional, user decision: the per-member model evaluation (about 1 min, torch) to make accuracy_vs_decision.

---

## 2026-12-03 (late): Q-learning seeds verified (no new runs)
**Checked; no training, evaluation or code change:**
- **Artifacts:**
  - Q-tables: `checkpoints/qlearning/default_seed{0,1,2}.pkl`. Seed 0 was trained 2026-11-24, seeds 1 and 2 on 2026-11-30.
  - Learning curves: `results/exp2_qlearning_curve_default_seed{0,1,2}.csv`, 79 points each, episodes 0-15,500 of the curriculum counter, stages no_hazards -> zombies -> infection -> full.
  - Evaluation CSVs: `results/exp2_qlearning_default_{val_large,test_large}_seed{0,1,2}.csv`.
  - 3-seed curve figure: `results/figures/exp2_learning_curve.{png,svg}` (`python -m analysis.plots curve`: thin line per seed, thick mean, min-max band; legend "n=3 seeds").
  - Not part of Exp 2: `demo_quick_seed3.pkl`, `checkpoints/qlearning/sweep/` and `results/exp1_qlearning_default_test_seed0.csv` (the early 100-map test run).
- **Same settings for every seed:** the `meta.args` stored in the three checkpoints are identical except `run_seed` (0/1/2). That is curriculum on, 7000 episodes, alpha 0.2 decaying to 0.02 (decay 0.02), gamma 0.98, eps 1.0 -> 0.05 over 50% of the run, shaping 10, hint prior 0.5, SHOOT mask on, absorbing key on, `compact_t` features, separate tables. Since seed 0 the Q-learning code (`agents/qlearning_agent.py`, `experiments/train_qlearning.py`) has not changed; `env/state_encoding.py` only gained new functions.
- **Evaluation:** every CSV comes from `run_benchmark` (which calls `harness.evaluate()`). Each has `checkpoint` = its own seed's file, `agent_seed` = k, `condition` = default, and exactly the split's seeds: 300 val_large and 500 test_large, the same seed sets as the A\*, v3, Exp 4 and Exp 5 CSVs (checked).

| split | seed 0 | seed 1 | seed 2 | mean ± std (n = 3) |
|---|---|---|---|---|
| val_large both escape | 12.7% | 12.0% | 9.7% | 11.4 ± 1.6% |
| val_large both die | 49.7% | 52.7% | 50.0% | 50.8 ± 1.6% |
| val_large return | -13.76 | -14.74 | -14.73 | -14.41 ± 0.56 |
| test_large both escape | 9.4% | 10.4% | 7.4% | 9.1 ± 1.5% |
| test_large both die | 51.2% | 51.4% | 56.4% | 53.0 ± 2.9% |
| test_large return | -14.80 | -14.61 | -16.77 | -15.39 ± 1.20 |

(std across the 3 seeds, ddof = 1.)

**Missing:** nothing. The docs already described the 3 seeds (the 2026-11-30 Exp 2 entry, the status board and the README) as mean and range; the ± std is added here and in the README. Full pytest: 173 pass.

---

## 2026-12-03 (night): Exp 6 follow-ups: Exp 4/5 on grid10, round-2 Phase C
**What ran (nothing committed; no tuning, retraining, planner or model change):**
- **Exp 4 and Exp 5 (lam = 1) on unscaled grid10**, 100 maps. They used the same shifted seeds 3000-3099 as the existing A\* and v3 grid10 runs, so the comparisons are paired. They ran one after the other on 1 worker with nothing beside them, in 20-map chunks with the stop file. Exp 4 took 26 min (403 ms/decision); Exp 5 took 46 min (765 ms/decision). Free memory stayed above 2 GB. CSVs: `results/exp6_exp4_grid10_shifted.csv`, `results/exp6_exp5_grid10_shifted.csv`. `results/exp6_summary.csv` and `results/exp6_paired.csv` were regenerated by `results/scratch/exp6/report.py` (16 summary rows, 15 paired rows).
- **Phase C on the round-2 Model D** (the planners' checkpoints `checkpoints/world_model/d_m{0,1,2}.pt`). It used `experiments/eval_world_model.py` on infection_2p, grid10 and grid10_scaled, with A\* and cheap-planner trajectories, 50 maps, stochastic head; it took 1 min. `eval_world_model.CONDITIONS` gained `grid10_scaled` (same config as the benchmark's; checked). Output: `results/exp4_model_eval_round2_shifted.csv`, a new file. The rows are `d_r2` (3 members, the same method as the round-1 rows: member 0 rolls out, all 3 give the disagreement), `d_r2_m1` and `d_r2_m2` (members 1 and 2 alone, because the planner picks one member per rollout), and `sim_resample` (the floor). The round-2 model_val reference rows are in `results/exp4_model_eval_round2.csv`.
- Full pytest: 173 pass.

**grid10 (unscaled), paired on 100 maps (both escape points ± SE [95% CI], maps won only by each side, one-sided p; then both die):**

| | both escape | both die | return |
|---|---|---|---|
| A\* | 42% | 8% | 4.0 |
| real-sim v3 | 63% | 12% | 9.1 |
| Exp 4 learned | 33% | 29% | -3.5 |
| Exp 5 lam = 1 | 42% | 23% | 0.4 |

- Exp5 - Exp4: **+9.0 ± 5.1 [-1.1, 19.1]**, 18 vs 9, p 0.061; both die -6.0; return +3.9 [-0.1, 7.9].
- Exp5 - A\*: 0.0 ± 6.4, 20 vs 20; both die +15.0; return -3.5 [-8.3, 1.3].
- Exp4 - A\*: -9.0 ± 6.4, 16 vs 25; both die +21.0; return -7.4 [-12.4, -2.4].
- Exp5 - v3: **-21.0 ± 5.4 [-31.5, -10.5]**, 6 vs 27; both die +11.0.
- v3 - A\*: +21.0 ± 6.2, p 0.001 (unchanged from the evening entry).

**Reading:**
- **On a bigger grid at default density, the learned planners keep their 8x8 standing.** Exp 4 trails A\* (-9 here, -5.8 on test_large) and Exp 5 ties it (0 here, -0.6 on test_large). The disagreement penalty gives its largest gain so far (+9, p 0.06), with fewer deaths. The penalty was calibrated on 8x8 and transfers.
- **So the grid10_scaled collapse (4-5%) comes mainly from the extra zombies and the harder game, not from grid size.** A\* also falls to 9% there. The learned planners' gap to A\* in both die is similar on the two 10x10 configs (+15 to +21 here, +15 to +16 scaled).
- **The gap to the real simulator stays large:** about 21-22 points on test_large and on grid10.

**Phase C, round-2 Model D (50 maps; ranges are over the A\* and cheap-planner trajectories; floor = `sim_resample`):**

| condition | k=1 surv match | k=1 reward MAE (floor) | k=8 return MAE (floor) | k=1 disagreement | Spearman(dis, err) |
|---|---|---|---|---|---|
| model_val (8x8) | 0.994-0.995 | 0.26-0.37 (0.10-0.17) | 3.06-3.95 (2.86-3.75) | 0.052-0.071 | 0.25-0.42 |
| infection_2p | 0.989-0.992 | 0.33-0.47 (0.14-0.28) | 3.51-4.55 (3.31-4.66) | 0.066-0.092 | 0.21-0.40 |
| grid10 | 0.991-0.996 | 0.57-0.70 (0.10-0.22) | 4.50-5.29 (3.43-4.36) | 0.086-0.107 | 0.33-0.34 |
| grid10_scaled | 0.984-0.991 | 0.48-0.71 (0.17-0.30) | 4.14-5.71 (4.34-5.64) | 0.155-0.199 | 0.24-0.35 |

- **Positions transfer everywhere (0.98-1.00).** The errors that grow are in reward and zombies:
  - One-step reward MAE is 3-6x the floor on 10x10.
  - k=1 zombie F1 is 0.53-0.57 vs a floor of 0.62-0.67.
- Over 8 steps the model is near the floor except on grid10 (about +1 return MAE). The floor itself is high on grid10_scaled because the game is more random there.
- **Round 2 is better than round 1 on the shifted configs.** On grid10, k=8 return MAE is 4.50-5.29 vs 5.51-5.53, and one-step reward MAE is 0.57-0.70 vs 0.71-0.85.
- **Members 1 and 2 are close to member 0:** k=8 return MAE within about ±0.8, k=1 position within ±0.006. So the member-0 rows stand for the trajectory-sample ensemble.
- **The ensemble disagreement grows with the shift:** about 1.5x model_val on grid10 and about 3x on grid10_scaled. With the 8x8 scale, the lam = 1 penalty is therefore much larger in absolute terms on grid10_scaled, where it did not help (+1.0), than on grid10, where it helped most (+9.0).

**Correction to the evening entry:** its Phase C paragraph quoted round-1 rows. The round-2 numbers above replace them for the planners' model; the conclusions are unchanged (positions hold, reward and zombie errors grow).

**Next:** the report, slides and plots (generalization-gap figure from `results/exp6_summary.csv`). Exp 6 is complete.

---

## 2026-12-03 (evening): Exp 6 generalization runs done
**What ran (nothing committed; no tuning, retraining, planner, model or env change):** 100 maps per agent and config on the `shifted` seeds 3000-3099, via `results/scratch/exp6/run.sh AGENT CONFIG [WORKERS]` (20-map chunks, `--resume`, stop file `results/scratch/exp6/STOP`). The order was infection_2p (all four agents, finished first), then grid10_scaled (all four), then grid10 (A\* and v3). The torch jobs ran one at a time on 1 worker; v3 ran on 2 workers beside them, so **its ms/decision and the learned planners' ms are inflated**. The memory stop line was lowered from 2 GB to 500 MB by the user at the start (free memory was 2.2 GB with nothing running); it never came near. Outputs: `results/exp6_{astar,v3,exp4,exp5}_{config}_shifted.csv`. The summary and paired tables are `results/exp6_summary.csv` and `results/exp6_paired.csv`, from `results/scratch/exp6/report.py`.

**Results (100 maps each; both escape / both die / mean return):**

| config | A\* | real-sim v3 | Exp 4 learned | Exp 5 lam = 1 |
|---|---|---|---|---|
| infection_2p | 35% / 17% / 0.4 | 43% / 29% / -0.3 | 30% / 45% / -7.6 | 34% / 43% / -6.1 |
| grid10_scaled | 9% / 56% / -14.9 | 15% / 42% / -10.0 | 4% / 71% / -20.3 | 5% / 72% / -20.0 |
| grid10 | 42% / 8% / 4.0 | 63% / 12% / 9.1 | – | – |

**Paired (same maps within a config; `experiments.compare`; diff in both-escape points ± SE [95% CI], maps won only by each side, one-sided sign-test p; then both-die diff):**

| config | Exp5 - Exp4 | Exp5 - A\* | Exp4 - A\* | v3 - A\* | Exp5 - v3 |
|---|---|---|---|---|---|
| infection_2p | +4.0 ± 4.5 [-4.8, 12.8]; 12 vs 8, p 0.25; die -2 | -1.0 ± 5.8; 16 vs 17; die +26 | -5.0 ± 5.0; 10 vs 15; die +28 | +8.0 ± 5.6 [-3.0, 19.0]; 20 vs 12, p 0.11; die +12 | -9.0 ± 5.7; 12 vs 21; die +14 |
| grid10_scaled | +1.0 ± 2.7; 4 vs 3; die +1 | -4.0 ± 3.5; 4 vs 8; die +16 | -5.0 ± 3.3; 3 vs 8; die +15 | +6.0 ± 4.2 [-2.3, 14.3]; 12 vs 6, p 0.12; die -14 | **-10.0 ± 3.9 [-17.6, -2.4]**; 3 vs 13; die +30 |
| grid10 | – | – | – | **+21.0 ± 6.2 [8.8, 33.2]**; 32 vs 11, p 0.001; die +4 | – |

Return differences follow both die: the learned planners lose 5-8 return to A\* on both shifted configs (CIs exclude 0), and v3 gains +5.0 on grid10_scaled and +5.1 on grid10.

**Generalization gap (both escape). The maps differ between columns, so this is unpaired; read it as a rough level, not a paired effect:**

| agent | default (test_large seeds 5000-5099) | infection_2p | grid10_scaled | grid10 |
|---|---|---|---|---|
| A\* | 58% | 35% | 9% | 42% |
| real-sim v3 | 74% | 43% | 15% | 63% |
| Exp 4 learned | 49% | 30% | 4% | – |
| Exp 5 lam = 1 | 57% | 34% | 5% | – |

The default column is the first 100 test_large maps, which are easier than the full 500 (A\* 58% vs 47.0%; v3 74% vs 68.4%; Exp 4 49% vs 41.2%; Exp 5 57% vs 46.4%).

**Reading:**
- **infection_2p (8x8, infection spreads twice as fast):** every agent drops 15-31 points. The ranking is unchanged: v3 > A\* ≈ Exp 5 > Exp 4. Exp 5 keeps a positive but non-significant edge over Exp 4 (+4.0, p 0.25; the test_large effect was +5.2 on 500 maps, and 100 maps cannot resolve that size). The learned planners' main loss is deaths: both die 43-45% vs A\* 17% and v3 29%. The model was trained at the default infection rate, so it under-predicts the spread.
- **grid10_scaled (5 zombies, 130 steps):** the rule (constant zombie density, steps scaled with route length) makes the game much harder for everyone. A\* reaches 9% and dies on both survivors in 56% of maps; v3 reaches 15%. The learned planners collapse to 4-5% with 71-72% both die. Exp 5 does no better than Exp 4 (+1.0). The disagreement penalty, calibrated on 8x8, does not rescue the 10x10 zero-shot model. Floor effect: with 4-15% both escape, the differences between agents are small in points, so return and both die carry more of the comparison.
- **grid10 (unscaled, 3 zombies, 100 steps):** zombie density is lower than on 8x8, so it is easier on deaths (A\* 8% both die vs 12% on default) but longer. v3 keeps its full lead over A\* (+21.0, p 0.001; the same size as on test_large, +21.4). It times out on 6% of maps (100 steps on longer routes).
- **The real simulator generalizes best.** Its edge over A\* holds or grows in deaths on grid10_scaled (-14 both die). The learned planners lose most where the dynamics change (infection_2p, both die +26-28 vs A\*) and where the map is bigger and denser.

**Model error (Phase C, `results/exp4_model_eval.csv`, round-1 Model D, stochastic head, 50 maps; the planners use round-2 D, which Phase C did not re-evaluate):**
- **One-step survivor-position match stays at 0.99** in every condition: model_val 0.995, infection_2p 0.988-0.990, grid10 0.989-0.994 (grid12 0.990-0.995).
- **The errors grow in what the planners score:**
  - k = 8 return MAE: 3.1-4.0 on model_val vs 3.5-4.6 on infection_2p and 5.5 on grid10.
  - One-step reward MAE on grid10: 0.71-0.85, vs 0.28-0.35 on 8x8.
  - k = 8 zombie F1 on grid10: 0.10-0.14, vs 0.20-0.23 on 8x8.
- So the zero-shot model keeps survivor motion but gets worse at zombies and damage over the horizon. That matches the death-driven losses above.
- grid10_scaled has no Phase C row. It adds zombies beyond the training distribution (3 on 8x8), so its model error is likely higher than grid10's.

**Measured ms/decision (from the CSVs, inflated where jobs overlapped):**
- infection_2p: A\* 0.4, v3 355 (2 workers beside torch), Exp 4 439, Exp 5 642.
- grid10_scaled: A\* 0.6, v3 461, Exp 4 518, Exp 5 776.
- grid10: A\* 0.6, v3 383.

**Next:** report, slides and plots (a generalization-gap figure from `results/exp6_summary.csv`). Optional, user decision: a grid10 run for Exp 4 and Exp 5 (unscaled, 2 × about 25-40 min) to separate the grid-size effect from the zombie-density effect, which grid10_scaled mixes; a Phase C row for round-2 D on grid10_scaled.

---

## 2026-12-03: Exp 6 prep: grid10_scaled config, 10x10 test, timing (no benchmark run yet)
**What changed (nothing committed; no planner, model or env-rule change):**
- `experiments/run_benchmark.py` CONFIGS: **`grid10_scaled` = `DEFAULT_CONFIG.with_(grid_size=10, n_zombies=5, max_steps=130)`**. The rule was fixed before any result: zombie density per cell is kept (3 x 100/64 = 4.7 -> 5; the 6 zombie slots still fit) and `max_steps` scales with the corner-to-corner route (100 x 18/14 = 129 -> 130). Infection, walls, items and supply drops are unchanged. `grid10` (unscaled) already existed. One line in `docs/interfaces.md` §4.
- `tests/test_rules.py::test_grid10_maps_generate_and_step`: 10x10 maps (both configs, 10 seeds) generate with a reachable exit and the right zombie count, keep the frozen obs shapes, and step to the end within `max_steps`. **173 tests pass.**
- Feasibility (read-only): Model D (fully convolutional, receptive field 29 cells), the learned backend, A\*, MPC v3 and Q-learning have no fixed grid size. Phase C already evaluated Model D zero-shot on grid10 (survivor-position match 0.99-1.00).
- Maps: all Exp 6 runs use the `shifted` split (seeds 3000-3099, 100 maps). The map generator depends on the config, so the maps differ between configs but are the same for every agent within a config. Fixed settings: Exp 4 = round-2 Model D, trajectory-sample ensemble, N=200, H=8; Exp 5 = the same with lam = 1, beta = 0 and the 8x8 disagreement scale 0.0807; real simulator = v3. No tuning, retraining or planner change.

**Measured ms/decision on grid10_scaled** (`results/scratch/exp6/time_grid.py grid10_scaled`: 12 states, VAL seeds 1000-1003 at steps 0/3/6 reached with A\*, 1 process): A\* 1.0, real-sim v3 456, Exp 4 460, Exp 5 713. On 8x8 they were 0.4-0.8 / 321-421 / 368 / 618.

---

## 2026-12-03 (night): Exp 5 headline on test_large (run once): the penalty beats Exp 4 and ties A\*
**Run:** the adopted config (Exp 4 headline config + JSD disagreement pass, **lam = 1**, beta = 0, 1 worker, agent seed 0), once, on the same 500 test_large maps: `bash results/scratch/exp5/run_variant.sh lam 1 test_large`. 25 chunks, 152 min, no interruption. CSV: `results/exp5_mpc_learned_d_ts_N200_H8_lam1_test_large.csv`. No tuning after. Variant B (shrinkage) was never run; it stays a built, tested and unevaluated option.

| agent (test_large, 500 maps) | both escape | one escapes | both die | time-outs | deaths | steps | ms/decision |
|---|---|---|---|---|---|---|---|
| **Exp 5: learned planner + disagreement penalty (lam = 1)** | **46.4%** | 31.6% | **20.6%** | 1.4% | 0.74 | 29.6 | 618 |
| Exp 4: learned planner (lam = 0) | 41.2% | 32.6% | 24.8% | 1.4% | 0.83 | 29.0 | 368 |
| A\* | 47.0% | 40.2% | 12.8% | 0.0% | 0.66 | 20.1 | 0.8 |
| real-sim planner v3 | 68.4% | 22.8% | 6.0% | 2.8% | 0.36 | 32.0 | 421 |

Paired (`experiments.compare`, same 500 maps):
- **vs Exp 4 (lam = 0):** both escape **+5.2 ± 2.3 points, 95% CI [0.7, 9.7]**; 79 maps won only by Exp 5, 53 only by Exp 4; one-sided sign test **p = 0.015**. Both die -4.2 ± 2.1, CI [-8.4, -0.0]; deaths -0.09, CI [-0.17, -0.02]; return +2.33, CI [0.52, 4.14]; steps +0.5 (n.s.).
- **vs A\*:** both escape **-0.6 ± 2.9, CI [-6.2, 5.0]** (101 vs 104 maps, p(Exp 5 > A\*) = 0.61), a tie. Exp 4 was -5.8, CI [-11.3, -0.3]. Both die +7.8, CI [3.4, 12.2]; return -1.41, CI [-3.52, 0.70]; time-outs +1.4; steps +9.5.
- **vs real-sim v3:** both escape **-22.0 ± 2.6, CI [-27.1, -16.9]** (42 vs 152 maps; p(Exp 5 > real-sim) = 1.0). Both die +14.6, CI [10.8, 18.4]; return -9.82; steps -2.4.

**Reading:** the val_large gain (+3.0, CI including 0) held up on unseen test maps: +5.2 points both escape over the Exp 4 learned planner, with the CI excluding 0. Deaths dropped as intended (both die 24.8% -> 20.6%). The penalty closes about a fifth of the gap to the real-simulator planner (27.2 -> 22.0 points), and turns "slightly worse than A\*" (-5.8) into a tie (-0.6). It still dies far more often than A\* or the real simulator. Step 4 explains part of this: the disagreement flags model error only moderately (AUROC about 0.7), and it is weak exactly in the episodes that end with both dead. The cost is +250 ms/decision (618 vs 368).

**Next:** Exp 6 (generalization on the shifted configs). Optional: variant B as an ablation on val_large; the zombie-move calibration fix from Step 0 (needs an Exp 4 rerun, user decision).

---

## 2026-12-03: Exp 5 Step 4: does u flag model error? (no benchmark runs)
**What:** `results/scratch/exp5/signal_check.py` -> `results/exp5_signal_validation.csv`. From every state of recorded trajectories, the real executed actions for the next L = min(8, steps left) are rolled out by the ensemble: one member per row, the game's reward rule, the same JSD and scale as the planner, median-normalised u. This is compared with the real continuation. Divergence D = survivors on a wrong final cell + sum of |hp error| + |return error|. "Big error" = |return error| >= 2 or any hp error. The rollouts are batched over roots (18 s instead of about 1 h). The batched loop uses the backend's own pieces (`model.step`, `event_reward`, `step_disagreement`); against a one-at-a-time run on the A\* source it gives AUROC 0.69 vs 0.71 and Spearman 0.35 vs 0.27, with different member and noise draws. 172 tests pass.

| states (default config unless named) | n | Spearman(u, D) | AUROC u -> big error | u near zombie / elsewhere | AUROC u -> near zombie | u damage within 3 / none | AUROC u -> damage within 3 |
|---|---|---|---|---|---|---|---|
| A\* trajectories, WM_VAL maps | 1089 | 0.35 | 0.69 | 1.02 / 0.82 | 0.60 | 0.98 / 0.87 | 0.55 |
| real-sim cheap planner, WM_VAL maps | 1784 | 0.45 | 0.74 | 1.04 / 0.81 | 0.61 | 1.04 / 0.85 | 0.59 |
| learned planner (round-1 D), WM_VAL maps | 1576 | 0.38 | 0.69 | 1.10 / 0.86 | 0.60 | 1.16 / 0.87 | 0.61 |
| learned planner, val_large both-die episodes | 2164 | 0.19 | 0.62 | 1.07 / 1.04 | 0.51 | 1.07 / 1.05 | 0.49 |
| more_zombies: A\* / real-sim planner | 949 / 1623 | 0.38 / 0.36 | 0.75 / 0.72 | 0.94 / 1.13 ; 1.12 / 1.13 | 0.40 / 0.50 | 1.03 / 0.94 ; 1.12 / 1.13 | 0.55 / 0.50 |
| infection_2p: A\* / real-sim planner | 933 / 1902 | 0.48 / 0.35 | 0.75 / 0.67 | 1.15 / 0.95 ; 1.18 / 0.84 | 0.58 / 0.66 | 1.12 / 0.95 ; 1.06 / 0.89 | 0.59 / 0.57 |

**Reading:** u is a moderate signal of model error. Spearman with the real divergence is 0.35-0.45, and AUROC for a big error is 0.69-0.74 on unselected default-config states. The AUROC holds on the two shifted configs (0.67-0.75), where median u also rises (about 1.0-1.1 vs 0.87-0.92). u is higher near zombies (AUROC about 0.60) and before real damage (0.55-0.61). That fits the val_large result: the penalty mainly cut deaths. It is weak inside the learned planner's own both-die episodes (AUROC 0.62 for big error, about 0.5 for near zombie and damage). A likely reason (not tested): there the errors are ones the ensemble members share, which disagreement cannot flag. This would fit Step 0, where the deaths were predicted at about 0.68 and were not blind spots. Under more_zombies, u is not higher near zombies (AUROC 0.40-0.50): with more zombies, "near" is common and the disagreement is high everywhere.

---

## 2026-12-02: Exp 5 part 2: lam chosen, two val_large runs, lam = 1 adopted (paused before the signal check)
**What changed (nothing committed; no change to env rules, rewards or the Exp 4 models):**
- **Faster disagreement pass:** `LearnedDynamics` now records (state, action, sampled next state, live) per step for each trajectory-sample group. It then runs the JSD pass once over all N rows (`_jsd_pass`), so each member does one forward per step on all rows instead of one per group. Rollouts are untouched. New test: a row's u does not depend on the other rows in the batch (`test_batched_jsd_pass_is_row_independent`). Cost: **+148 ms/decision** (429 -> 577 on 24 val_large roots), down from +522; 615-633 ms/decision measured in the val_large runs.
- `results/scratch/exp5/run_variant.sh KIND VALUE SPLIT` runs the headline config plus the disagreement pass and `lam=` or `beta=`. It is chunked and resumable (20 maps per chunk); stop it cleanly with `results/scratch/exp5/STOP`. Output: `results/exp5_mpc_learned_d_ts_N200_H8_{lam1,lam2}_val_large.csv` (the Exp 4 files are untouched).
- `results/scratch/exp5/lam_diag.py` (lam diagnostic) and `results/scratch/exp5/signal_check.py` (Step 4, written, **not run yet**).
- Tests: `tests/test_uncertainty.py` (15) passed after the batching change. The full suite (171) last passed before it; run the full `pytest` first thing when resuming.

**Step 3a: lam diagnostic** (50 roots sampled from the headline planner's own trajectories on val_large seeds 4000-4009, 200 sequences and one future per root, scored once): u (median-normalised) p5 0.07, p25 0.62, median 1.01, p75 1.39, p95 2.40, max 9.2. Within-root std of u: median 0.51; the gap between the best and second-best score: median 0.55. The chosen first action changes in **16% / 18% / 18% / 22%** of roots at lam 0.5 / 1 / 2 / 4. All values are in the 10-25% band, so the middle one, **lam = 1** (one score point per median disagreement), ran first.

**Step 3b: val_large (300 maps, same seeds as Exp 4; headline config + JSD pass, 1 worker):**

| agent (val_large) | both escape | one escapes | both die | time-outs | deaths | steps | ms/decision |
|---|---|---|---|---|---|---|---|
| Exp 4 learned planner (lam = 0, control, not rerun) | 45.0% | 26.3% | 26.0% | 2.7% | 0.81 | 28.6 | 383 |
| **Exp 5, lam = 1** | **48.0%** | 30.0% | **20.0%** | 2.0% | 0.72 | 28.9 | 633 |
| Exp 5, lam = 2 | 47.7% | 26.0% | 23.0% | 3.3% | 0.75 | 30.2 | 615 |
| A\* | 44.0% | 42.0% | 14.0% | 0.0% | 0.70 | 19.5 | 0.4 |
| real-sim planner v3 | 68.3% | 19.7% | 9.0% | 3.0% | 0.40 | 34.7 | 390 |

Paired (`experiments.compare`, same 300 maps):
- **lam = 1 vs lam = 0:** both escape **+3.0 ± 2.9, CI [-2.7, 8.7]** (43 vs 34 maps, p = 0.18); both die **-6.0 ± 2.5, CI [-10.9, -1.1]**; deaths -0.09, CI [-0.18, -0.00]; return +2.36, CI [0.15, 4.57]; steps +0.2.
- lam = 1 vs A\*: both escape +4.0 ± 3.9, CI [-3.6, 11.6] (74 vs 62 maps); both die +6.0, CI [0.4, 11.6]; steps +9.3.
- lam = 1 vs real-sim v3: both escape -20.3 ± 3.2, CI [-26.7, -14.0] (23 vs 84 maps); both die +11.0.
- lam = 2 vs lam = 0: both escape +2.7 ± 3.1, CI [-3.3, 8.7]; both die -3.0 ± 2.7, CI [-8.3, 2.3]; time-outs +0.7.
- lam = 2 vs lam = 1: both escape -0.3 ± 2.3; both die +3.0 ± 2.2.

**Decision (adoption rule fixed beforehand):** the second run was allowed because lam = 1 gained >= 2 points and cut both die by >= 3, and it went higher (lam = 2) because lam = 1 helped. lam = 2 fails the rule (+2.7 < 3). **lam = 1 meets it (+3.0 >= 3 and both die down 6.0) and is the better of the two, so variant A with lam = 1 is the Exp 5 headline.** Caveat for the report: it passes the threshold exactly, and the both-escape CI includes 0. The clear effect is on deaths (both die -6.0, CI excludes 0), which is the gap the penalty targeted. Variant B (shrinkage) was not run.

**Step 0 recap** (2026-12-01 entry): the model under-predicts damage near zombies by 2-7 points on unselected states, and is calibrated elsewhere. The deaths are mostly not blind spots: at the decision before a death the model predicted damage with probability 0.68, and only 3.7% of cases were below 0.2. No calibration fix was applied.

**Resume here (paused by the user before Step 4):**
1. Run the full `pytest` (it must pass).
2. Step 4: `.venv/Scripts/python results/scratch/exp5/signal_check.py`, then optionally `... signal_check.py more_zombies`. It writes `results/exp5_signal_validation.csv`: Spearman and AUROC of u against the imagined-vs-real divergence, and u near zombies and before damage. No benchmark runs.
3. Step 5: test_large **once** with lam = 1: `bash results/scratch/exp5/run_variant.sh lam 1 test_large` (about 2.6 h on 1 worker; stop cleanly with `results/scratch/exp5/STOP`). Then `experiments.compare` vs the Exp 4 learned planner (`exp4_mpc_learned_d_ts_N200_H8_default_test_large.csv`), A\* (`exp3_astar_default_test_large.csv`) and real-sim v3 on the same 500 maps. No tuning after.
4. Then the README test row, the status board and Exp 6.

---

## 2026-12-01: Exp 5 part 1: danger calibration, disagreement measure, penalty and shrinkage (no runs)
**What changed (nothing committed; no benchmark run, no test_large, no change to env rules, rewards, Exp 4 models or checkpoints):**
- `world_model/uncertainty.py`: u_t = generalized Jensen-Shannon divergence across the K members (mean KL of each member to the mixture). Every member predicts its categorical heads on the same imagined state and action; the hp and evac heads condition on the shared sampled next state. Model D heads: survivor next cell, zombie slot [shot, 5 moves], hp change, evacuation, new infection per clean cell. JSD is averaged over the entities of each head, then over the heads present. The next state still comes from one member per row (trajectory sampling), so the measure never changes a rollout.
- `LearnedDynamics(dis_measure="jsd" (default) | "variance", dis_gamma, dis_scale)`: `disagreement[i] = sum_t gamma^t u_t / dis_scale` (gamma = the planner's 0.98). `"variance"` is the old Exp 4 measure. `MPCLearnedAgent` uses `DIS_SCALE["d"] = 0.0807`, the median u_i of 20,000 sampled sequences (v3 sampler, N=200, H=8) at 100 root states the learned planner visited on WM_VAL maps (`results/scratch/exp5/dis_scale.py`; p25 0.049, p75 0.112, p95 0.180). So lam = 1 costs one score point per median disagreement.
- Variant A (penalty): `score_i -= lam * u_i` (existing `lam`). Variant B (confidence shrinkage, `MPCAgent(beta=...)`; a WIMLE-inspired adaptation, not their method): `c_i = exp(-beta * u_i)`, `score_i' = b + c_i * (score_i - b)`, where b is the score of the exit-hint baseline sequence (`baseline_sequence`: root hint, then hint tokens) rolled out by the same backend under the same future. Both default to 0. With beta = 0 the old code path runs unchanged. `lam` or `beta` > 0 without the disagreement pass raises an error. New CSV columns: `beta`, `wm_dis_measure`, `wm_dis_scale`.
- `tests/test_uncertainty.py` (14 tests): u = 0 for identical members and > 0 for different ones; the JSD grows with disagreement and reaches log K at maximum; entity and head masking; shapes; `dis_scale` scales u without changing the rollout; lam = 0 and beta = 0 give scores and decisions identical to the Exp 4 path (pass off); the penalty subtracts exactly lam * u; shrinkage with identical members is a no-op; no mutation of the live env (clone, get_state and reseed are forbidden). **171 tests pass.** Also checked: val_large seeds 4000-4002 replayed with the new code and the headline config match the Exp 4 CSV.
- **Cost of the disagreement pass:** 372 -> 894 ms/decision (**+522 ms**, 24 WM_VAL root states, headline config, 1 GPU process). Each trajectory-sample group runs all 3 members (stage 1 + stage 2) on its rows at every step. Speed-up option, not done: step the 3 groups in lockstep so the pass runs once on all N rows.

**Step 0, danger calibration** (`results/scratch/exp5/danger_calib.py` -> `results/exp5_danger_calibration.csv`; round-2 Model D, ensemble mean, 30 sampled next states per start point; truth = hp drops; steps with a medkit pickup are excluded). Predicted damage probability vs the actual damage rate for survivors within 2 tiles of a zombie (ECE in brackets):

| states | k = 1 | k = 2 | k = 3 | adjacent, k = 1 |
|---|---|---|---|---|
| WM_VAL transitions (all policies) | 0.35 vs 0.39 (0.04) | | | 0.64 vs 0.71 (0.07) |
| learned planner, WM_VAL maps (round-1 D trajectories) | 0.27 vs 0.30 (0.07) | 0.23 vs 0.25 | 0.22 vs 0.25 | 0.60 vs 0.67 (0.15) |
| real-sim cheap planner / A\*, WM_VAL maps | 0.20 vs 0.22 / 0.24 vs 0.26 | 0.19 vs 0.18 / 0.23 vs 0.23 | 0.19 vs 0.16 / 0.21 vs 0.21 | 0.62 vs 0.68 / 0.53 vs 0.56 |
| learned planner, val_large both-die episodes (78, replayed; all match the CSV) | 0.39 vs 0.48 (0.09) | 0.35 vs 0.44 | 0.32 vs 0.42 | 0.66 vs 0.81 (0.15) |

- **Shape:** the model under-predicts damage near zombies. The 0.3-0.5 bin is hit 64-79% of the time and the 0.5-0.7 bin 78-85%; the 0.7-1.0 bin is calibrated. Some adjacent cases predicted below 5% are hit 6-20% of the time. Away from zombies it is calibrated: near infection 0.15 vs 0.15, safe 0.03 vs 0.04. The imagined rollout (argmax hp) gives the same numbers as the soft hp head, so the error comes from where the model puts zombies (move head), not from the hp head. The both-die rows are selected on bad outcomes and overstate the gap; the unselected learned-planner rows show it at 2-7 points.
- **(c) Training data:** round 1 has 29,637 survivor-steps within 2 tiles of a zombie (11,644 adjacent) in 54,220 transitions, with a damage rate of 0.40. Round 2 has 5,686 (1,759 adjacent) in 13,901, rate 0.32. Near-contact data is not scarce.
- **(d) Decision before the first death** (78 val_large both-die episodes): for the dying survivor and the action chosen, the model predicted damage with mean probability **0.68**. Only **3 of 81 (3.7%)** were below 0.2. One and two decisions earlier, 5.1% and 5.5% of the damaged survivors were below 0.2. So the deaths are mostly not model blind spots: the model expected the hit, and the planner took it anyway. Possible reasons, not tested: no safer option, the score's trade-off, or the argmax over 200 sequences each scored on a single sampled future.
- **Verdict:** a moderate, one-sided under-prediction near zombies, not severe miscalibration. Smallest fix, **not applied** (it would force an Exp 4 rerun): one temperature/bias scalar on the zombie-move head, fitted on WM_VAL NLL. Temperature scaling of the hp head would not help: its soft and argmax outputs already agree.

**Next (Exp 5 part 2, waiting for the user):** choose two lam values (and beta, if B is tried) on about 50 root states from val_large / model-val. Then two val_large runs under the adoption rule: paired both-escape gain >= 3 points over the existing lam = 0 run (`exp4_mpc_learned_d_ts_N200_H8_default_val_large.csv`) **and** both die not higher. Budget note: the pass more than doubles ms/decision (about 0.9 s), so a val_large run takes about 2 h on 1 worker unless the lockstep speed-up is done first. Then Exp 6.

---

## 2026-11-30 (night): Exp 4 headline on test_large (run once)
**Run:** the fixed headline config (trajectory-sample ensemble over round-2 Model D members 0-2, N=200, H=8, v3 rules, event reward + kill rule, lam = 0, disagreement pass off, 1 worker, agent seed 0) on the 500 test_large maps, once, with no tuning after: `bash results/scratch/exp4/val_large_ts.sh test_large` (the script now takes the split; clean stop via `results/scratch/exp4/STOP`). 25 chunks, 89 min, no interruption. CSV: `results/exp4_mpc_learned_d_ts_N200_H8_default_test_large.csv` (same 500 seeds as the A\* and real-sim v3 CSVs, checked). Report: `results/scratch/exp4/headline_test.py`.

| agent (test_large, 500 maps) | both escape | one escapes | both die | time-outs | deaths | steps | ms/decision |
|---|---|---|---|---|---|---|---|
| **learned planner, Model D** | **41.2%** | 32.6% | 24.8% | 1.4% | 0.83 | 29.0 | 368 (1 worker) |
| real-sim planner v3 | 68.4% | 22.8% | 6.0% | 2.8% | 0.36 | 32.0 | 421 (4 workers) |
| A\* | 47.0% | 40.2% | 12.8% | 0.0% | 0.66 | 20.1 | 0.8 |

Paired (`experiments.compare`, same maps):
- learned vs A\*: both escape **-5.8 ± 2.8 points, 95% CI [-11.3, -0.3]**; 86 maps won only by the learned planner, 115 only by A\*; one-sided exact sign test p(learned > A\*) = 0.98, p(A\* > learned) = 0.024. Both die +12.0 ± 2.3; return -3.74, CI [-5.89, -1.59]; steps +8.9.
- learned vs real-sim v3: both escape **-27.2 ± 2.6 points, CI [-32.2, -22.2]**; 33 vs 169 maps; p(real-sim > learned) < 1e-22. Both die +18.8 ± 2.0; return -12.15, CI [-14.05, -10.25]; steps -3.0.

**Reading:** on val_large the learned planner tied A\* (+1.0 ± 3.7); on test_large it is slightly worse (-5.8 ± 2.8, the CI just excludes 0). Learning the model costs most of the real-simulator planner's lead (68.4% -> 41.2%), mainly through deaths (both die 24.8% vs 6.0%). It runs at a similar cost per decision (368 vs 421 ms). Exp 5 (disagreement penalty) targets exactly these model errors.

---

## 2026-11-30 (later): crash-safe run_benchmark; Exp 4 headline config on val_large
**What changed (nothing committed):**
- `experiments/run_benchmark.py` runs maps in chunks of 20 and saves each finished chunk to `<out>.parts/` at once. `--resume` plays only the missing chunks (a manifest blocks resuming with different settings); `--stop-file PATH` stops cleanly after the chunk in progress (exit code 3). The merged CSV is written at the end and `.parts/` removed. `tests/test_benchmark_resume.py`: a stop followed by `--resume` gives rows identical to an uninterrupted run (A\* and the MPC planner, timing aside); the stop file works; the CLI writes the merged CSV. The chunked runner reproduces `exp1_astar_default_val.csv` exactly, and two GPU runs of the learned planner give identical rows.
- `results/scratch/exp4/budget.sh` replaced by `val_large_ts.sh`: only the fixed headline config. It skips a finished run and resumes a partial one; to stop cleanly, create `results/scratch/exp4/STOP`. Report: `results/scratch/exp4/headline_rule.py`.
- The user dropped the 2 GB free-memory stop rule (it stopped this run three times). Claude Code's own memory guard ended the run's wrapper once at 12/15 chunks; the benchmark process kept running and finished.

**Headline config (fixed by the user):** trajectory-sample ensemble, round-2 Model D, N=200, H=8, event reward + kill rule, lam = 0, 1 worker. CSV: `results/exp4_mpc_learned_d_ts_N200_H8_default_val_large.csv` (300 maps, seeds 4000-4299).

| agent (val_large, 300 maps) | both escape | one escapes | both die | time-outs | deaths | steps | ms/decision |
|---|---|---|---|---|---|---|---|
| **learned planner, Model D** | **45.0%** | 26.3% | 26.0% | 2.7% | 0.81 | 28.6 | 383 |
| real-sim planner v3 | 68.3% | 19.7% | 9.0% | 3.0% | 0.40 | 34.7 | 390 (4 workers) |
| A\* | 44.0% | 42.0% | 14.0% | 0.0% | 0.70 | 19.5 | 0.4 |

Paired, same maps: learned vs A\* both escape **+1.0 ± 3.7 points, CI [-6.2, +8.2]** (62 vs 59 maps won only by each, p = 0.43); both die +12.0 ± 3.0; steps +9.1. Learned vs real-sim v3 both escape **-23.3 ± 3.3, CI [-29.7, -16.9]** (21 vs 91 maps); both die +17.0 ± 2.7; steps -6.1.

**Reading:** with the learned model the planner ties A\* on both escape. It loses about a third of the real-simulator planner's 24-point lead over A\*, mostly through deaths (both die 26% vs 9%).

**Next:** test_large only when the user says so. Then the per-member accuracy-vs-decision plot, the Model S attempt, the README and interfaces updates.

---

## 2026-11-30: Exp 2 finished, Q-learning with 3 training seeds on val_large and test_large
**What changed (nothing committed):**
- **Seed 0 checked:** its checkpoint stores `--curriculum --episodes 7000 --run-seed 0` with every other flag at its default (features `compact_t`, shaping 10, hint prior 0.5, SHOOT mask, alpha 0.2 with decay 0.02 down to 0.02, gamma 0.98, absorbing key). It was written at 01:17 on 11-24, 13 minutes before the Q-learning code was committed, so it was retrained with the current code under a separate tag. Both Q-tables are bit-identical (20,301 / 20,084 states, same 455,474 env steps) and the curve CSV differs only in `wall_time_s`, so the existing seed 0 is current and was kept. The verification copies are in `results/scratch/qlearning_verify/`.
- **Seeds 1 and 2 trained** the same way (`python -m experiments.train_qlearning --curriculum --episodes 7000 --run-seed 1`, then 2): `checkpoints/qlearning/default_seed{1,2}.pkl`, `results/exp2_qlearning_curve_default_seed{1,2}.csv`. Final greedy on val (100 maps): seed 1 12% / 34% / 54%, seed 2 13% / 39% / 48% (seed 0: 12% / 41% / 45%).
- **Evaluated** through `run_benchmark` (`--agent qlearning --checkpoint ... --agent-seed k --exp exp2`): `results/exp2_qlearning_default_{val_large,test_large}_seed{0,1,2}.csv`. test_large was run only after all three seeds finished training, once each.
- `analysis/plots.py curve`: each seed as a thin line, the mean as a thick line, a min-to-max band; saved as PNG and SVG (`results/figures/exp2_learning_curve.{png,svg}`). Aggregation script: `results/scratch/qlearning_aggregate.py`.
- No change to the Q-learning agent, features, rewards or training settings.

**Results (mean over 3 training seeds, range min-max; A\* on the same maps):**

| split | both escape | one escapes | both die | time-out | return | A\* both escape |
|---|---|---|---|---|---|---|
| val_large (300) | 11.4% (9.7-12.7) | 36.8% (34.3-39.0) | 50.8% (49.7-52.7) | 1.0% (0.7-1.3) | -14.41 (-14.74 to -13.76) | 44.0% |
| test_large (500) | **9.1% (7.4-10.4)** | 37.3% (35.6-38.8) | 53.0% (51.2-56.4) | 0.7% (0.6-0.8) | -15.39 (-16.77 to -14.61) | 47.0% |

Per seed vs A\* (paired over maps, both escape): val_large -31.3 ± 3.4 / -32.0 ± 3.1 / -34.3 ± 3.4 points; test_large -37.6 ± 2.5 / -36.6 ± 2.5 / -39.6 ± 2.3 (maps won only by Q vs only by A\*: 21 vs 209, 20 vs 203, 8 vs 206).

Pooled over the 3 training runs (n = 3, standard error from the spread between runs, 95% t-interval with 2 df):
- val_large: both escape -32.6 points, se 0.9, CI [-36.5, -28.6]; both die +36.8, CI [+32.7, +40.9]; return -18.1, CI [-19.5, -16.7].
- test_large: both escape **-37.9 points, se 0.9, CI [-41.7, -34.1]**; both die +40.2, CI [+32.9, +47.5]; return -20.1, CI [-23.0, -17.1].

**For the report:** Q-learning clearly learns (0% untrained, about 10% both escape on 500 unseen maps, the three seeds within 3 points of each other), but stays far below A\*. Its failures are deaths: half the maps end with both survivors dead, against 13% for A\*. The val (100 map) numbers of 12-18% reported earlier were on the smaller split; test_large is the number to quote.

---

## 2026-11-30: member-variance check, choice rule, timing fix; val_large budget runs paused (resume here)
**What changed (nothing committed):**
- `LearnedDynamics(members=...)` takes a member index (`"0"`, `"1"`, `"2"`), `"all"` (mean ablation) or `"trajectory-sample"`. Trajectory-sample gives each rollout row a member fixed for its whole trajectory, chosen from a stable CRC32 of (seed, the row's actions), so identical rows under the same seed agree and common random numbers stay valid (tested). lam = 0, no penalty.
- **Timing bug fixed:** `cudnn.benchmark` was on, and it re-tuned kernels for every new batch size (sizes change every decision because of de-duplication and trajectory-sample groups). It is now off. Earlier ms/decision numbers include that overhead; decisions were not affected beyond kernel choice.
- `analysis/plots.py accuracy` (model error vs success, min-max error bars across members) and `results/scratch/exp4/accuracy_table.py` are written; they still need the per-member model evaluation (below).
- 153 tests pass.

**Member-variance check (val, 100 maps, N=200, H=8, v3, event reward + kill rule, disagreement off):**

| round | rollout | both escape | deaths | steps |
|---|---|---|---|---|
| 1 | member 0 / 1 / 2 | 52 / 40 / 55% (mean 49, range 15) | 0.67 / 0.79 / 0.61 | 29.9 / 32.2 / 30.9 |
| 1 | trajectory-sample | 39% | 0.84 | 29.2 |
| 2 | member 0 / 1 / 2 | 38 / 53 / 50% (mean 47, range 15) | 0.84 / 0.71 / 0.61 | 29.6 / 30.9 / 33.4 |
| 2 | trajectory-sample | 45% | 0.78 | 29.1 |

Round 2 vs round 1, paired per member: m0 -14.0 ± 6.2, m1 +13.0 ± 6.0, m2 -5.0 ± 6.1. Trajectory-sample vs A\* (46%): round 1 -7.0 ± 6.9, round 2 -1.0 ± 7.2 (25 vs 26 maps). The single-member results are mostly training-seed luck: a 15-point spread between members of the same round.

**Choice rule (fixed before the runs; `results/scratch/exp4/members_report.py`):** round 2 is lower for 2 of 3 members only, and the mean drop is 2.0 points against a largest range of 15, so **round 2 is carried**. Trajectory-sample at 45% is within the 15-point range of the best single member (53%), so **trajectory-sample is the headline policy**.

**ms/decision after the fix (12 bench states, disagreement off):**

| N \ H | single member: 6 / 8 / 10 | trajectory-sample: 6 / 8 / 10 |
|---|---|---|
| 200 | 102 / 141 / 173 | 275 / 367 / 447 |
| 400 | 137 / 182 / 225 | 310 / 371 / 460 |
| 800 | 218 / 277 / 350 | 362 / 462 / 570 |

Real-sim v3: 367 ms (val, 4 workers) / 421 ms (test_large). Trajectory-sample costs about 3x a single member: one batched rollout per member group.

**Budget configs chosen (trajectory-sample, round-2 D; at most 3, val_large only):** A N=400 H=8 (371 ms), B N=800 H=6 (362 ms), C N=200 H=10 (447 ms, about 6% above the real-sim test_large figure; the only H=10 option near budget). Then Model S (member 0, N=200, H=8, event reward + zombie rule) on val_large.

**Paused by the user (about 3-3.5 h on 1 worker):** config A ran about 25 minutes and was stopped; no partial CSVs exist.

**Resume tomorrow, one job at a time, one worker for torch:**
1. `bash results/scratch/exp4/budget.sh` runs A, B, C, then Model S on val_large and skips finished CSVs (about 55 min per D config, about 25 min for S). To stop it, kill the bash script as well as the python process (killing only python makes the script start the next config).
2. Pick the best of A/B/C on val_large both escape; compare with real-sim v3 (`exp3_mpc_v3cand_a_val_large.csv`) and A\* (`exp3_astar_default_val_large.csv`) via `experiments.compare`. Run the chosen config once on test_large with `--exp exp4` (A\* test_large exists: `exp3_astar_default_test_large.csv`). No re-tuning after.
3. Per-member model error for the accuracy-vs-decision plot: `eval_world_model --models d --members 1 --ckpt-pattern <one member's file> --label <d_r1_mK | d_r2_mK> --conditions model_val --policies planner_learned --no-reference --no-disagreement --workers 1 --append --out results/exp4_model_eval_members.csv` for the 6 checkpoints (round 1 in `checkpoints/world_model/d_round1/`), then `python results/scratch/exp4/accuracy_table.py` and `python -m analysis.plots accuracy`.
4. Model S attempt (<= 90 min, one member, longer training, more latent capacity), then README / interfaces / progress.

---

## 2026-11-29 (round 2): data from the learned planner; Model D retrained; planning got worse
**What changed (nothing committed):**
- Round 2: `data/wm_train_round2_default_8x8.npz` has 13,901 transitions (455 episodes on `WM_TRAIN`). It was collected by the learned planner (v3, event reward, kill rule) on the round-1 Model D, which is copied to `checkpoints/world_model/d_round1/`. 1 worker, 23 chunks, 34 min. The collector's `LEARNED_PLANNER` is pinned to `d_round1`.
- Model D members 0/1/2 retrained on round 1 + round 2 (68,121 transitions): best val 2.38 / 2.44 / 2.40 in 3.4 / 3.3 / 4.1 min. They are now `checkpoints/world_model/d_m*.pt`.
- `experiments/eval_world_model.py --policies planner_learned` records trajectories of the learned planner on round-1 D. Before/after rows are in `results/exp4_model_eval_round2.csv`.

**Model error before/after round 2 (WM_VAL maps, stochastic head):**

| trajectories | k | model | surv match | hp MAE | new-inf F1 | zombie F1 | reward MAE | return MAE | term F1 |
|---|---|---|---|---|---|---|---|---|---|
| learned planner | 1 | floor | 0.995 | 0.035 | 0.066 | 0.658 | 0.157 | 0.157 | 0.929 |
| | | D round 1 | 0.967 | 0.050 | 0.049 | 0.570 | 0.521 | 0.521 | 0.622 |
| | | D round 2 | **0.990** | 0.045 | 0.055 | 0.593 | 0.350 | 0.350 | **0.940** |
| learned planner | 8 | floor | 0.830 | 0.734 | 0.333 | 0.281 | 1.001 | 3.197 | 0.535 |
| | | D round 1 | 0.779 | 0.764 | 0.312 | 0.186 | 1.361 | 4.329 | 0.388 |
| | | D round 2 | 0.802 | 0.801 | 0.342 | 0.224 | 1.229 | 3.492 | 0.542 |
| cheap planner / A\* | 1-8 | D r1 vs r2 | unchanged within noise (see CSV) | | | | | | |

**Go/no-go (val, 100 maps, N=200, H=8, v3, event reward + kill rule):** round-2 D gets 38% both escape, 38% one escapes, 22% both die, 2% time-outs, 0.84 deaths, 29.6 steps, 136 ms/decision. Paired: vs round-1 D (52%) **-14.0 ± 6.2, CI [-26.1, -1.9]** (13 vs 27 maps); vs A\* -8.0 ± 6.6; vs real-sim -25.0 ± 6.1. CSV: `results/exp4_mpc_learned_d_r2_default_val.csv`.

**Rank correlation (50 held-out roots, top-10):** round 1 +0.28 (true score of its top-10 5.89); round 2 +0.22 (5.27).

**Reading:** round 2 makes one-step predictions on planner-visited states much better (termination F1 0.62 -> 0.94), yet planning gets worse. Not yet known: whether this is training-seed variance of the single member that rolls out (member 0), or a real effect of the data mix. Open decision: which Model D goes into the budget/headline steps.

---

## 2026-11-29 (late night): kill rule and Model S zombie-count rule; go/no-go rerun
**What changed (nothing committed):**
- **Kill rule** (shared event reward, both models): `events_from_states(..., actions)` caps imagined kills at the number of survivors that fire (active, SHOOT, ammo >= 1; the game allows at most one kill per shot). It never binds on real data (the exact-reward test passes with and without actions).
- **Zombie-count rule** (Model S decoding, `LearnedDynamics(zombie_rule=True)`, default): the next zombie count is the previous count minus those kills, kept as the highest-logit floor cells (`ModelS.decode_state(..., zombie_count)`). It is the same kind of state-consistency rule as Model D's zombie-move validity rule. Phase C numbers are the raw models (no rule). CSV column `wm_zombie_rule`.
- New test: with no shot, no imagined kill, and Model S's zombie count never changes. 152 tests pass.

**Go/no-go on val (100 maps, N=200, H=8, v3, 1 worker, disagreement off, event reward):**

| agent | both escape | one escapes | both die | time-outs | deaths | steps | ms/decision |
|---|---|---|---|---|---|---|---|
| A\* | 46% | 40% | 14% | 0% | 0.68 | 20.9 | 0.4 |
| real-sim v3 | 63% | 25% | 8% | 4% | 0.42 | 35.6 | 367 |
| **Model D + kill rule** | **52%** | 29% | 19% | 0% | 0.67 | 29.9 | 143 |
| Model D, no kill rule (earlier) | 46% | 31% | 22% | 1% | 0.76 | 29.5 | 147 |
| **Model S + kill + zombie-count rules** | **13%** | 29% | 57% | 1% | 1.44 | 26.0 | 156 |
| Model S, no rules (earlier) | 10% | 18% | 72% | 0% | 1.62 | 31.0 | 154 |

Paired both escape: D vs A\* +6.0 ± 6.3 (23 vs 17 maps, p = 0.21); D vs real-sim -11.0 ± 6.0 (13 vs 24); D vs D-without-kill-rule +6.0 ± 3.1 (8 vs 2, p = 0.055). S vs A\* -33.0 ± 5.5 (4 vs 37); S vs real-sim -50.0 ± 5.4 (2 vs 52); S fixed vs S unfixed +3.0 ± 4.4 (both die -15.0 ± 6.4). CSVs: `results/exp4_mpc_learned_{d_events_killrule,s_events_zrule}_default_val.csv`.

**Caution:** the 100-map val split has now been used for several go/no-go decisions, so these numbers are tuning numbers. The headline comparison stays on val_large / test_large as agreed.

---

## 2026-11-29 (night): game reward as one shared function; event reward for the learned planner
**What changed (nothing committed):**
- `env/rewards.py`: `step_outcome(...)` is the step-9 reward/termination rule as one pure function. `OutbreakEnv.step` calls it. No value or rule changed: 9,487 recorded transitions over 9 configs are bit-for-bit identical (rewards, flags, state hashes); the A\* val CSV and 10 real-sim v3 val maps reproduce exactly; `tests/test_rules.py` checks it against a verbatim copy of the old code on 5,000+ transitions.
- `LearnedDynamics(reward="events")` is the new default: imagined reward and termination come from `step_outcome` on the previous and predicted next state, with events rebuilt by `events_from_states` (exact on 5,000+ real transitions, tested). `reward="learned"` keeps the model heads (ablation); the CSV gets a `wm_reward` column. **Deviation from STORM** (which learns its reward): the learned head's errors were exploited by the argmax over 200 sequences.
- 151 tests pass.

**Go/no-go on val (100 maps, N=200, H=8, v3, 1 worker, disagreement off), Model D:**

| agent | both escape | one escapes | both die | time-outs | deaths | steps | ms/decision |
|---|---|---|---|---|---|---|---|
| A\* | 46% | 40% | 14% | 0% | 0.68 | 20.9 | 0.4 |
| real-sim v3 | 63% | 25% | 8% | 4% | 0.42 | 35.6 | 367 |
| Model D, learned reward | 6% | 56% | 35% | 3% | 1.26 | 47.0 | 122 |
| **Model D, event reward** | **46%** | 31% | 22% | 1% | 0.76 | 29.5 | 147 |

Paired both escape: D-events vs A\* 0.0 ± 6.2 (19 vs 19 maps); vs real-sim -17.0 ± 6.0 (11 vs 28); vs D-learned-reward +40.0 ± 5.1 (41 vs 1). D-events has more both-die maps than A\* (+8.0 ± 5.3) and than real-sim (+14.0 ± 4.5), and 8.5 more steps than A\*.

**Model S, event reward** (rerun after a memory stop): 10% both escape, 18% one escapes, 72% both die, 0% time-outs, 1.62 deaths, 31.0 steps, 154 ms/decision. Paired: vs A\* -36.0 ± 5.4 (3 vs 39 maps); vs real-sim -53.0 ± 5.6 (3 vs 56); vs D-events -36.0 ± 5.6 (4 vs 40). CSV: `results/exp4_mpc_learned_s_events_default_val.csv`.

**Rank correlation, 50 held-out roots (one per WM_VAL map; `results/scratch/exp4/rank_corr.py`):** Spearman(learned score, true-simulator score averaged over 8 futures) over the learned planner's top-10 sequences: D +0.29 (positive in 66% of states), S +0.04 (52%). True score of the learned top-10: D 5.78, S 3.80; all 200 sequences 1.35; true top-10 8.97.

**Model S diagnosis (`results/scratch/exp4/s_zombie_diag.py`, same roots and sequences):** zombies vanish in S's imagination. The alive-zombie count drops by 0.51 / 1.04 / 1.16 after 1 / 4 / 8 steps (D: 0.19 / 0.35 / 0.43, mostly real shots). 77% of S's imagined kills happen without a shot (D: 3%). Under the event reward each vanished zombie scores as a kill (+2) and stops doing damage, so S's planner is pulled toward zombies. This is consistent with Phase C (S k=8 zombie F1 0.08 vs floor 0.31). Proposed, not applied: tie the kill event to shots (the rule allows at most one kill per shooter with ammo) and keep S's zombie count to "previous count minus kills" when decoding.

---

## 2026-11-29 (evening): Model D infection fix, Phase D backend, go/no-go on val: NO-GO
**What changed (nothing committed):**
- Model D infection loss is now summed over cells per sample, as Model S does (it was a mean). Retrained D members 0-2 (3.0 / 2.6 / 3.0 min). Old checkpoints are kept in `checkpoints/world_model/d_v1_mean_infection_bce/`; old Phase C rows are relabelled `d_v1_meanbce` in `results/exp4_model_eval.csv`. Now: non-infectable cells get p 0.0001 (was 0.0055); cells with 1 / 2 / 3 infected neighbours get 0.040 / 0.097 / 0.129 (true 0.050 / 0.098 / 0.143). New-infection F1 at k = 4 / 8 is 0.204 / 0.334 vs floor 0.199 / 0.340 (was 0.057 / 0.099); at k = 1 it is 0.044 vs 0.080 (about 0.3 new infections per state, so k = 1 F1 is noisy).
- **Model S deviation, restated:** G = 4 latent groups (x C = 16), not the suggested G = 2. With G = 2 the encoder saturated (max prob 0.991) and reconstructed only about half the survivor cells of 100 states; G = 4 reconstructs all of them.
- Phase D backend:
  - `world_model/rollout.py`: `LearnedDynamics` (one batched forward pass per step, common random numbers through seeded uniforms, root-only reads). Batched torch versions of hint_move / zombie_in_line / reactive_actions, tested identical to the numpy rules on 200 states (with and without cover fire) and on Model S decoded states.
  - `agents/mpc_learned.py`, registered as `mpc_learned`: the same `MPCAgent`, preset v3, backend swapped.
  - ms/decision at N=200, H=8: D 128 / S 146 without the disagreement pass, 349 / 475 with it (real-simulator v3: 421). lam = 0 runs skip the pass; decisions are identical either way (tested). Recorded as the `wm_disagreement` CSV column.
- `experiments/collect_data.py` is crash-safe: chunks go to `<out>.parts/` atomically, `--resume` skips finished ones (a test checks that a stop loses at most the chunk in progress and the resumed data is identical), and torch mixes are capped at 1 worker. Round 2 was stopped by the memory rule (2 workers x 1.4 GB) and not restarted.
- 146 tests pass.

**Go/no-go, original val split (100 maps), N=200, H=8, preset v3, 1 worker, disagreement pass off:**

| agent | both escape | one escapes | both die | time-outs | steps | ms/decision |
|---|---|---|---|---|---|---|
| A\* (`exp1_astar_default_val.csv`) | 46% | 40% | 14% | 0% | 20.9 | 0.4 |
| real-sim planner v3 (`exp4_mpc_v3_truesim_default_val.csv`, new run) | 63% | 25% | 8% | 4% | 35.6 | 367 |
| learned, Model D | 6% | 56% | 35% | 3% | 47.0 | 122 |
| learned, Model S | 6% | 23% | 67% | 4% | 39.6 | 151 |

Paired both-escape: D vs A\* -40.0 ± 5.5 (3 vs 43 maps), S vs A\* -40.0 ± 5.1 (1 vs 41), D vs real-sim -57.0 ± 5.4 (2 vs 59), S vs real-sim -57.0 ± 5.0 (0 vs 57). Real-sim v3 vs A\*: +17.0 ± 6.7.

**Diagnosis (Model D):**
- Not a backend bug. On 18 bench states the learned planner's chosen sequences score, under the true simulator, about as well as sequences chosen by the true simulator under a different random future.
- The failure is closed-loop, through the reward head. Its per-step error is noisy (MAE 0.24 on quiet steps, where the truth is exactly -0.1) and deaths are under-predicted by about 3 points (S: 2.8). Argmax over 200 sequences picks those errors (the optimizer's curse).
- Seed 1000 trace: survivor 1, next to a closed exit, walks into zombies while the score jumps to 35, and dies. Survivor 2 then waits next to the open exit for 30+ steps without evacuating. The model predicts the evacuation correctly (r 9.6, term), but waiting scores about +0.3/step plus the leaf (about 11.8) against 9.6 for leaving; with the true simulator the margin is only about 1 point (8.7 vs 9.9).

**Open / next (team decision):** fix the reward path before any headline run, e.g. compute reward from the predicted events with the env's reward function (or a learned linear head over predicted events), and/or train the reward head with more weight on deaths. Round 2 and Phase E are on hold.

---

## 2026-11-29 (later): Exp 4 Phases A-C: data, two world models, model evaluation
**Scope change (user request):** a categorical-latent world model ("Model S", STORM adapted to a grid game) is now in scope for Exp 4. Requirements §13 and CLAUDE.md are updated; the transformer sequence model stays out of scope. Model D is our variant: a direct CNN with no latent.

**What changed (nothing committed):**
- **Phase A, data.** `experiments/collect_data.py` (headless, spawn workers). Round 1 mix: random 16%, A\* with per-episode epsilon ~ U[0.1, 0.3] 48%, planner with v3 rules at N=32, H=4 (true simulator) 36%. `data/wm_train_default_8x8.npz` holds 54,220 transitions (2,187 episodes) on `WM_TRAIN` seeds, and `data/wm_val_default_8x8.npz` holds 7,446 transitions on `WM_VAL`. `--config` and `--grid-size` flags collect ablation data. New seed constants `WM_TRAIN = TRAIN[:900]` and `WM_VAL = TRAIN[900:]`, outside `SPLITS`. Added dataset fields: `episode_id`, `epsilon`, `surv_pos`, `next_surv_pos`, plus metadata (`docs/interfaces.md` §6).
- **Phase B, models.**
  - `world_model/tensors.py` (batched `TState`, input planes equal to the new `state_encoding.wm_state_planes` / `wm_action_planes`), `dataset.py` (loader; next item maps exclude supply drops), `models.py` and `train.py`.
  - Training is crash-safe: a per-epoch `.json` log, a `_last.pt` state with optimizer and RNG, and `--resume`. The 20-minute cap is per member, and early stopping uses `WM_VAL`.
  - Model D: two stages. Stage 1 predicts next survivor cells (spatial softmax), per-zombie shot-dead flag and 5-way move gathered at the zombie's cell (slot identity kept), and per-cell new infection. Stage 2 is conditioned on the sampled next planes and predicts hp and ammo change, evac, gate, reward (a per-cell map summed, plus bias) and termination. Sampled zombie moves get the env's validity rule (blocked means stay) so states stay consistent. 551k params.
  - Model S: encoder, per-cell latents G=4 x C=16, 1% unimix, straight-through. Dynamics: on one-hot latents + static walls/exit planes + action planes, gives next-latent logits, reward and termination. Decoder gives the state arrays. Loss: recon(s_t) + recon(s_t+1) + reward MSE + termination BCE + 0.5 max(1, KL(sg q || p)) + 0.1 max(1, KL(q || sg p)), KL summed per sample, with the KL weights ramped 0 -> target over the first 20% of the epoch budget. 1.01M params.
  - Deviations from STORM, all documented: no transformer (one-step dynamics on the latent grid), no pixels (a grid-state encoder), no actor-critic (the MPC planner), static map planes fed to dynamics and decoder, G=4 instead of the suggested G=2 (with G=2 the encoder saturated and reconstructed only about half the survivor cells on 100 states; G=4 reconstructs all).
  - Training (RTX 3050): D members 0/1/2 best val 1.234 / 1.281 / 1.335 in 12.7 (partly CPU, resumed after the memory stop) / 2.6 / 4.3 min. S members 0/1/2 best val 12.80 / 12.47 / 12.66, each stopped by the 20-minute cap (about 52 epochs at 22 s) while still improving slowly.
  - Model S reconstruction on WM_VAL (member 0): mode latents pos 1.000, hp 0.990, zombies exact 0.998; sampled latents pos 1.000, hp 0.983, zombies exact 0.970. One-step prior (sampled): pos 0.989, hp 0.882, infection cells 0.992, zombie cells 0.979.
- **Phase C, `experiments/eval_world_model.py` -> `results/exp4_model_eval.csv`** (360 rows): 9 conditions x 2 policies (A\*, cheap planner) x 50 maps, k = 1, 2, 4, 8 open loop, both heads, plus a `sim_resample` reference row (the true simulator with a different random future = the floor any model shares) and ensemble disagreement vs error (Spearman). Trajectories are cached in `results/scratch/exp4_traj/`.
- Tests: `tests/test_world_model.py` (20 tests: data shapes and the terminated/truncated split, drops excluded, plane parity, fully convolutional forward on 8/10/12, deterministic given a seed, overfitting 100 transitions for both models, training smoke, crash-safe resume with KL warm-up, ST sampling, KL = 0 for q = p, decode-encode reconstruction). Full suite: 135 pass.

**Phase C results (model_val, planner trajectories, stochastic head):**

| | k=1 surv | k=1 term F1 | k=1 zombie F1 | k=1 reward MAE | k=8 surv | k=8 hp MAE | k=8 zombie F1 | k=8 return MAE |
|---|---|---|---|---|---|---|---|---|
| sim_resample (floor) | 0.997 | 0.97 | 0.66 | 0.10 | 0.86 | 0.77 | 0.31 | 2.86 |
| Model D | 0.994 | 0.97 | 0.58 | 0.26 | 0.88 | 0.71 | 0.21 | 2.87 |
| Model S | 0.985 | 0.94 | 0.57 | 0.39 | 0.85 | 0.66 | 0.08 | 2.98 |

- One-step survivor match: D 0.994, S 0.985, a gap of 0.01, so Model S stays a full model under the pre-agreed rule (demote it only if the gap is > 0.10). Termination F1 is >= 0.94 for both. Neither is "poor".
- Generalization (k=1 surv / k=4 surv, planner trajectories): every shifted 8x8 config keeps k=1 at 0.97-0.99. k=4 is lowest with more zombies (D 0.87, S 0.86; floor 0.91). Zero-shot 10x10 and 12x12: positions hold (D 0.99-1.00, S 0.98), but reward MAE grows (12x12: D 0.80, S 2.25, floor 0.11). The summed per-cell reward map does not transfer cleanly to bigger grids.
- Disagreement: Spearman with member-0 error is 0.2-0.47 in every condition (positive, moderate). D's disagreement rises with more zombies (0.16 vs 0.06) and on 10x10/12x12 (0.12/0.15); S's rises sharply on 12x12 (2.8-3.0 vs 0.27). Error scales differ between the models, so compare disagreement within a model.

**Open problems:**
- **Model D's infection head is blurry.** It is calibrated on average (mean p 0.0063 vs actual 0.0060), but gives 0.0055 to cells that cannot be infected and 0.012 to cells whose true probability is 0.05. So its new-infection F1 is 0.01 vs the 0.08 floor (Model S: 0.05-0.07). Cause: the infection BCE is a mean over cells, so its gradient is small next to the other terms. Proposed fix: sum it over cells per sample, then retrain D (about 20 min for 3 members).
- Model S loses zombies over long rollouts (k=8 zombie F1 0.08 vs floor 0.31).
- Model S was capped at 20 min per member while still improving.
- Round 2 (data from the planner running on the learned model) needs the Phase D backend, so the before/after model error is not reported yet.

**Next:** decide the D infection fix, then Phase D (`LearnedDynamics`, batched torch rules, parity tests, ms/decision), then round 2 and Phase E.

---

## 2026-11-29: scoreboard on large splits; planner v3 (dynamic exit hint) adopted and tested
**What changed:**
- New splits `val_large` (seeds 4000–4299) and `test_large` (5000–5499), disjoint from all others (`tests/test_seeds.py`). New `experiments/compare.py`: paired difference per metric with se and 95% CI, maps won only by each side, exact one-sided sign test. Documented in `docs/interfaces.md` §9.
- val_large baselines (300 maps): A\* 44.0% both escape, 0% time-outs, 19.5 steps; planner v2 59.3% / 20.7% one escapes / 11.7% both die / 8.3% time-outs, 38.8 steps. Gate: v2 − A\* = +15.3 ± 3.6 points, CI [8.3, 22.3], 84 vs 38 maps.
- Diagnosis of v2 on val_large (`diagnose_failures`): only 48% of survivor-steps made progress (A\* 74%), 19% bumped into a wall, the partner or a zombie (A\* 4%), 17% moved away. Time-outs: 16 of 25 were a lone survivor 6–20 tiles out on a mostly infected map, 7 gate deadlocks. Both-die: mostly zombie deaths at a median 9 tiles from the exit; A\* also failed on 28 of those 35 maps. Cause: every rollout step steered with the exit direction measured once at the root, which is wrong after the first corner.
- Two fixes behind kwargs, default off (v1/v2 reproduce exactly; tested), using only positions, walls and the static `exit_dist`, so the learned backend can apply them:
  - `dynamic_hint`: steps t ≥ 1 sample a hint token (`HINT + tie`) with probability `p_hint`; the rollout resolves it to the move that lowers `exit_dist` from the survivor's current simulated position (`hint_move` / `resolve_hints`).
  - `mask_bumps`: step 0 never samples a move off the grid, into a wall or onto the partner's tile (`bump_mask`).
- val_large, 3 configs (all with `reactive_shoot`):

| config | both escape | one escapes | both die | time-outs | steps | ms | progress / away / wait / blocked | vs v2 (paired) |
|---|---|---|---|---|---|---|---|---|
| v2 | 59.3 | 20.7 | 11.7 | 8.3 | 38.8 | 388 | 48 / 17 / 11 / 19 | — |
| a: dynamic_hint | **68.3** | 19.7 | 9.0 | 3.0 | 34.7 | 390 | 52 / 15 / 11 / 17 | +9.0 ± 3.1, 57 vs 30, p = 0.003 |
| b: mask_bumps | 55.3 | 25.3 | 11.3 | 8.0 | 41.4 | 388 | 50 / 22 / 21 / 3 | −4.0 ± 3.0, 35 vs 47 |
| a + b | 68.7 | 17.7 | 9.7 | 4.0 | 34.4 | 397 | 56 / 19 / 18 / 2 | +9.3 ± 3.1; vs a +0.3 ± 2.8, 36 vs 35 |

- Adoption rule (both escape ≥ v2, and steps −4 or time-outs −3 points, and both-die not worse): a and a+b pass, b fails. a+b is no better than a, so **planner v3 = v2 + `dynamic_hint`** (`preset="v3"`, reproduces config a exactly). Masking bumps only turned bumps into waits and moves away.
- test_large, run once (500 maps): **v3 68.4% / 22.8% / 6.0% both die / 2.8% time-outs**, 32.0 steps, 421 ms; A\* 47.0% / 40.2% / 12.8% / 0%, 20.1 steps. Paired v3 − A\*: both escape **+21.4 ± 2.9 points, CI [15.8, 27.0]**, 168 maps won only by v3 vs 61 only by A\*, p < 0.0001; both die −6.8 points, CI [−10.3, −3.3]; time-outs +2.8 points; steps +11.9.
- CSVs: `results/exp3_{astar_default,mpc_v2_default,mpc_v3cand_a,mpc_v3cand_b,mpc_v3cand_ab}_val_large.csv`, `results/exp3_astar_default_test_large.csv`, `results/exp3_mpc_v3_default_test_large.csv`. Diagnoses in `results/scratch/exp3_diag/` and `results/scratch/exp3_v3/`. 115 tests pass.

**Next:** Exp 4 uses planner v3 with the learned backend; the backend must resolve hint tokens and the reactive shot from its predicted positions (contract in `docs/interfaces.md` §7b).

**Open problems:** v3 is still slower than A\* (32 vs 20 steps) and has 2.8% time-outs (A\* none); 17% of survivor-steps still bump. v3 includes two hand-written rules (A\*'s shot, the exit hint), so the comparison with A\* is planner + domain rules vs A\*, not planning alone. No v3 tuning was done after the test run.

---

## 2026-11-28 (later): planner v2 (reactive rollouts) frozen and evaluated on test
**What changed:**
- `MPCAgent(reactive_shoot=True)`: inside rollouts, an active survivor with ammo and a zombie in its line of fire shoots instead of its sampled action; the same rule is applied to the executed root action. The rule (`mpc_planner.zombie_in_line` / `reactive_actions`) now uses only state arrays and `shoot_range` / `cover_fire`, not `env.shot_target`, so it runs on a learned model's predicted state in Exp 4. It matches the old `shot_target` rule on 200 random states (with and without cover fire).
- Presets: `MPCAgent(preset="v1"|"v2")`, `--agent-kwargs "preset=v2"`. v1 = the defaults; v2 = v1 + `reactive_shoot=True` (N=200, H=8, iters=1, n_futures=1, p_hint=0.5, gamma=0.98, leaf on, w=0.5). A conflicting explicit setting raises. The default is still v1, so every old CSV reproduces. New CSV columns: `preset`, `reactive_shoot`, `leaf_cost`.
- Also built but **not evaluated** (out of scope): `leaf_cost="astar"` (leaf uses A\*'s hazard path cost; A\*'s cost map and goals moved to `astar_agent.hazard_cost_map` / `exit_goals`, which `AStarAgent` calls; A\* val CSV reproduces exactly) and the `RolloutBatch.final_states` field. Step 2b was stopped after 3 minutes with no results.
- 101 tests pass. Contract in `docs/interfaces.md` §7b.

**Val (100 maps).** v2 was selected here; it reproduces exactly through the preset (61 / 26 / 9 / 4).

| Planner | Success | Partial | Lost | Trunc | Return | Steps | Deaths | Kills | ms/dec |
|---|---|---|---|---|---|---|---|---|---|
| v2 (reactive) | 61% | 26% | 9% | 4% | 10.23 ± 17.66 | 35.9 | 0.47 | 2.62 | 445 |
| v1 | 44% | 30% | 19% | 7% | 1.65 ± 20.44 | 37.5 | 0.73 | 2.08 | 608¹ |
| N100 f3 (n_futures, not adopted) | 39% | 26% | 23% | 12% | −2.33 ± 20.87 | 48.9 | – | – | 654 |
| A\* | 46% | 40% | 14% | 0% | 4.2 ± 17.6 | 21 | – | – | 0.4 |

¹ 8 workers sharing the CPU; the others used 4.
Paired on val: v2 vs v1 +17 ± 6 success (26 maps won only by v2, 9 only by v1), lost −10 ± 4; v2 vs A\* +15 ± 7 (32 vs 17).

**Test (100 maps, run once, no tuning after it; `results/exp3_mpc_v2_default_test.csv`, `--workers 4`):**

| Planner | Success | Partial | Lost | Trunc | Return | Steps | Deaths | Kills | ms/dec |
|---|---|---|---|---|---|---|---|---|---|
| **v2** | **57%** | 23% | 10% | 10% | 9.15 ± 18.57 | 39.2 | 0.46 | 2.72 | 391 |
| planner v1 | 36% | 34% | 22% | 8% | −1.27 ± 20.18 | 40.4 | 0.83 | 2.23 | 355 |
| A\* | 50% | 45% | 5% | 0% | 7.72 ± 14.71 | 19.4 | – | – | 0.5 |

Paired on test (± = standard error):
- v2 vs A\*: success **+7 ± 6** (24 maps won only by v2, 17 only by A\*), lost +5 ± 4, return +1.4 ± 2.2. **Higher, but not statistically significant.** v2 also has more both-die maps and more time-outs.
- v2 vs v1: success **+21 ± 5** (26 vs 5), lost −12 ± 5, return +10.4 ± 2.1. Clearly better.
- The val-to-test drop (61% → 57%) is smaller than v1's (44% → 36%).
- Test has now been evaluated twice for Exp 3 (planner v1, then v2), each config once.

**v2 failure diagnosis (val, `results/scratch/exp3_diag/v2_val.json`):**
- Deaths 73 → 47 vs v1; zombie damage among the dead 312 → 170, infection unchanged (80). Gate never opened 26 → 13.
- One-escape games (26): the partner dies en route, from zombies (21 of 26 fatal blows; 117 of 134 damage), median 8 tiles from the exit at t = 19; never after the other escaped, only 3 within 3 tiles of the exit. Not a gate problem.
- Both-die games (9): deaths split evenly between zombies and infection.
- Time-outs (4): 3 are a lone survivor (partner dead) 10-12 tiles from the exit with 74-80% of the map infected; 1 (seed 1084) is a gate deadlock (one survivor on the exit for 77 steps, the partner alive 8 tiles away all game).
- Gate waits are common in wins (33 of 61 with ≥ 5 steps), costing time but rarely the game.

**For the report:** v2 borrows A\*'s shooting rule, so part of the gain is that domain knowledge. The fair claim is "planner v2 beats planner v1 clearly and matches or slightly exceeds A\* (not significant on 100 test maps)".

**Exp 4 / 5 baseline:** `MPCAgent(preset="v2")`, compared against `results/exp3_mpc_v2_default_test.csv`. The learned backend must implement `rollout(..., reactive_shoot=True)` with the same rule on its predicted states. Nothing committed.

---

## 2026-11-28: planner v2 attempt (stopped by the user after 1 config)
Goal: make the shared planner beat A\* on val. Adoption rule: val success ≥ 49% and paired lost-maps not worse than base.
- **Step 1, `n_futures`:** timed first (single process, H=8): N100 f3 0.48 s, N100 f5 0.80 s, N200 f3 1.07 s, N200 f5 1.55 s (over the limit, skipped). Only **N100 f3** finished: 39% / 26% / 23% / 12% truncated, 48.9 steps, 654 ms (4 workers); paired vs base −5 ± 6 success, +4 ± 5 lost; not adopted. Averaging over futures made the planner *more* cautious (time-outs 7% → 12%), the opposite of hypothesis (a). CSV: `results/exp3_mpc_v2_n100_f3_val.csv`. N100 f5 was killed mid-run (partial output deleted); N200 f3 not run.
- **Step 2, reactive rollouts:** built and tested, not run. `MPCAgent(reactive_shoot=True)`: in rollouts an active survivor with ammo and a zombie in its line of fire shoots; the same rule is applied to the executed root action, so the action taken is the one simulated. Default off; the `Dynamics.rollout` protocol gained `reactive_shoot=False` (the planner only passes it when on). 4 new tests; 89 pass.
- **Resume:** `bash results/scratch/exp3_v2/step1.sh` (skips finished configs) or go straight to `bash results/scratch/exp3_v2/step2.sh 100 3`. Paired comparison: `python results/scratch/exp3_v2/compare.py <csv>`. No defaults changed; Exp 4/5 baseline is still the default `MPCAgent()`. Nothing committed.

---

## 2026-11-27 (later): leaf v2 (`dead_dist="max"`) tried on val, not adopted
**What changed:** `MPCAgent`, `leaf_value` and `score_rollouts` take `dead_dist`. `None` (default, leaf v1) keeps the old scoring exactly; `"max"` (leaf v2) counts a dead survivor at the largest finite `exit_dist` on the map (hp 0), so a dead survivor never scores better than a live one. Evacuated stays d = 0. Recorded as the `dead_dist` CSV column. Five new tests in `tests/test_mpc.py` (v1 regression, hand-built dead/evacuated/alive cases, dead never beats alive at w 0.5/1.5/3). 85 tests pass. No env, reward or default change.

**Val, 100 maps, N=200, H=8, iters=1, p_hint=0.5, gamma=0.98, n_futures=1, `--workers 4`** (CSVs: `results/exp3_mpc_leafv2_w{0.5,1.5,3}_val.csv`). Paired against the val base (leaf v1, w=0.5; `results/scratch/exp3_sweep/base.csv`); ± is the standard error.

| Config | Success | Partial | Lost | Trunc | Return | Steps | ms/dec | Won only by new / base | Δ success | Δ lost |
|---|---|---|---|---|---|---|---|---|---|---|
| base (v1, w 0.5) | 44% | 30% | 19% | 7% | 1.65 ± 20.44 | 37.6 | 608¹ | – | – | – |
| v2, w 0.5 | 45% | 28% | 22% | 5% | 1.51 ± 20.97 | 37.2 | 416 | 1 / 0 | +1 ± 1 | +3 ± 3 |
| v2, w 1.5 | 43% | 37% | 19% | 1% | 1.23 ± 19.00 | 30.5 | 467 | 16 / 17 | −1 ± 6 | 0 ± 4 |
| v2, w 3 | 19% | 35% | 45% | 1% | −10.92 ± 18.72 | 27.1 | 401 | 7 / 32 | −25 ± 6 | +26 ± 6 |

¹ 8 workers sharing the CPU; the v2 runs used 4.

For reference, v1 without the fix: w 1.5 → 37% / 45% / 17% / 1%, w 3 → 14% / 53% / 32% / 1% (2026-11-25).

**Decision: keep leaf v1, w 0.5.** The rule (fixed before the runs): adopt only if val success ≥ 49% and the paired change in lost maps ≤ 0. No config passes, so test was not rerun and `results/exp3_mpc_default_test.csv` (36% / 34% / 22% / 8%) stays the Exp 3 number. Test has been evaluated once.

**What we learned:**
- The loophole was real at w 1.5 (the fix recovers 37% → 43%, within noise of 6 points) but did not cause the w 3 collapse: with the fix, w 3 loses even more maps (45% vs 32%). At w 3 the pull is simply reckless: deaths 1.26/episode and damage 8.2, against 0.73 and 5.2 for base.
- Diagnosis of v2 w 1.5 vs base (`diagnose_failures`, records in `results/scratch/exp3_diag/`): time-outs 7 → 1, infection damage taken by the dead 79 → 56, gate never opened 26 → 20. But zombie damage rose 312 → 343, and episodes with ≥ 5 steps waiting at the closed gate rose 23 → 37: one survivor arrives and waits while the partner is still fighting through. The remaining failures are zombie contact and a trailing partner, which a leaf weight does not fix.
- v2 w 0.5 diagnoses almost exactly like base (5 time-outs, infection 81 / zombies 320 damage among the dead, 23 gate-wait episodes, gate never opened in 27): at w 0.5 the loophole hardly ever decided a plan.

**Exp 4 and 5 baseline:** `MPCAgent(n_samples=200, horizon=8, iters=1, p_hint=0.5, gamma=0.98, n_futures=1, leaf=True, leaf_dist_weight=0.5, dead_dist=None, lam=0)`, i.e. the defaults. Compare against `results/exp3_mpc_default_test.csv` (test) and the val base above.

**Next:** Exp 4 (data collection, world model, learned `Dynamics` backend). Untested ideas for Exp 3, only if time allows: `n_futures` > 1 (averaging out lucky futures), and a gate-coordination term. Nothing committed.

---

## 2026-11-27: Exp 3 final test run
**Chosen config:** N=200, H=8, iters=1, p_hint=0.5, gamma=0.98, n_futures=1, leaf on, leaf_dist_weight=0.5 (spec), lam=0. Best val success (44%, tied with p_hint 0.7). Remaining sweep configs (N 400, iters=3) were skipped after the diagnosis below showed the score, not the search, is the bottleneck.

**Test (100 maps, `results/exp3_mpc_default_test.csv`, `--workers 4`):**

| Agent | Success | Partial | Lost | Truncated | Return | Steps | ms/decision |
|---|---|---|---|---|---|---|---|
| MPC (true dynamics) | 36% | 34% | 22% | 8% | -1.27 ± 20.18 | 40.4 | 355 |
| A\* | 50% | 45% | 5% | 0% | 7.72 ± 14.71 | 19.4 | 0.5 |
| Q-learning (seed 0) | 12% | 41% | 47% | 0% | -13.29 | 31.8 | 0.1 |

- Paired over the same maps, MPC trails A\* by 14 ± 6 points (std. error), so on test the gap is real; on val it was 2 points. MPC wins 14 maps A\* does not, A\* wins 28 that MPC does not.
- Same pattern as val: on the 22 maps both win, MPC takes 30.1 steps vs 19.4.
- 355 ms per decision with 4 workers, under the 0.5 s target.

**Next:** Exp 4 (data collection, world model) reuses this planner and config with a learned `Dynamics` backend; compare against this row. Open: the leaf loophole fix (dead survivor counts with a fixed distance) is a team decision; if adopted, rerun Exp 3 val + test so Exp 4/5 compare against the same score. Shifted configs (Exp 6) not run yet. Nothing committed.

---

## 2026-11-25: Exp 3 true-dynamics MPC built; val sweep paused (resume here)
**Code (nothing committed yet):**
- `agents/mpc_planner.py`: `RolloutBatch`, the `Dynamics` protocol, `TrueSimDynamics`, `score_rollouts` / `leaf_value`, the categorical sampler with CEM refit (`iters` > 1), and `MPCAgent` (registered as `"mpc"`). Identical sequences are rolled out once (under common random numbers they give identical results). `agent.paths` shows the best plan in `watch.py`. Contract in `docs/interfaces.md` §7b.
- `env/outbreak_env.py`: `step(action, build_obs=False)` skips obs and info (they took about 38% of step time). No rule change; equivalence test in `tests/test_rules.py`.
- `env/state_encoding.exit_hint` (public alias of `_exit_hint`).
- `experiments/run_benchmark.py`: `--agent-kwargs "k=v,..."` and `--workers K` (spawn processes, rows sorted by seed, identical to K=1). Adds `workers` plus the agent's `csv_extra` columns (`N, H, iters, lam, p_hint, n_futures, leaf, dynamics`).
- `experiments/time_mpc.py` (ms per decision, N × H grid) and `experiments/diagnose_failures.py` (attributes each death to infection or zombies, counts truncations and gate waits). `scripts/watch.py` takes `--agent-kwargs`.
- `tests/test_mpc.py`: 14 tests. The full suite passes (80 tests).

**ms per decision (single process, 12 fixed states):**

| N \ H | 6 | 8 | 12 |
|---|---|---|---|
| 100 | 142 | 170 | 229 |
| 200 | 239 | 321 | 617 |
| 400 | 576 | 774 | 916 |

What's left is the rule code itself (zombie moves, infection spread), not the planner.

**Val results so far (100 maps):**

| Config | Success | Partial | Lost | Truncated | ms/decision |
|---|---|---|---|---|---|
| MPC base (N=200, H=8, iters=1, p_hint=0.5, leaf on) | 44% | 30% | 19% | 7% | 608 (8 workers sharing the CPU) |
| p_hint 0.3 | 37% | 33% | 17% | 13% | 682 |
| p_hint 0.7 | 44% | 30% | 21% | 5% | 563 |
| leaf off | 41% | 24% | 21% | 14% | 546 |
| H 6 | 42% | 33% | 19% | 6% | 422 |
| H 12 | 38% | 37% | 18% | 7% | 698 |
| N 100 | 39% | 29% | 29% | 3% | 257 |
| A\* | 46% | 40% | 14% | 0% | 0.4 |
| Q-learning | 12-18% | 33-44% | 44-52% | – | – |

Base MPC ties A\* (±5 points on 100 maps). It runs out of time on 7% of maps, where A\* never does. That points to dawdling or a gate deadlock near the exit.

A\* failure diagnosis (`diagnose_failures --agent astar`): 68 deaths. The dead took 318 damage from zombies and 34 from infection; 21 episodes had 5 or more gate-wait steps.

**Failure diagnosis, base config (2026-11-26, `diagnose_failures`, records in `results/scratch/exp3_diag/`):** MPC is too slow, not stuck at the gate.
- On the 24 maps both agents win, MPC takes 29.9 steps vs 19.8 for A\*. It takes less damage (1.6 vs 2.5) and picks up more items (1.8 vs 1.1). Gate opens at step 29 vs 19 on average.
- Over all maps total damage is the same (5.2 each). The slower pace hands the time back to the infection and zombies: MPC's dead took 79 infection damage vs 34 for A\*, and they die later (median t 25 vs 15) and farther from the exit (median 9 tiles vs 6).
- Of the 7 time-outs, 6 are a lone survivor (partner dead) still wandering 7-14 tiles from the exit at t = 100, with 75-85% of the map infected. Only 1 (seed 1035) is a gate deadlock: one survivor waited on the exit for 45 steps while the partner stayed 12 tiles away.
- Likely cause: the score. In the leaf, one tile of progress is worth +0.5, while one hit costs 3 (2 in the leaf, 1 in the reward), so the planner avoids any risk instead of advancing. And an 8-step horizon cannot see that waiting lets the infection grow. More samples or CEM optimize the same objective, so they are unlikely to help.
- The two agents fail on different maps: MPC wins 20 maps that A\* doesn't win, and A\* wins 22 that MPC doesn't.

**Leaf distance weight test (val, 100 maps, N=200, H=8; new `leaf_dist_weight` kwarg, default 0.5 = spec):**

| leaf_dist_weight | Success | Partial | Lost | Truncated | Return | Deaths/ep |
|---|---|---|---|---|---|---|
| 0.5 (base) | 44% | 30% | 19% | 7% | 1.65 | 0.73 |
| 1.5 | 37% | 45% | 17% | 1% | 0.26 | 0.80 |
| 3 | 14% | 53% | 32% | 1% | -8.81 | 1.18 |

A stronger pull removes the time-outs, but success drops and partial escapes rise. Likely reason (inferred, not tested): the leaf excludes dead survivors from the distance term, so a far-away survivor dying removes `w * d` of penalty. At w = 3 and d ≈ 10 that is worth more than the -10 death cost, so the planner stops protecting the trailing survivor. Keep 0.5 unless the leaf is changed (e.g. a dead survivor counts with a fixed distance), which is a team decision because Exp 4/5 reuse the score.

**Resume tomorrow:**
1. (2026-11-26: 7 of 9 done, table above. Claude Code stopped the run for low system memory during N 400, and the partial N 400 output was deleted. Consider `--workers 4` in `sweep.sh` to use less memory.) `bash results/scratch/exp3_sweep/sweep.sh` runs the remaining configs (N 400, and iters=3 with N=100) and skips finished ones. About 5.5 min per config with 8 workers. To stop it, kill the bash script as well as the python processes; stopping only the Python workers lets the script start the next config.
2. `python -m experiments.diagnose_failures --agent mpc --agent-kwargs "<best>" --workers 4` to see whether the truncations are gate deadlocks.
3. Pick the final config, time it with `--workers 4` (target < 0.5 s), and run it once on TEST with `--exp exp3`. Then update the README tables.

---

## 2026-11-24 (later): Q-learning fixed, no change to the game difficulty needed
Resolves the "decision needed" in the entry below: the game stays as it is, and the learners now improve on the full default game.

**Why it never learned (found by reproducing it):**
1. **Credit assignment:** a survivor stopped learning the moment it evacuated or died, so the first survivor out never received the +20 win (or +10 partial) that arrives when the partner finishes. Fix: it keeps learning in an *absorbing* key (see `docs/interfaces.md`) until the team episode ends, bootstrapping from `Q(s', WAIT)`.
2. **Loops and no-ops:** `SHOOT` with no target, and unseen states acted on at random, left greedy policies stuck repeating moves or ping-ponging. Fixes: `SHOOT` masking, and a head start for the exit-hint action in new Q rows and in unseen states.
3. **Noisy values and no time pressure:** constant alpha on a stochastic game, and features that cannot tell "early" from "late" while the infection spreads. Fixes: per-(state, action) alpha decay, and the `compact_t` features (hp bucket + time bucket). On the infection-only game this took greedy success from about 40% to 81%.
4. **Hard exploration:** a random policy dies in about 12 steps on the full game. Fix: `--curriculum` (no hazards, then infection, then zombies, then the full game), keeping the Q-tables between stages.

**Sanity check:** a hand-written policy (follow `exit_hint`, shoot when possible, stand on the exit) wins 100% with no hazards and 30% on the default game, so the game and features are solvable. Parking both survivors one tile from the exit and waiting there deadlocks: they block each other and the gate never opens.

**Results (val seeds, greedy policy, unshaped env reward):** before: 0% success, about 95% both die. After a staged run with 7000 full-game episodes: 15-18% both escape, 33-35% one escapes, 47-52% both die (100 maps, so about ±4 points). The scaled-down CLI smoke run (`--curriculum-scale 0.25 --episodes 2000`) gave 12% / 44% / 44%. A\* gets 46% / 40% / 14%.

**Run it:** `python -m experiments.train_qlearning --curriculum --episodes 7000 --run-seed 0` (then seeds 1 and 2). Expect roughly 6-10 minutes per seed on CPU. Checkpoints and `exp2_*` curves from earlier runs are stale (different features and update rule); regenerate them. 64 tests pass.

**Open:** the plateau is the zombies (most deaths). Ideas: a zombie-distance feature, `--shared-table`, more full-game episodes, tuning the stage lengths. In the report, describe shaping, the curriculum and the hint prior as training-time aids; evaluation uses the unshaped reward.

---

## 2026-11-24: Q-learning (Exp 2), built but blocked on a decision
- **Code:**
  - `agents/qlearning_agent.py`: two independent Q-tables, ε-greedy, save/load.
  - `experiments/train_qlearning.py`: `train()` function and CLI; learning curve every N episodes on `CURVE_EVAL`; env-step counts for sample efficiency; early snapshot for the before/after demo; curriculum support (`agent=`, `eval_cfg=`).
  - `analysis/plots.py curve`: mean ± std learning-curve figure.
  - `run_benchmark.py` / `watch.py` take `--checkpoint`.
  - 8 tests, including a hazard-free regression test that the learners must pass.
- **Compact features** (`state_encoding.q_features_compact`, documented in interfaces.md): the §14 fallback. The spec features (7.5×10⁸ values) left 25–30% of decisions in unseen states; the compact set gives 98% coverage.
- **Bug found and fixed:** a negative shaping potential rewarded standing still, so the greedy policy got stuck walking into walls. It now uses Φ = 1 − dist/area. On a hazard-free map the greedy policy goes from 0% to 85% success in 1.5k episodes.
- **Results on the full game (VAL, 20k episodes, seed 0):** every variant gets 0–1% success, 5–10% partial and 80–94% lost. Variants tried: shaping 0/10/30, ε decay 0.3/0.8, α 0.1/0.2, shared table, spec features, and a curriculum (0 → 1 → 2 → 3 zombies). For comparison, A\* gets 46% / 40% / 14%.
- **Easier game (2 zombies, chase 0.5):** Q-learning reaches 7% / 27% / 57% and is still rising, but A\* reaches 91% / 9% / 0%.
- Sweep logs and curves are in `results/scratch/qlearning_sweep/` (gitignored); the sweep checkpoints are in `checkpoints/qlearning/sweep/`.
- **Decision needed (team):** how to proceed with Q-learning and the game difficulty. Options are listed in the chat of 2026-11-24.

## 2026-11-22: A\* baseline (Exp 1) + watch mode
- `agents/astar_agent.py`: one A\* planner per survivor, replanning every step. Costs: infection +6, tile next to a zombie +4. Walls, zombies and the partner's tile are impassable. If the partner is on the closed exit, the goal becomes the exit's neighbours. A reactive rule shoots whenever a zombie is in its sights. Anti-deadlock: after 2 blocked moves it takes one random legal move. Debug routes are stored in `agent.paths`.
- `agents.make_agent(name)` and the `AGENTS` registry. `scripts/watch.py` lets you watch any agent play itself, with its paths overlaid. `experiments/run_benchmark.py` runs any agent, split and config, and writes `results/exp1_<agent>_<config>_<split>.csv`.
- A\* on val (100 maps): **46% both escape, 40% one escapes, 14% both die**, return 4.2 ± 17.6, about 21 steps, 0.4 ms/decision. Random agent: 0% success.
- Next: run A\* on the test split, the `no_coord` ablation and the shifted configs; Q-learning (P2); data collection (P3).

## 2026-11-22: Survivors can die individually
- **Rule change (spec updated):** the episode now ends only when no survivor is left. A dead survivor stays down as an inert body, and the partner can still escape alone (partial result, +10). Each death costs −10. The original rule is available as `EnvConfig(end_on_first_death=True)`.
- New info and events: `info["partial"]`, `info["dead"]`, `events["deaths"]`. New harness CSV columns: `partial`, `deaths`. Dead survivors are excluded from the grid survivor channel and the Q-features (partner offset becomes 4).
- **Team:** "success" still means both survivors evacuated. Decide whether the report also shows partial escapes.

## 2026-11-22: Visual overhaul
- New `env/render_pygame.Renderer`: pixel-art sprites (from `env/sprites.py`, exported to `assets/`), procedural city tiles, tweened movement, shot tracers, blood decals, damage flashes, floating text, infection spread-in, supply drops, an evacuation animation, a side panel HUD, and win/lose banners.
- `Renderer.draw_board(surface, state, origin)` draws just the map; use it twice for the side-by-side world-model demo.
- Added a headless render smoke test (`tests/test_render.py`).

## 2026-11-22: Scaffold
- Created the repo structure, `pyproject.toml`, `.venv` setup, the full env implementation (pure NumPy), state encodings, the Pygame renderer and play script, a random agent, the eval harness, seed splits, and 34 rule and determinism tests.
- Next: team reviews `docs/interfaces.md`; P1 starts A\*, P2 starts Q-learning, P3 starts `scripts/collect_data.py` and true-dynamics MPC.
