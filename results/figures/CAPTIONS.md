# Figure captions

Made by `python -m analysis.plots all` from saved results only (no benchmark, training, world-model evaluation or torch). PNG at 200 dpi plus SVG. Every figure uses the same colour, marker and hatch per agent: A* orange circle, Q-learning sky-blue square, MPC real simulator (v3) green triangle, learned-model MPC (Exp 4) blue diamond, uncertainty-aware MPC (Exp 5) vermillion inverted triangle (Okabe-Ito palette). Paired differences come from `experiments/compare.py`; single-agent rates carry a Wilson 95% interval.

## headline_outcomes.png
**Caption:** On 500 test maps the real-simulator planner has both survivors escape most often (68.4%). The uncertainty-aware learned planner (46.4%) is level with A\* (47.0%) and ahead of the learned planner without the penalty (41.2%). Q-learning trails far behind (9.1%, with both survivors dying on 53% of maps).
**Maps:** 500 test_large maps (seeds 5000-5499), the same for every agent. Q-learning is the mean of 3 training seeds (3 x 500 episodes).
**Sources:** `exp3_astar_default_test_large.csv`, `exp2_qlearning_default_test_large_seed{0,1,2}.csv`, `exp3_mpc_v3_default_test_large.csv`, `exp4_mpc_learned_d_ts_N200_H8_default_test_large.csv`, `exp5_mpc_learned_d_ts_N200_H8_lam1_test_large.csv`.

## paired_differences.png
**Caption:** Paired by map on the test set:
- v3 beats A\* by +21.4 points of both escape (95% CI [15.8, 27.0]).
- Exp 4 trails A\* by −5.8 (CI [−11.3, −0.3]).
- Exp 5 ties A\* (−0.6, CI [−6.2, 5.0]) but has 7.8 points more both-die maps (CI [3.4, 12.2]).
- Exp 5 improves on Exp 4 by +5.2 (CI [0.7, 9.7]); its both-die change is −4.2, with a CI upper bound at 0.0.
- Exp 5 is still 22.0 points behind v3 (CI [−27.1, −16.9]).

**Maps:** 500 test_large maps, paired.
**Sources:** the four non-Q-learning test_large CSVs above.

## exp5_lambda.png
**Caption:** On 300 validation maps, lam = 1 cut both die by 6.0 points (CI [−10.9, −1.1]) and raised both escape by 3.0 (CI [−2.7, 8.7], not significant on its own). It met the adoption rule fixed before the runs (both escape +3 or more, both die not higher) and was adopted. lam = 2 gave +2.7 / −3.0 and was not adopted.
**Maps:** 300 val_large maps (seeds 4000-4299), the same for every lam.
**Sources:** `exp4_mpc_learned_d_ts_N200_H8_default_val_large.csv` (lam = 0), `exp5_mpc_learned_d_ts_N200_H8_lam1_val_large.csv`, `exp5_mpc_learned_d_ts_N200_H8_lam2_val_large.csv`.

## generalization.png
**Caption:**
- **Every agent drops on the shifted configs.** The real-simulator planner stays on top everywhere.
- **The learned planners lose mostly through deaths.** On infection x2 they have both survivors die on 43-45% of maps vs 17% for A\*.
- **10x10 at the default zombie count:** Exp 5 is level with A\* (42% each), and the penalty gives +9.0 over Exp 4 (paired, CI [−1.1, 19.1], not significant).
- **10x10 scaled (5 zombies):** the game is hard for everyone (A\* 9%, learned planners 4-5%).

Maps differ between groups, so differences across groups are unpaired. Within a group all agents play the same 100 maps. The default group (the first 100 test_large maps) is easier than the full 500 (A\* 58% vs 47%).
**Maps:** 100 per bar. The default group uses test_large seeds 5000-5099; the shifted groups use seeds 3000-3099.
**Sources:** the test_large CSVs above (filtered to the first 100 seeds), `exp6_{astar,v3,exp4,exp5}_{infection_2p,grid10,grid10_scaled}_shifted.csv`, cross-checked against `exp6_summary.csv`.

## cost_vs_performance.png
**Caption:** A\* matches the uncertainty-aware learned planner (47.0% vs 46.4% both escape) at about 1/730 of its compute per decision (0.8 ms vs 618 ms). At a similar cost (about 370-620 ms), only the real-simulator planner turns compute into a clear gain (68.4%). Q-learning is fastest (0.1 ms) but weakest (9.1%).
**Maps:** 500 test_large maps per agent (Q-learning: 3 x 500).
**Note:** A\* and v3 ran with 4 processes in parallel, the others with 1, so the timings are indicative.
**Sources:** as for headline_outcomes (column `ms_per_decision`).

## model_error.png
**Caption:**
- **Positions transfer.** The round-2 world model keeps one-step survivor-position accuracy at 0.98-1.00 on every config, at the floor.
- **Reward prediction degrades.** One-step reward error is 2.3x the irreducible floor on 8x8, 1.9x with doubled infection, and 2.5-4.0x on 10x10.
- **Zombie prediction degrades.** Zombie-cell F1 is 0.54-0.58 vs a floor of 0.63-0.66.
- **The ensemble disagrees more:** 1.3x the 8x8 level with doubled infection, 1.6x on 10x10, 2.9x on 10x10 scaled.
- **The 8-step return error** stays near its (high) floor except on 10x10 (+1.0).

**Maps:** 50 maps per condition, open-loop rollouts on A\* and cheap-planner trajectories. Members 1 and 2 were evaluated on the shifted configs only.
**Sources:** `exp4_model_eval_round2.csv` (model_val; rows d_r2, sim_resample) and `exp4_model_eval_round2_shifted.csv` (rows d_r2, d_r2_m1, d_r2_m2, sim_resample).

## signal_validation.png
**Caption:**
- **The ensemble disagreement u is a moderate signal of model error.** AUROC for a large imagined-vs-real error is 0.67-0.75 on ordinary trajectories, including two shifted configs, with Spearman 0.35-0.48.
- **It is weaker inside the learned planner's both-die episodes** (AUROC 0.62, Spearman 0.19).
- **It is a weak detector of danger events** (being near a zombie, or damage in the next 3 steps: AUROC 0.40-0.66).

**Maps / states:** 50 maps per trajectory source (933-2164 start states per row); the both-die row covers the val_large episodes where both survivors died.
**Source:** `exp5_signal_validation.csv`.

## training_curves.png
**Caption:** The three round-2 Model D members reach their best validation loss at epochs 13-18 (2.38 / 2.44 / 2.40); those checkpoints are kept. Model S, the STORM-style ablation that was dropped, was trained for 54 epochs with its best loss at epochs 50-52. Its loss is a different objective and is not comparable to D's.
**Data:** Model D: 68,121 training / 7,446 validation transitions. Model S: 54,220 / 7,446.
**Sources:** `checkpoints/world_model/d_m{0,1,2}.json`, `checkpoints/world_model/s_m{0,1,2}.json` (field `log`).

## accuracy_vs_decision.png
**Caption:** Across the six single members of the world-model ensemble (rounds 1 and 2), a member's model error does not predict how well the planner using only that member plays. Model error is the 8-step return error on model_val, 3.3-4.3. Both escape is 38-55%, Pearson r = 0.06 and Spearman 0.03; neither is drawn. The member spread within one round is large: 15 points on 100 maps (round 1: 40-55%, round 2: 38-53%), so single-member differences are at noise level (Wilson 95% intervals about ±10 points). The ensemble policy with a random member per rollout reaches 39% (round 1) and 45% (round 2), inside the member range.
**Maps:** 100 val maps (seeds 1000-1099) per planner run, the same for all 8 runs. Model error: 50 model_val maps, open-loop rollouts on the learned planner's trajectories, stochastic head.
**Sources:**
- Model error, members 1-2: `exp4_model_eval_members.csv` (d_r1_m1, d_r1_m2, d_r2_m1, d_r2_m2; new, 2026-12-03).
- Model error, member 0: `exp4_model_eval_round2.csv` (rows d_r1 / d_r2; eval_world_model rolls out member 0 only).
- Planner runs: `exp4_mpc_learned_d_events_killrule_default_val.csv` (round 1, member 0; run before the round-2 retrain), `exp4_mpc_learned_d_r1_m{1,2}_default_val.csv`, `exp4_mpc_learned_d_r2_default_val.csv` (round 2, member 0), `exp4_mpc_learned_d_r2_m{1,2}_default_val.csv`, ensemble `exp4_mpc_learned_d_r{1,2}_ts_default_val.csv`.
