"""Smoke test for the report figures (analysis/plots.py) on small synthetic data in a temp folder.
Needs neither torch nor the real results."""
import csv
import json
import sys

import numpy as np
import pytest

from analysis import plots
from experiments.seeds import TEST_LARGE

OUT_KEYS = ("success", "partial", "lost", "truncated")


def _outcome_csv(path, seeds, rng, p=(0.4, 0.3, 0.25, 0.05)):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, ["seed", "return", "deaths", "steps", "ms_per_decision", *OUT_KEYS])
        w.writeheader()
        for s in seeds:
            k = rng.choice(4, p=p)
            w.writerow({"seed": s, "return": float(rng.normal()), "deaths": int(rng.integers(3)),
                        "steps": int(rng.integers(10, 60)), "ms_per_decision": float(rng.uniform(0.1, 500)),
                        **{key: int(i == k) for i, key in enumerate(OUT_KEYS)}})


def _model_eval(path, conds, models, policies=("astar", "planner")):
    cols = ["model", "members", "head", "condition", "policy", "grid", "maps", "k", "n", "surv_match", "zombie_f1",
            "reward_mae", "return_mae", "disagreement"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for m in models:
            for c in conds:
                for pol in policies:
                    for k in (1, 8):
                        w.writerow({"model": m, "members": 3, "head": "-" if m == "sim_resample" else "stochastic",
                                    "condition": c, "policy": pol, "grid": 8, "maps": 50, "k": k, "n": 100,
                                    "surv_match": 0.99, "zombie_f1": 0.6, "reward_mae": 0.3 * k, "return_mae": 0.5 * k,
                                    "disagreement": 0.07 if (k == 1 and m == "d_r2") else ""})


@pytest.fixture()
def synthetic(tmp_path):
    rng = np.random.default_rng(0)
    rd, ck = tmp_path / "results", tmp_path / "ckpt"
    rd.mkdir()
    ck.mkdir()
    seeds = TEST_LARGE[:120]
    for files in plots.HEADLINE.values():
        for f in files:
            _outcome_csv(rd / f, seeds, rng)
    for f in plots.LAMBDA.values():
        _outcome_csv(rd / f, range(4000, 4060), rng)
    for a in plots.GEN_AGENTS:
        for c in plots.GEN_CONFIGS[1:]:
            _outcome_csv(rd / f"exp6_{a}_{c}_shifted.csv", range(3000, 3040), rng)
    _model_eval(rd / "exp4_model_eval_round2.csv", ["model_val"], ["d_r1", "d_r2", "sim_resample"],
                policies=("astar", "planner", "planner_learned"))
    _model_eval(rd / "exp4_model_eval_members.csv", ["model_val"], ["d_r1_m1", "d_r1_m2", "d_r2_m1", "d_r2_m2"],
                policies=("planner_learned",))
    for f in list(plots.MEMBER_PLANNER.values()) + list(plots.ENSEMBLE_PLANNER.values()):
        _outcome_csv(rd / f, range(1000, 1050), rng)
    _model_eval(rd / "exp4_model_eval_round2_shifted.csv", ["infection_2p", "grid10", "grid10_scaled"],
                ["d_r2", "d_r2_m1", "d_r2_m2", "sim_resample"])
    sig_cols = ["config", "source", "n", "spearman_u_divergence", "auroc_u_big_error", "auroc_u_near_zombie",
                "auroc_u_damage_within3"]
    with open(rd / "exp5_signal_validation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, sig_cols)
        w.writeheader()
        for src in ("model_val_astar", "model_val_planner", "val_large_bothdie_learned", "infection_2p_astar"):
            w.writerow({"config": src.split("_")[0], "source": src, "n": 100, "spearman_u_divergence": 0.3,
                        "auroc_u_big_error": 0.7, "auroc_u_near_zombie": 0.55, "auroc_u_damage_within3": 0.6})
    for kind in ("d", "s"):
        for m in range(3):
            log = [{"epoch": e, "val_loss": 10.0 / (e + 1) + 1} for e in range(12)]
            (ck / f"{kind}_m{m}.json").write_text(json.dumps(
                {"member": m, "best_epoch": 11, "best_val": log[-1]["val_loss"], "n_train": 1000, "n_val": 100,
                 "log": log}))
    return rd, ck, tmp_path / "figures"


def test_all_figures_on_synthetic_data(synthetic):
    rd, ck, od = synthetic
    out = plots.make_all(rd, od, ck)
    made = [k for k, v in out.items() if not str(v).startswith("skipped")]
    assert set(made) == set(plots.FIGURES)
    for name in made:
        assert (od / f"{name}.png").stat().st_size > 1000
        assert (od / f"{name}.svg").exists()


def test_accuracy_vs_decision_reports_missing_member_errors(synthetic):
    rd, _, od = synthetic
    (rd / "exp4_model_eval_members.csv").unlink()
    with pytest.raises(plots.MissingData, match="exp4_model_eval_members.csv"):
        plots.fig_accuracy_vs_decision(rd, od)


def test_plots_module_does_not_import_torch():
    import subprocess
    code = "import sys, analysis.plots; print('torch' in sys.modules)"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "False"


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(plots.MissingData, match="exp3_astar_default_test_large.csv"):
        plots.fig_headline_outcomes(tmp_path, tmp_path / "figs")


def test_wilson_interval():
    lo, hi = plots.wilson(47, 100)
    assert lo < 0.47 < hi and abs(lo - 0.375) < 0.01 and abs(hi - 0.567) < 0.01
    assert plots.wilson(0, 10)[0] == 0.0
