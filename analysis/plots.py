"""Figures for the report, built from SAVED results only (no benchmark, training or torch).

    python -m analysis.plots curve                          # Exp 2 learning curve(s)
    python -m analysis.plots accuracy                       # Exp 4 model error vs planning success (needs
                                                            #   results/exp4_accuracy_vs_decision.csv)
    python -m analysis.plots headline_outcomes              # one subcommand per report figure ...
    python -m analysis.plots all                            # ... or all of them

Report figures (results/figures/<name>.png at 200 dpi, plus .svg):
  headline_outcomes, paired_differences, exp5_lambda, generalization, cost_vs_performance,
  model_error, signal_validation, training_curves, accuracy_vs_decision.
Every figure uses the same colour, marker and hatch per agent (STYLE, colour-blind-safe Okabe-Ito
palette). Paired differences and their CIs come from experiments.compare; single-agent rates carry
a Wilson 95% interval. Outcomes use the harness columns success / partial / lost / truncated
(both escape / one escapes / both die / out of time), which partition every episode.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from experiments.compare import compare  # noqa: E402

FIG_DIR = Path("results/figures")
RESULTS = Path("results")
CKPT_DIR = Path("checkpoints/world_model")
DPI = 200


class MissingData(RuntimeError):
    """A figure needs a file that is not saved; the message says which."""


# ------------------------------------------------------------------ style ---
#: key -> (label, colour, marker, hatch); the order is the order used in every figure
STYLE = {
    "random": ("Random", "#7f7f7f", "x", "--"),
    "astar": ("A*", "#E69F00", "o", ""),
    "qlearning": ("Q-learning (mean of 3 seeds)", "#56B4E9", "s", ".."),
    "v3": ("MPC, real simulator (v3)", "#009E73", "^", "//"),
    "exp4": ("Learned-model MPC (Exp 4)", "#0072B2", "D", "\\\\"),
    "exp5": ("Uncertainty-aware MPC (Exp 5)", "#D55E00", "v", "xx"),
}
SHORT = {"random": "Random", "astar": "A*", "qlearning": "Q-learning", "v3": "v3 (real sim)",
         "exp4": "Exp 4 (learned)", "exp5": "Exp 5 (uncertainty)"}
#: outcome -> (label, colour, hatch): blue = good, red = bad, grey = neither
OUTCOMES = {
    "success": ("both escape", "#08519c", ""),
    "partial": ("one escapes", "#9ecae1", ""),
    "lost": ("both die", "#b2182b", "//"),
    "truncated": ("out of time", "#d9d9d9", ".."),
}
FLOOR_COLOUR = "#bdbdbd"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
})

#: test_large headline files (500 maps each); Q-learning = three training seeds
HEADLINE = {
    "astar": ["exp3_astar_default_test_large.csv"],
    "qlearning": [f"exp2_qlearning_default_test_large_seed{k}.csv" for k in (0, 1, 2)],
    "v3": ["exp3_mpc_v3_default_test_large.csv"],
    "exp4": ["exp4_mpc_learned_d_ts_N200_H8_default_test_large.csv"],
    "exp5": ["exp5_mpc_learned_d_ts_N200_H8_lam1_test_large.csv"],
}
LAMBDA = {0: "exp4_mpc_learned_d_ts_N200_H8_default_val_large.csv",
          1: "exp5_mpc_learned_d_ts_N200_H8_lam1_val_large.csv",
          2: "exp5_mpc_learned_d_ts_N200_H8_lam2_val_large.csv"}
GEN_CONFIGS = ("default", "infection_2p", "grid10", "grid10_scaled")
GEN_LABEL = {"default": "default 8x8\n(first 100 test_large maps)", "infection_2p": "infection x2\n(8x8)",
             "grid10": "10x10\n(3 zombies, 100 steps)", "grid10_scaled": "10x10 scaled\n(5 zombies, 130 steps)"}
GEN_AGENTS = ("astar", "v3", "exp4", "exp5")


# ---------------------------------------------------------------- helpers ---
def _read(path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _need(rd: Path, name: str) -> Path:
    p = Path(rd) / name
    if not p.exists():
        raise MissingData(f"missing {p}")
    return p


def _by_seed(path) -> dict[int, dict]:
    return {int(r["seed"]): r for r in _read(path)}


def _rows(rd: Path, names: list[str], seeds=None) -> list[dict]:
    out = []
    for n in names:
        rows = _read(_need(rd, n))
        if seeds is not None:
            rows = [r for r in rows if int(r["seed"]) in seeds]
        out += rows
    return out


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% interval for a proportion k/n (returned as fractions)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def rates(rows: list[dict]) -> dict:
    """Outcome fractions, their Wilson intervals, mean return and mean ms per decision."""
    n = len(rows)
    out = {"n": n}
    for k in OUTCOMES:
        c = sum(int(float(r[k])) for r in rows)
        out[k] = c / n
        out[k + "_ci"] = wilson(c, n)
    out["return"] = float(np.mean([float(r["return"]) for r in rows]))
    out["ms"] = float(np.mean([float(r["ms_per_decision"]) for r in rows]))
    return out


def _save(fig, od: Path, name: str) -> Path:
    od = Path(od)
    od.mkdir(parents=True, exist_ok=True)
    png = od / f"{name}.png"
    fig.savefig(png, dpi=DPI, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(png.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return png


def _note(fig, text: str, y: float | None = None) -> None:
    """Footnote placed just below the lowest drawn element of any axes (tick labels, x label),
    so it can never overlap them; `y` is ignored (kept for call compatibility)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    low = min(inv.transform(ax.get_tightbbox(r))[0][1] for ax in fig.axes)
    fig.text(0.01, low - 0.015, text, ha="left", va="top", fontsize=7.5, color="#333333", wrap=True)


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


# ------------------------------------------------------ 1 headline_outcomes ---
def fig_headline_outcomes(rd: Path = RESULTS, od: Path = FIG_DIR) -> Path:
    data = {a: rates(_rows(rd, files)) for a, files in HEADLINE.items()}
    agents = list(HEADLINE)
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    y = np.arange(len(agents))[::-1]
    for yi, a in zip(y, agents):
        left = 0.0
        for k, (lab, col, hat) in OUTCOMES.items():
            w = 100 * data[a][k]
            ax.barh(yi, w, left=left, color=col, hatch=hat, edgecolor="white", linewidth=0.6,
                    label=lab if a == agents[0] else None)
            if w >= 5:
                ax.text(left + w / 2, yi, f"{w:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if k in ("success", "lost") else "black")
            left += w
        lo, hi = data[a]["success_ci"]
        ax.text(101.5, yi, f"both escape {_pct(data[a]['success'])}\n95% CI [{100 * lo:.1f}, {100 * hi:.1f}]",
                va="center", fontsize=7.5)
    ax.set_yticks(y, [STYLE[a][0] for a in agents])
    for t, a in zip(ax.get_yticklabels(), agents):
        t.set_color("black")
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of test maps (%)")
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False)
    ax.set_title("The real-simulator planner escapes most often; Exp 5 ties A*; Q-learning trails far behind",
                 pad=24)
    _note(fig, "n = 500 test_large maps per agent (same maps for all agents). Q-learning: mean of 3 training seeds "
               "(3 x 500 episodes; its CI is the Wilson interval of the pooled 1500). Numbers inside bars are %.")
    return _save(fig, od, "headline_outcomes")


# ----------------------------------------------------- 2 paired_differences ---
PAIRS = (("v3", "astar"), ("exp4", "astar"), ("exp5", "astar"), ("exp5", "exp4"), ("exp5", "v3"))


def fig_paired_differences(rd: Path = RESULTS, od: Path = FIG_DIR) -> Path:
    load = {a: _by_seed(_need(rd, HEADLINE[a][0])) for a in ("astar", "v3", "exp4", "exp5")}
    res = [(a, b, compare(load[a], load[b])) for a, b in PAIRS]
    n = res[0][2]["n"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True, gridspec_kw={"wspace": 0.08})
    y = np.arange(len(res))[::-1]
    for ax, key, lab in ((axes[0], "success", "both escape"), (axes[1], "lost", "both die")):
        ax.axvline(0, color="black", lw=0.8)
        for yi, (a, b, c) in zip(y, res):
            m = c[key]
            col, mk = STYLE[a][1], STYLE[a][2]
            ax.errorbar(100 * m["diff"], yi, xerr=[[100 * (m["diff"] - m["ci"][0])], [100 * (m["ci"][1] - m["diff"])]],
                        fmt=mk, color=col, ms=7, capsize=3, lw=1.4)
            ax.text(100 * m["diff"], yi + 0.16, f"{100 * m['diff']:+.1f}", fontsize=7.5, ha="center", va="bottom")
        ax.set_xlabel(f"paired difference in {lab} (percentage points)")
        ax.grid(axis="x", alpha=0.3)
    lim = 36
    axes[0].set_xlim(-lim, lim)
    axes[1].set_xlim(-lim, lim)
    axes[0].set_ylim(-0.6, len(res) - 0.4)
    axes[0].set_yticks(y, [f"{SHORT[a]}  -  {SHORT[b]}\nmaps won only by each: {c['only_a']} vs {c['only_b']}"
                           for a, b, c in res])
    axes[0].set_title("both escape (higher is better)")
    axes[1].set_title("both die (lower is better)")
    fig.suptitle("Paired on the same test maps: v3 beats A*, Exp 5 improves on Exp 4 and ties A*", y=1.02)
    _note(fig, f"n = {n} test_large maps, paired by map. Points: mean difference; bars: 95% CI (normal approximation, "
               "experiments/compare.py). 'won only by': maps where exactly one side had both survivors escape.")
    return _save(fig, od, "paired_differences")


# ------------------------------------------------------------ 3 exp5_lambda ---
def fig_exp5_lambda(rd: Path = RESULTS, od: Path = FIG_DIR) -> Path:
    load = {lam: _by_seed(_need(rd, f)) for lam, f in LAMBDA.items()}
    r = {lam: rates(list(d.values())) for lam, d in load.items()}
    cmp = {lam: compare(load[lam], load[0]) for lam in (1, 2)}
    n = r[0]["n"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), gridspec_kw={"wspace": 0.3})
    lams = list(LAMBDA)
    for k, off in (("success", -0.06), ("lost", 0.06)):
        lab, col, _ = OUTCOMES[k]
        v = np.array([100 * r[l][k] for l in lams])
        lo = v - np.array([100 * r[l][k + "_ci"][0] for l in lams])
        hi = np.array([100 * r[l][k + "_ci"][1] for l in lams]) - v
        axes[0].errorbar(np.array(lams) + off, v, yerr=[lo, hi], fmt="o-" if k == "success" else "s--",
                         color=col, capsize=3, label=lab)
        for x, vv in zip(lams, v):
            axes[0].annotate(f"{vv:.1f}", (x + off, vv), xytext=(6, 5), textcoords="offset points", fontsize=7.5)
    axes[0].set_xticks(lams, ["0\n(Exp 4)", "1\n(adopted)", "2"])
    axes[0].set_xlabel("disagreement penalty lam")
    axes[0].set_ylabel("share of val_large maps (%)")
    axes[0].set_ylim(0, 65)
    axes[0].axvspan(0.75, 1.25, color="#fee391", alpha=0.4, lw=0)
    axes[0].legend(loc="center right", frameon=False)
    axes[0].set_title("rates with Wilson 95% CI")
    ax = axes[1]
    ax.axhline(0, color="black", lw=0.8)
    for k, off, mk in (("success", -0.06, "o"), ("lost", 0.06, "s")):
        lab, col, _ = OUTCOMES[k]
        for lam in (1, 2):
            m = cmp[lam][k]
            ax.errorbar(lam + off, 100 * m["diff"], yerr=[[100 * (m["diff"] - m["ci"][0])], [100 * (m["ci"][1] - m["diff"])]],
                        fmt=mk, color=col, capsize=3, label=lab if lam == 1 else None)
            ax.text(lam + off + 0.08, 100 * m["diff"], f"{100 * m['diff']:+.1f}", fontsize=7.5, va="center")
    ax.axvspan(0.75, 1.25, color="#fee391", alpha=0.4, lw=0)
    ax.set_xticks([1, 2], ["1 (adopted)", "2"])
    ax.set_xlim(0.6, 2.5)
    ax.set_xlabel("disagreement penalty lam")
    ax.set_ylabel("paired difference to lam = 0 (points)")
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("paired difference to lam = 0, 95% CI")
    d1 = cmp[1]
    sig = lambda m: "CI excludes 0" if m["ci"][0] > 0 or m["ci"][1] < 0 else "CI includes 0"
    fig.suptitle(f"lam = 1 cut both die by {-100 * d1['lost']['diff']:.1f} points ({sig(d1['lost'])}) and raised "
                 f"both escape by {100 * d1['success']['diff']:.1f} ({sig(d1['success'])}); adopted under the fixed rule",
                 y=1.02)
    _note(fig, f"n = {n} val_large maps per lam, same maps for every lam (paired). Adoption rule fixed before the runs: "
               "both escape +3 points or more and both die not higher. lam = 0 is the Exp 4 run.")
    return _save(fig, od, "exp5_lambda")


# --------------------------------------------------------- 4 generalization ---
def _gen_rows(rd: Path, agent: str, cfg: str) -> list[dict]:
    if cfg == "default":
        from experiments.seeds import TEST_LARGE
        return _rows(rd, HEADLINE[agent], seeds=set(TEST_LARGE[:100]))
    return _rows(rd, [f"exp6_{agent}_{cfg}_shifted.csv"])


def fig_generalization(rd: Path = RESULTS, od: Path = FIG_DIR) -> Path:
    data = {(a, c): rates(_gen_rows(rd, a, c)) for a in GEN_AGENTS for c in GEN_CONFIGS}
    full_astar = rates(_rows(rd, HEADLINE["astar"]))["success"]
    summ = Path(rd) / "exp6_summary.csv"
    if summ.exists():                                  # cross-check against the saved summary
        for r in _read(summ):
            key = (r["agent"], r["config"])
            if key in data and abs(float(r["both_escape"]) - data[key]["success"]) > 1e-3:
                raise ValueError(f"exp6_summary.csv disagrees with the raw CSV for {key}")
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 6.2), sharex=True, gridspec_kw={"hspace": 0.18})
    x = np.arange(len(GEN_CONFIGS))
    w = 0.2
    for ax, k in ((axes[0], "success"), (axes[1], "lost")):
        for i, a in enumerate(GEN_AGENTS):
            lab, col, mk, hat = STYLE[a]
            v = np.array([100 * data[(a, c)][k] for c in GEN_CONFIGS])
            lo = v - np.array([100 * data[(a, c)][k + "_ci"][0] for c in GEN_CONFIGS])
            hi = np.array([100 * data[(a, c)][k + "_ci"][1] for c in GEN_CONFIGS]) - v
            xs = x + (i - 1.5) * w
            ax.bar(xs, v, w, color=col, hatch=hat, edgecolor="white", linewidth=0.5, label=lab)
            ax.errorbar(xs, v, yerr=[lo, hi], fmt="none", ecolor="black", elinewidth=0.8, capsize=2)
            for xx, vv, hh in zip(xs, v, v + hi):
                ax.text(xx, hh + 1.5, f"{vv:.0f}", ha="center", va="bottom", fontsize=6.5)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("both escape (% of maps)")
    axes[1].set_ylabel("both die (% of maps)")
    axes[1].set_xticks(x, [GEN_LABEL[c] for c in GEN_CONFIGS])
    axes[0].legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False)
    fig.suptitle("Every agent drops on the shifted configs; the real simulator stays on top and the learned "
                 "planners lose mostly through deaths", y=0.995)
    _note(fig, "Maps differ between groups, so differences across groups are unpaired; within a group all agents play "
               "the same 100 maps. n = 100 maps per bar; error bars: Wilson 95% CI. The default group (first 100 "
               f"test_large maps) is easier than the full 500 (A* {_pct(data[('astar', 'default')]['success'])} vs "
               f"{_pct(full_astar)}). Shifted groups use seeds 3000-3099.", y=0.02)
    return _save(fig, od, "generalization")


# ---------------------------------------------------- 5 cost_vs_performance ---
def fig_cost_vs_performance(rd: Path = RESULTS, od: Path = FIG_DIR) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ms = {}
    offsets = {"astar": (8, 6), "qlearning": (8, -4), "v3": (-10, 8), "exp4": (8, -12), "exp5": (-12, 10)}
    for a, files in HEADLINE.items():
        lab, col, mk, _ = STYLE[a]
        r = rates(_rows(rd, files))
        ms[a] = r["ms"]
        lo, hi = r["success_ci"]
        ax.errorbar(r["ms"], 100 * r["success"], yerr=[[100 * (r["success"] - lo)], [100 * (hi - r["success"])]],
                    fmt=mk, color=col, ms=8, capsize=3, label=lab)
        dx, dy = offsets[a]
        ax.annotate(f"{SHORT[a]}\n{_pct(r['success'])}, {r['ms']:.1f} ms" if r["ms"] < 10 else
                    f"{SHORT[a]}\n{_pct(r['success'])}, {r['ms']:.0f} ms",
                    (r["ms"], 100 * r["success"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                    ha="left" if dx > 0 else "right")
    ax.set_xscale("log")
    ax.set_xlim(0.03, 3000)
    ax.set_ylim(0, 85)
    ax.set_xlabel("compute per decision (ms, log scale; mean over all decisions)")
    ax.set_ylabel("both escape on test_large (%)")
    ax.grid(alpha=0.3, which="major")
    ax.set_title(f"A* ties Exp 5 with about {ms['exp5'] / ms['astar']:.0f}x less compute; only the real simulator "
                 "turns compute into success")
    _note(fig, "n = 500 test_large maps per agent (Q-learning: 3 seeds x 500). Error bars: Wilson 95% CI. ms = mean "
               "wall time per decision inside one process; A* and v3 ran 4 processes in parallel (timings slightly "
               "inflated), the others 1, so the values are indicative.")
    return _save(fig, od, "cost_vs_performance")


# ------------------------------------------------------------ 6 model_error ---
ME_CONDS = ("model_val", "infection_2p", "grid10", "grid10_scaled")
ME_LABEL = {"model_val": "model_val\n(8x8)", "infection_2p": "infection x2", "grid10": "10x10",
            "grid10_scaled": "10x10 scaled"}
ME_POLICIES = ("astar", "planner")


def _me_rows(rd: Path) -> list[dict]:
    rows = _read(_need(rd, "exp4_model_eval_round2.csv")) + _read(_need(rd, "exp4_model_eval_round2_shifted.csv"))
    return [r for r in rows if r["policy"] in ME_POLICIES and r["condition"] in ME_CONDS and r["head"] in ("stochastic", "-")]


def _me_val(rows, model, cond, k, key):
    v = [float(r[key]) for r in rows if r["model"] == model and r["condition"] == cond and r["k"] == str(k)
         and r.get(key, "") not in ("", None)]
    return (float(np.mean(v)), min(v), max(v)) if v else None


def fig_model_error(rd: Path = RESULTS, od: Path = FIG_DIR) -> Path:
    rows = _me_rows(rd)
    model_col = STYLE["exp4"][1]
    x = np.arange(len(ME_CONDS))
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.0), gridspec_kw={"hspace": 0.45, "wspace": 0.25})
    fig.subplots_adjust(top=0.85)
    panels = ((axes[0, 0], 8, "return_mae", "(a) 8-step return error (MAE, reward units)"),
              (axes[0, 1], 1, "reward_mae", "(b) one-step reward error (MAE, reward units)"))
    for ax, k, key, title in panels:
        for j, (model, lab, col, hat) in enumerate((("d_r2", "Model D round 2 (member 0)", model_col, ""),
                                                    ("sim_resample", "floor: true simulator, other random future",
                                                     FLOOR_COLOUR, ".."))):
            v = [_me_val(rows, model, c, k, key) for c in ME_CONDS]
            m = np.array([t[0] for t in v])
            err = np.array([[t[0] - t[1] for t in v], [t[2] - t[0] for t in v]])
            xs = x + (j - 0.5) * 0.36
            ax.bar(xs, m, 0.36, color=col, hatch=hat, edgecolor="white", label=lab)
            ax.errorbar(xs, m, yerr=err, fmt="none", ecolor="black", elinewidth=0.8, capsize=2)
        for mi, mk in (("d_r2_m1", "^"), ("d_r2_m2", "v")):
            for ci, c in enumerate(ME_CONDS):
                t = _me_val(rows, mi, c, k, key)
                if t:
                    ax.plot(x[ci] - 0.42, t[0], mk, color="black", ms=4, label=f"Model D member {mi[-1]} (shifted configs only)" if ci == 1 else None)
        ax.set_xticks(x, [ME_LABEL[c] for c in ME_CONDS])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.955), frameon=False, fontsize=7.5)
    ax = axes[1, 0]
    v = [_me_val(rows, "d_r2", c, 1, "disagreement") for c in ME_CONDS]
    m = np.array([t[0] for t in v])
    ax.bar(x, m, 0.5, color=model_col, edgecolor="white")
    ax.errorbar(x, m, yerr=[[t[0] - t[1] for t in v], [t[2] - t[0] for t in v]], fmt="none", ecolor="black", capsize=2)
    for xi, mi, t in zip(x, m, v):
        ax.text(xi, t[2] + 0.004, f"{mi:.3f} ({mi / m[0]:.1f}x)", ha="center", va="bottom", fontsize=7)
    ax.set_ylim(0, m.max() * 1.45)
    ax.set_xticks(x, [ME_LABEL[c] for c in ME_CONDS])
    ax.set_ylabel("one-step ensemble disagreement")
    ax.set_title("(c) ensemble disagreement (3 members, one step)")
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1, 1]
    w = 0.2
    for j, (model, key, lab, col, hat) in enumerate((
            ("d_r2", "surv_match", "survivor position, model", model_col, ""),
            ("sim_resample", "surv_match", "survivor position, floor", FLOOR_COLOUR, ".."),
            ("d_r2", "zombie_f1", "zombie cells F1, model", "#6baed6", "\\\\"),
            ("sim_resample", "zombie_f1", "zombie cells F1, floor", "#e0e0e0", "xx"))):
        mm = [_me_val(rows, model, c, 1, key)[0] for c in ME_CONDS]
        ax.bar(x + (j - 1.5) * w, mm, w, color=col, hatch=hat, edgecolor="white", label=lab)
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticks(x, [ME_LABEL[c] for c in ME_CONDS])
    ax.set_ylabel("one-step accuracy (fraction)")
    ax.set_title("(d) one-step accuracy: positions vs zombies")
    ax.legend(ncol=2, loc="upper center", frameon=False, fontsize=6.8)
    ax.grid(axis="y", alpha=0.3)
    axes[0, 0].set_ylabel("MAE (reward units)")
    fig.suptitle("Positions transfer to new configs; reward and zombie prediction degrade, and the ensemble "
                 "disagrees more", y=0.99)
    _note(fig, "Round-2 Model D (the planners' model), stochastic head, n = 50 maps per condition, open-loop rollouts "
               "on A* and cheap-planner trajectories; bars: mean of the two trajectory sources, error bars: their range. "
               "Members 1 and 2 (markers) were evaluated only on the shifted configs. Floor = the true simulator with "
               "another random future (irreducible error). model_val = held-out 8x8 maps from training seeds.", y=0.03)
    return _save(fig, od, "model_error")


# ------------------------------------------------------- 7 signal_validation ---
SIG_LABEL = {"astar": "A* states", "planner": "cheap-planner states", "planner_learned": "learned-planner states",
             "bothdie_learned": "learned planner, both-die episodes (val_large)"}


def _sig_label(r):
    src = r["source"]
    for k in ("bothdie_learned", "planner_learned", "planner", "astar"):
        if src.endswith(k):
            return f"{r['config']}: {SIG_LABEL[k]}"
    return src


def fig_signal_validation(rd: Path = RESULTS, od: Path = FIG_DIR) -> Path:
    rows = _read(_need(rd, "exp5_signal_validation.csv"))
    labels = [f"{_sig_label(r)}  (n={int(r['n'])})" for r in rows]
    y = np.arange(len(rows))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.4), sharey=True, gridspec_kw={"wspace": 0.16})
    col = STYLE["exp5"][1]
    ax = axes[0]
    ax.barh(y, [float(r["auroc_u_big_error"]) for r in rows], color=col, height=0.6)
    ax.axvline(0.5, color="black", ls="--", lw=0.8)
    ax.set_xlim(0.4, 0.85)
    ax.set_xlabel("AUROC (0.5 = chance)")
    ax.set_title("(a) u flags a large model error")
    ax = axes[1]
    ax.barh(y, [float(r["spearman_u_divergence"]) for r in rows], color=col, height=0.6, hatch="//", edgecolor="white")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlim(0, 0.6)
    ax.set_xlabel("Spearman rank correlation")
    ax.set_title("(b) u vs size of the error")
    ax = axes[2]
    h = 0.32
    ax.barh(y + h / 2, [float(r["auroc_u_near_zombie"]) for r in rows], height=h, color="#6a51a3", label="near a zombie (within 2 tiles)")
    ax.barh(y - h / 2, [float(r["auroc_u_damage_within3"]) for r in rows], height=h, color="#bcbddc", hatch="..",
            edgecolor="white", label="damage in the next 3 steps")
    ax.axvline(0.5, color="black", ls="--", lw=0.8)
    ax.set_xlim(0.3, 0.75)
    ax.set_xlabel("AUROC (0.5 = chance)")
    ax.set_title("(c) u detects danger events")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, fontsize=7, ncol=1)
    for a in axes:
        a.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(y, labels)
    ev = [float(r[k]) for r in rows for k in ("auroc_u_near_zombie", "auroc_u_damage_within3")]
    fig.suptitle("Ensemble disagreement u is a moderate signal of model error (AUROC about 0.7), weaker inside the "
                 f"planner's both-die episodes,\nand weak for danger events (AUROC {min(ev):.2f}-{max(ev):.2f})", y=1.04)
    _note(fig, "Each row: every start state of the recorded trajectories (n = states), 8-step rollouts of the executed "
               "actions under round-2 Model D. Large error = |return error| >= 2 or any health error. Panel (c) is the "
               "AUROC of u for the event itself, not the error AUROC within that subset (that is not saved).")
    return _save(fig, od, "signal_validation")


# --------------------------------------------------------- 8 training_curves ---
def fig_training_curves(rd: Path = RESULTS, od: Path = FIG_DIR, ckpt: Path = CKPT_DIR) -> Path:
    ckpt = Path(ckpt)
    d = [json.loads((ckpt / f"d_m{m}.json").read_text()) for m in range(3) if (ckpt / f"d_m{m}.json").exists()]
    if len(d) < 3:
        raise MissingData(f"missing {ckpt}/d_m{{0,1,2}}.json")
    s = [json.loads((ckpt / f"s_m{m}.json").read_text()) for m in range(3) if (ckpt / f"s_m{m}.json").exists()]
    fig, axes = plt.subplots(1, 2 if s else 1, figsize=(10.0 if s else 5.4, 3.8), squeeze=False,
                             gridspec_kw={"wspace": 0.25})
    mks = ("o", "s", "^")
    greys = ("#0072B2", "#56B4E9", "#000000")
    for ax, runs, name in ((axes[0, 0], d, "Model D (direct CNN), round 2"),) + (
            ((axes[0, 1], s, "Model S (STORM-style latents), ablation, dropped"),) if s else ()):
        for m, run in enumerate(runs):
            ep = [l["epoch"] for l in run["log"]]
            v = [l["val_loss"] for l in run["log"]]
            ax.plot(ep, v, marker=mks[m], ms=3, color=greys[m], lw=1.2, markevery=max(1, len(ep) // 12),
                    label=f"member {run['member']}: best {run['best_val']:.2f} @ epoch {run['best_epoch']}")
            ax.plot(run["best_epoch"], run["best_val"], "*", color=greys[m], ms=13, mec="black", mew=0.6)
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation loss (log scale)")
        ax.set_title(f"{name}\n{runs[0]['n_train']:,} training / {runs[0]['n_val']:,} validation transitions")
        ax.legend(frameon=False, fontsize=7)
        ax.grid(alpha=0.3, which="both")
    fig.suptitle("Model D members converge within about 15-20 epochs (star = best epoch, the checkpoint kept)", y=1.03)
    _note(fig, "Losses of D and S are different objectives and are not comparable across panels. Training stops "
               "after the validation loss has not improved for several epochs. Model S was dropped after Exp 4 "
               "(its planner did worse; zombies vanished in its imagination).")
    return _save(fig, od, "training_curves")


# ---------------------------------------------------- 9 accuracy_vs_decision ---
MEMBER_PLANNER = {("d_r1", 0): "exp4_mpc_learned_d_events_killrule_default_val.csv",   # run before round 2
                  ("d_r1", 1): "exp4_mpc_learned_d_r1_m1_default_val.csv",
                  ("d_r1", 2): "exp4_mpc_learned_d_r1_m2_default_val.csv",
                  ("d_r2", 0): "exp4_mpc_learned_d_r2_default_val.csv",
                  ("d_r2", 1): "exp4_mpc_learned_d_r2_m1_default_val.csv",
                  ("d_r2", 2): "exp4_mpc_learned_d_r2_m2_default_val.csv"}
ENSEMBLE_PLANNER = {"d_r1": "exp4_mpc_learned_d_r1_ts_default_val.csv",
                    "d_r2": "exp4_mpc_learned_d_r2_ts_default_val.csv"}
ROUND_STYLE = {"d_r1": ("round 1", "o", "none", "#56B4E9", "--"), "d_r2": ("round 2", "s", STYLE["exp4"][1], STYLE["exp4"][1], ":")}


def member_errors(rd: Path, k: int = 8) -> dict[tuple[str, int], float]:
    """k-step return MAE of each single member on model_val / learned-planner trajectories, stochastic head.
    Members 1-2: rows d_r?_m1/m2 of exp4_model_eval_members.csv. Member 0: rows d_r1 / d_r2 of
    exp4_model_eval_round2.csv (eval_world_model rolls out member 0 only; the 3 members there feed only the
    disagreement column), identical in method to a single-member run."""
    rows = _read(_need(rd, "exp4_model_eval_members.csv")) + _read(_need(rd, "exp4_model_eval_round2.csv"))
    out = {}
    for rnd, m in MEMBER_PLANNER:
        label = rnd if m == 0 else f"{rnd}_m{m}"
        e = [r for r in rows if r["model"] == label and r["condition"] == "model_val" and r["policy"] == "planner_learned"
             and r["k"] == str(k) and r["head"] == "stochastic"]
        if not e:
            raise MissingData(f"missing model-error row {label} (model_val, planner_learned, k={k})")
        out[(rnd, m)] = float(e[0]["return_mae"])
    return out


def fig_accuracy_vs_decision(rd: Path = RESULTS, od: Path = FIG_DIR) -> Path:
    """Per-member model error (8-step return MAE on model_val, learned-planner trajectories) against the
    both-escape rate of the planner that rolls out only that member (100 val maps). No trend line: the
    points do not support one."""
    err = member_errors(rd)
    succ = {key: rates(_rows(rd, [f])) for key, f in MEMBER_PLANNER.items()}
    ens = {rnd: rates(_rows(rd, [f])) for rnd, f in ENSEMBLE_PLANNER.items()}
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    xlo, xhi = min(err.values()) - 0.35, max(err.values()) + 0.35
    for rnd, (lab, mk, face, col, ls) in ROUND_STYLE.items():
        e = ens[rnd]
        lo, hi = e["success_ci"]
        ax.axhspan(100 * lo, 100 * hi, color=col, alpha=0.10, lw=0)
        ax.axhline(100 * e["success"], color=col, ls=ls, lw=1.2,
                   label=f"{lab} ensemble policy (trajectory sampling): {_pct(e['success'])}")
        for m in range(3):
            r = succ[(rnd, m)]
            y = 100 * r["success"]
            lo, hi = r["success_ci"]
            ax.errorbar(err[(rnd, m)], y, yerr=[[y - 100 * lo], [100 * hi - y]], fmt=mk, mfc=face, mec=col, color=col,
                        ms=8, mew=1.6, capsize=3, label=f"{lab}, single member" if m == 0 else None)
            ax.annotate(f"m{m}", (err[(rnd, m)], y), xytext=(7, 3), textcoords="offset points", fontsize=7.5, color=col)
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(15, 80)
    ax.set_xlabel("member's model error: 8-step return MAE on model_val (reward units; lower = more accurate)")
    ax.set_ylabel("both escape on 100 val maps (%)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=7.5)
    spread = max(100 * (max(succ[(r, m)]["success"] for m in range(3)) - min(succ[(r, m)]["success"] for m in range(3)))
                 for r in ROUND_STYLE)
    ax.set_title("Across ensemble members, model error does not predict planning success: success differs by up "
                 f"to {spread:.0f} points\nbetween members of one round, within the 100-map noise",
                 fontsize=9.5)
    _note(fig, f"n = {succ[('d_r1', 0)]['n']} val maps (seeds 1000-1099) per planner run, the same maps for all 8 runs; "
               "error bars and bands: Wilson 95% CI. Planner: v3 rules, N=200, H=8, event reward, one member rolling "
               "out (or a random member per rollout for the ensemble). Model error: 50 model_val maps, open-loop "
               "rollouts on the learned planner's trajectories, stochastic head. No trend line is drawn.")
    return _save(fig, od, "accuracy_vs_decision")


# --------------------------------------------------------------- legacy ---
def _ref(agent: str, key: str) -> float | None:
    p = Path(f"results/exp1_{agent}_default_val.csv")
    if not p.exists():
        return None
    return float(np.mean([float(r[key]) for r in _read(p)]))


def learning_curve(pattern: str, out: str | Path, title: str = "Independent Q-learners: team learning curve") -> Path:
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no curve files match {pattern!r}")
    runs = [_read(f) for f in files]
    n = min(len(r) for r in runs)
    ep = np.array([float(r["episode"]) for r in runs[0][:n]])

    def stack(key):
        return np.array([[float(row[key]) for row in r[:n]] for r in runs])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, ref_key, label in (
        (axes[0], "eval_success", "success", "Team success rate (both escape)"),
        (axes[1], "eval_return", "return", "Team return"),
    ):
        y = stack(key)
        m = y.mean(0)
        for k, row in enumerate(y):            # each training seed, thin
            ax.plot(ep, row, color="#3b82f6", lw=0.7, alpha=0.35, label="single seed" if k == 0 else None)
        ax.plot(ep, m, color="#3b82f6", lw=2, label=f"Q-learning mean (n={len(runs)} seeds)")
        ax.fill_between(ep, y.min(0), y.max(0), color="#3b82f6", alpha=0.15, lw=0, label="min to max")
        if key == "eval_success":
            p = stack("eval_partial").mean(0)
            ax.plot(ep, p, color="#f59e0b", lw=1.5, ls="--", label="one escapes (partial)")
        for agent, col in (("astar", "#16a34a"), ("random", "#9ca3af")):
            v = _ref(agent, ref_key)
            if v is not None:
                ax.axhline(v, color=col, ls=":", lw=1.5, label=f"{'A*' if agent == 'astar' else agent} (val)")
        ax.set_xlabel("training episodes")
        ax.set_title(label)
        ax.grid(alpha=0.3)
        if key == "eval_success":
            ax.set_ylim(-0.02, 1.02)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle(title)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    fig.savefig(out.with_suffix(".svg"))       # vector copy for the report
    plt.close(fig)
    return out


def accuracy_vs_decision(path: str | Path, out: str | Path, x_key: str = "model_error",
                         x_label: str = "model error: |k=4 return error| on learned-planner states",
                         title: str = "World-model accuracy vs planning success (Exp 4)") -> Path:
    """One point per group (e.g. "D round 1"): mean over its members, error bars = min-max range
    across members on both axes. Input rows: group, member, model_error, both_escape (%)."""
    rows = _read(path)
    groups = list(dict.fromkeys(r["group"] for r in rows))
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    xs, ys = [], []
    for g in groups:
        x = np.array([float(r[x_key]) for r in rows if r["group"] == g])
        y = np.array([float(r["both_escape"]) for r in rows if r["group"] == g])
        ax.errorbar(x.mean(), y.mean(), xerr=[[x.mean() - x.min()], [x.max() - x.mean()]],
                    yerr=[[y.mean() - y.min()], [y.max() - y.mean()]], fmt="o", capsize=4, label=f"{g} (n={len(x)})")
        ax.scatter(x, y, s=10, alpha=0.35, color=ax.lines[-1].get_color() if ax.lines else None)
        xs += list(x)
        ys += list(y)
    astar = _ref("astar", "success")
    if astar is not None:
        ax.axhline(100 * astar, ls="--", color="gray", lw=1, label=f"A* ({100 * astar:.0f}%)")
    if len(xs) > 2:
        r = float(np.corrcoef(xs, ys)[0, 1])
        ax.text(0.02, 0.03, f"Pearson r over all members = {r:+.2f}", transform=ax.transAxes, fontsize=8)
    ax.set_xlabel(x_label)
    ax.set_ylabel("both escape on val (%)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# ------------------------------------------------------------------- CLI ---
FIGURES = {
    "headline_outcomes": fig_headline_outcomes,
    "paired_differences": fig_paired_differences,
    "exp5_lambda": fig_exp5_lambda,
    "generalization": fig_generalization,
    "cost_vs_performance": fig_cost_vs_performance,
    "model_error": fig_model_error,
    "signal_validation": fig_signal_validation,
    "training_curves": fig_training_curves,
    "accuracy_vs_decision": fig_accuracy_vs_decision,
}


def make_all(rd: Path = RESULTS, od: Path = FIG_DIR, ckpt: Path = CKPT_DIR) -> dict[str, Path | str]:
    """Every report figure; a figure whose data is not saved is skipped with the reason."""
    out = {}
    for name, fn in FIGURES.items():
        try:
            out[name] = fn(rd, od, ckpt) if name == "training_curves" else fn(rd, od)
        except MissingData as e:
            out[name] = f"skipped: {e}"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("curve")
    c.add_argument("--pattern", default="results/exp2_qlearning_curve_default_seed*.csv")
    c.add_argument("--out", default=str(FIG_DIR / "exp2_learning_curve.png"))
    c.add_argument("--title", default="Independent Q-learners: team learning curve")
    a = sub.add_parser("accuracy")
    a.add_argument("--data", default="results/exp4_accuracy_vs_decision.csv")
    a.add_argument("--out", default=str(FIG_DIR / "exp4_accuracy_vs_decision.png"))
    for name in list(FIGURES) + ["all"]:
        p = sub.add_parser(name)
        p.add_argument("--results", default=str(RESULTS))
        p.add_argument("--out-dir", default=str(FIG_DIR))
    args = ap.parse_args()
    if args.cmd == "accuracy":
        print(accuracy_vs_decision(args.data, args.out))
    elif args.cmd == "curve":
        print(learning_curve(args.pattern, args.out, args.title))
    elif args.cmd == "all":
        for k, v in make_all(Path(args.results), Path(args.out_dir)).items():
            print(f"{k}: {v}")
    else:
        fn = FIGURES[args.cmd]
        try:
            print(fn(Path(args.results), Path(args.out_dir)))
        except MissingData as e:
            raise SystemExit(f"{args.cmd} skipped: {e}")


if __name__ == "__main__":
    main()
