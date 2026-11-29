"""Figures for the report.

    python -m analysis.plots curve                          # Exp 2 learning curve(s)
    python -m analysis.plots curve --pattern "results/exp2_qlearning_curve_default_seed*.csv"
    python -m analysis.plots accuracy                       # Exp 4 model error vs planning success

Curves from several run seeds: each seed as a thin line, the mean as a thick line and a
min-to-max shaded band; saved as PNG and SVG. A* and random reference
lines come from results/exp1_*_default_val.csv when those files exist.
"""
from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FIG_DIR = Path("results/figures")


def _read(path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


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
    args = ap.parse_args()
    if args.cmd == "accuracy":
        print(accuracy_vs_decision(args.data, args.out))
    if args.cmd == "curve":
        print(learning_curve(args.pattern, args.out, args.title))


if __name__ == "__main__":
    main()
