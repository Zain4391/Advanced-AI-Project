"""Paired comparison of two result CSVs evaluated on the same maps.

    python -m experiments.compare results/A.csv results/B.csv
    python -m experiments.compare A.csv B.csv --names v3 astar

For each metric it reports mean(A - B) over the shared seeds with its standard error
and a 95% normal-approximation CI. For both-escape (success) it also reports the maps
won only by A and only by B, and a one-sided p-value for "A > B" from an exact sign
test on those discordant maps (McNemar's exact test): under H0 each discordant map
is equally likely to go either way, so p = P(Binomial(n, 1/2) >= only_A).
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

METRICS = (("success", "both escape"), ("return", "return"), ("deaths", "deaths"),
           ("truncated", "time-outs"), ("lost", "both die"), ("steps", "steps"))


def load(path) -> dict[int, dict]:
    with Path(path).open() as f:
        return {int(r["seed"]): r for r in csv.DictReader(f)}


def sign_test_p(only_a: int, only_b: int) -> float:
    """One-sided exact p-value for 'A wins more discordant maps than B'."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(only_a, n + 1)) / 2 ** n


def compare(a: dict[int, dict], b: dict[int, dict]) -> dict:
    seeds = sorted(set(a) & set(b))
    if not seeds:
        raise ValueError("the two CSVs share no seeds")
    if set(a) != set(b):
        print(f"warning: comparing only the {len(seeds)} shared seeds "
              f"({len(a)} in A, {len(b)} in B)")
    out = {"n": len(seeds)}
    for key, _ in METRICS:
        va = np.array([float(a[s][key]) for s in seeds])
        vb = np.array([float(b[s][key]) for s in seeds])
        d = va - vb
        se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0
        out[key] = {"a": float(va.mean()), "b": float(vb.mean()), "diff": float(d.mean()), "se": se,
                    "ci": (float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se))}
    sa = np.array([float(a[s]["success"]) for s in seeds]) == 1
    sb = np.array([float(b[s]["success"]) for s in seeds]) == 1
    out["only_a"], out["only_b"] = int((sa & ~sb).sum()), int((sb & ~sa).sum())
    out["p_a_gt_b"] = sign_test_p(out["only_a"], out["only_b"])
    return out


def report(res: dict, name_a: str = "A", name_b: str = "B") -> str:
    lines = [f"{name_a} vs {name_b} on {res['n']} shared maps (paired; diff = {name_a} - {name_b})",
             f"{'metric':<12}{name_a:>9}{name_b:>9}{'diff':>9}{'se':>7}   95% CI"]
    for key, label in METRICS:
        m = res[key]
        pct = key in ("success", "truncated", "lost")
        f = (lambda x: f"{100 * x:.1f}") if pct else (lambda x: f"{x:.2f}")
        lines.append(f"{label:<12}{f(m['a']):>9}{f(m['b']):>9}{f(m['diff']):>9}{f(m['se']):>7}"
                     f"   [{f(m['ci'][0])}, {f(m['ci'][1])}]" + ("  (points)" if pct else ""))
    lines.append(f"both escape: won only by {name_a} {res['only_a']}, only by {name_b} {res['only_b']}; "
                 f"one-sided p({name_a} > {name_b}) = {res['p_a_gt_b']:.4f} (exact sign test)")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--names", nargs=2, default=None)
    args = ap.parse_args()
    names = args.names or [Path(args.a).stem, Path(args.b).stem]
    print(report(compare(load(args.a), load(args.b)), *names))


if __name__ == "__main__":
    main()
