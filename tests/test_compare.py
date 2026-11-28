"""experiments/compare.py: paired statistics on two result CSVs."""
import csv

import pytest

from experiments.compare import compare, load, sign_test_p


def _write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _row(seed, success, ret=0.0, deaths=0, trunc=0, lost=0, steps=10):
    return {"seed": seed, "success": success, "return": ret, "deaths": deaths, "truncated": trunc,
            "lost": lost, "steps": steps}


def test_sign_test():
    assert sign_test_p(0, 0) == 1.0
    assert sign_test_p(3, 0) == pytest.approx(1 / 8)
    assert sign_test_p(5, 5) == pytest.approx(sum(__import__("math").comb(10, k) for k in range(5, 11)) / 1024)
    assert sign_test_p(10, 0) < 0.001 < sign_test_p(0, 10)


def test_compare_paired(tmp_path):
    a = [_row(s, int(s < 6), ret=float(s)) for s in range(10)]      # A wins seeds 0-5
    b = [_row(s, int(s in (0, 1, 8)), ret=0.0) for s in range(10)]  # B wins 0, 1, 8
    _write(tmp_path / "a.csv", a)
    _write(tmp_path / "b.csv", b)
    r = compare(load(tmp_path / "a.csv"), load(tmp_path / "b.csv"))
    assert r["n"] == 10
    assert r["success"]["diff"] == pytest.approx(0.3)
    assert (r["only_a"], r["only_b"]) == (4, 1)
    assert r["p_a_gt_b"] == pytest.approx(sign_test_p(4, 1))
    assert r["return"]["diff"] == pytest.approx(4.5)
    lo, hi = r["success"]["ci"]
    assert lo < 0.3 < hi
