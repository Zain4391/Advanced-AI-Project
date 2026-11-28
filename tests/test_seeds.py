"""Seed splits must never overlap (a map used for tuning must not leak into a test split)."""
from itertools import combinations

from experiments.seeds import CURVE_EVAL, SPLITS, TEST, TEST_LARGE, TRAIN, VAL, VAL_LARGE


def test_splits_are_disjoint():
    for (a, sa), (b, sb) in combinations(SPLITS.items(), 2):
        assert not set(sa) & set(sb), f"{a} and {b} overlap"


def test_splits_have_no_duplicates_and_expected_sizes():
    for name, s in SPLITS.items():
        assert len(s) == len(set(s)), name
    assert (len(TRAIN), len(VAL), len(TEST), len(VAL_LARGE), len(TEST_LARGE)) == (1000, 100, 100, 300, 500)


def test_existing_splits_unchanged():
    assert VAL == list(range(1000, 1100)) and TEST == list(range(2000, 2100))
    assert TRAIN == list(range(1000)) and CURVE_EVAL == VAL[:20]
