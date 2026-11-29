"""Single source of truth for seed splits (Requirements.md, Section 2). Never hard-code seeds elsewhere."""

TRAIN = list(range(0, 1000))
VAL = list(range(1000, 1100))
TEST = list(range(2000, 2100))
SHIFTED = list(range(3000, 3100))
# Larger splits (added 2026-11-28) so planner differences of ~10 points are measurable:
# with 100 maps the paired standard error is about 6 points. Disjoint from everything above.
VAL_LARGE = list(range(4000, 4300))     # 300 maps: tuning
TEST_LARGE = list(range(5000, 5500))    # 500 maps: final numbers, run once per frozen config

# World-model data (Exp 4, added 2026-11-29): a model-validation split carved out of TRAIN.
# WM_VAL maps are never used to train a world model (early stopping and model evaluation only).
# They are a subset of TRAIN, so they are deliberately not in SPLITS (SPLITS must stay disjoint).
WM_TRAIN = TRAIN[:900]
WM_VAL = TRAIN[900:]

# Seeds for the *agent/model* randomness (training runs), not for maps. >= 3 per experiment.
RUN_SEEDS = [0, 1, 2]
RUN_SEEDS_STRETCH = [0, 1, 2, 3, 4]

# Fixed evaluation subset for learning curves (every 200 training episodes).
CURVE_EVAL = VAL[:20]

SPLITS = {"train": TRAIN, "val": VAL, "test": TEST, "shifted": SHIFTED,
          "val_large": VAL_LARGE, "test_large": TEST_LARGE}
