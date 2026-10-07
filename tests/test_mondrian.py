import numpy as np
import pandas as pd

from conformalfair.conformal import coverage_curve, group_curves
from conformalfair.mondrian import add_rank_bounds, pool_groups, rank_bounds


def test_rank_bounds_bracket_the_plug_in_rate():
    lo, hi = rank_bounds(np.array([9, 0]), np.array([9, 9]))
    assert np.allclose(lo, [0.9, 0.0])
    assert np.allclose(hi, [1.0, 0.1])


def test_conservative_rate_on_the_blog_table():
    # 32 of 80 non-arrests and 18 of 20 arrests are flagged, so the plug-in rate is 0.64.
    # The brackets move the non-arrest share up to 33/81 and recall down to 18/21.
    score = np.array([0.2] * 48 + [0.8] * 32 + [0.2] * 2 + [0.8] * 18)
    y = np.array([0] * 80 + [1] * 20)
    row = add_rank_bounds(coverage_curve(y, score, np.array([0.5]))).iloc[0]
    c0, c1, m = 33 / 81, 18 / 21, 0.25
    assert np.isclose(row["fp_hi"], c0 / (c0 + c1 * m))
    assert row["fp_hi"] > row["fp"] == 32 / 50


def test_pooled_curve_matches_the_stacked_sample():
    rng = np.random.default_rng(10)
    group = np.array(["Black men"] * 300 + ["White women"] * 120)
    y = rng.binomial(1, np.where(group == "Black men", 0.3, 0.2))
    score = rng.uniform(size=len(y))
    grid = np.array([0.2, 0.5, 0.8])
    pooled = pool_groups(group_curves(group, y, score, grid))
    stacked = coverage_curve(y, score, grid)
    for col in ["n_flag", "tpr", "fpr_col", "fp"]:
        assert np.allclose(pooled[col], stacked[col])
