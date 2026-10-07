import numpy as np
import pandas as pd

from conformalfair.conformal import choose_threshold, coverage_curve, decision_fp, realized_fp
from conformalfair.data import feature_columns, prepare


def test_blog_table_false_positive_rate():
    # 60% of the negative class is below the cut (so 40% are flagged),
    # 90% of the positive class is flagged, and 20% of people have the outcome.
    # Counts: 80 negatives and 20 positives -> 32 false positives and 18 true positives.
    assert decision_fp(tpr=0.9, fpr_col=0.4, prop=0.2) == 32 / 50


def test_coverage_matches_the_counts():
    score = np.array([0.2] * 48 + [0.8] * 32 + [0.2] * 2 + [0.8] * 18)
    y = np.array([0] * 80 + [1] * 20)
    row = coverage_curve(y, score, np.array([0.5])).iloc[0]
    assert row["tpr"] == 0.9
    assert row["fpr_col"] == 0.4
    assert row["fp"] == 32 / 50
    assert row["n_flag"] == 50


def test_small_tail_does_not_set_the_threshold():
    curve = pd.DataFrame({
        "threshold": [0.2, 0.5, 0.9],
        "fp": [0.70, 0.49, 0.0],
        "tpr": [0.90, 0.40, 0.01],
        "n_flag": [500, 120, 2],
        "fpr_col": [0.5, 0.2, 0.0],
        "n": [1000, 1000, 1000],
        "prop": [0.3, 0.3, 0.3],
    })
    # Two people at 0.9 have a false discovery rate of 0, and 120 people at 0.5
    # have a rate of 0.49. The cut that catches the most arrests under a cap of 0.5 is 0.5.
    chosen = choose_threshold(curve, 0.5)
    assert chosen["threshold"] == 0.5
    assert bool(chosen["met"])


def test_choose_threshold_is_the_most_inclusive_cut_under_the_cap():
    score = np.array([0.2] * 48 + [0.8] * 32 + [0.2] * 2 + [0.8] * 18)
    y = np.array([0] * 80 + [1] * 20)
    curve = coverage_curve(y, score, np.array([0.1, 0.5, 0.9]))
    # At 0.5 the rate is 0.64. At 0.1 everyone is flagged and the rate is 0.80.
    # A cap of 0.64 keeps 0.5 and drops 0.1. A cap of 0.9 keeps the lenient cut.
    assert choose_threshold(curve, 0.64)["threshold"] == 0.5
    assert choose_threshold(curve, 0.90)["threshold"] == 0.1
    assert realized_fp(y, score, 0.5)["fp"] == 32 / 50


def test_prepare_encodes_top_codes_and_drops_race_from_features():
    raw = pd.DataFrame({
        "Training_Sample": [1],
        "Race": ["BLACK"],
        "Recidivism_Arrest_Year1": [True],
        "Gang_Affiliated": [None],
        "Prior_Arrest_Episodes_DVCharges": [False],
        "Prior_Arrest_Episodes_GunCharges": [True],
        "Prior_Conviction_Episodes_Viol": [False],
        "Prior_Conviction_Episodes_PPViolationCharges": [True],
        "Supervision_Risk_Score_First": [6.0],
        "Residence_PUMA": [16],
        "Gender": ["M"],
        "Age_at_Release": ["33-37"],
        "Supervision_Level_First": [None],
        "Education_Level": ["High School Diploma"],
        "Prison_Offense": ["Drug"],
        "Prison_Years": ["1-2 years"],
        "Dependents": ["3 or more"],
        "Prior_Arrest_Episodes_Felony": ["10 or more"],
        "Prior_Arrest_Episodes_Misd": ["6 or more"],
        "Prior_Arrest_Episodes_Violent": ["1"],
        "Prior_Arrest_Episodes_Property": ["0"],
        "Prior_Arrest_Episodes_Drug": ["2"],
        "Prior_Arrest_Episodes_PPViolationCharges": ["5 or more"],
        "Prior_Conviction_Episodes_Felony": ["3 or more"],
        "Prior_Conviction_Episodes_Misd": ["3"],
        "Prior_Conviction_Episodes_Prop": ["2"],
        "Prior_Conviction_Episodes_Drug": ["2 or more"],
    })
    out = prepare(raw)
    assert out.loc[0, "Gang_Affiliated"] == -1
    assert out.loc[0, "Prior_Arrest_Episodes_Felony"] == 10
    assert out.loc[0, "Dependents"] == 3
    assert out.loc[0, "Supervision_Level_First"] == -1
    assert out.loc[0, "y"] == 1
    assert "race" not in feature_columns(out)
    assert "Gender" in feature_columns(out)
