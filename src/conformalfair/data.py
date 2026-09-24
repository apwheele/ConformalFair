"""Round-1 encoding of the NIJ recidivism challenge data.

The encoding follows Wheeler (2021), variance of leaderboard metrics.
Race is retained for group thresholds and is not a model feature.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Counts NIJ stored as strings such as "10 or more". The leading integer is kept.
COUNT_VARS = [
    "Dependents",
    "Prior_Arrest_Episodes_Felony",
    "Prior_Arrest_Episodes_Misd",
    "Prior_Arrest_Episodes_Violent",
    "Prior_Arrest_Episodes_Property",
    "Prior_Arrest_Episodes_Drug",
    "Prior_Arrest_Episodes_PPViolationCharges",
    "Prior_Conviction_Episodes_Felony",
    "Prior_Conviction_Episodes_Misd",
    "Prior_Conviction_Episodes_Prop",
    "Prior_Conviction_Episodes_Drug",
]

# Binary and numeric fields. Missing values become -1, the code used in the blog post.
BINARY_VARS = [
    "Gang_Affiliated",
    "Prior_Arrest_Episodes_DVCharges",
    "Prior_Arrest_Episodes_GunCharges",
    "Prior_Conviction_Episodes_Viol",
    "Prior_Conviction_Episodes_PPViolationCharges",
]

NUMERIC_VARS = BINARY_VARS + ["Supervision_Risk_Score_First", "Residence_PUMA"]

ORDINAL = {
    "Gender": {"M": 1, "F": 0},
    "Age_at_Release": {
        "18-22": 6,
        "23-27": 5,
        "28-32": 4,
        "33-37": 3,
        "38-42": 2,
        "43-47": 1,
        "48 or older": 0,
    },
    "Supervision_Level_First": {
        "Standard": 0,
        "High": 1,
        "Specialized": 2,
        "NA": -1,
    },
    "Education_Level": {
        "Less than HS diploma": 0,
        "High School Diploma": 1,
        "At least some college": 2,
        "NA": -1,
    },
    "Prison_Offense": {
        "NA": -1,
        "Drug": 0,
        "Other": 1,
        "Property": 2,
        "Violent/Non-Sex": 3,
        "Violent/Sex": 4,
    },
    "Prison_Years": {
        "Less than 1 year": 0,
        "1-2 years": 1,
        "Greater than 2 to 3 years": 2,
        "More than 3 years": 3,
    },
}

ID_VARS = ["training", "race", "y"]


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c not in ID_VARS]


def categorical_columns(frame: pd.DataFrame) -> list[str]:
    """Non-count features. CatBoost treats these as categories; random forests see the integer codes."""
    features = feature_columns(frame)
    return [c for c in features if c not in COUNT_VARS]


def _binary_to_int(series: pd.Series) -> pd.Series:
    mapped = series.map({True: 1, False: 0, "True": 1, "False": 0, "TRUE": 1, "FALSE": 0, 1: 1, 0: 0})
    return mapped.fillna(-1).astype(int)


def _count_to_int(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.strip()
    text = text.replace({"nan": np.nan, "None": np.nan, "": np.nan, "<NA>": np.nan})
    leading = text.str.split(n=1).str[0]
    return pd.to_numeric(leading, errors="coerce").fillna(-1).astype(int)


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Return the year-1 analysis table.

    `training` is NIJ's original split (1 = training sample released during the
    competition, 0 = the held-out test sample). `y` is an arrest in the first
    year. `race` is BLACK or WHITE. Race is not among the feature columns.
    """
    out = pd.DataFrame(index=raw.index)
    out["training"] = raw["Training_Sample"].astype(int)
    out["race"] = raw["Race"].astype(str)
    out["y"] = raw["Recidivism_Arrest_Year1"].astype(int)

    for name in BINARY_VARS:
        out[name] = _binary_to_int(raw[name])
    out["Supervision_Risk_Score_First"] = raw["Supervision_Risk_Score_First"].fillna(-1).astype(int)
    out["Residence_PUMA"] = raw["Residence_PUMA"].fillna(-1).astype(int)

    for name, codes in ORDINAL.items():
        recoded = raw[name].fillna("NA").astype(str).replace(codes)
        unknown = ~recoded.map(lambda v: isinstance(v, (int, np.integer)))
        if unknown.any():
            bad = sorted(recoded[unknown].unique().tolist())
            raise ValueError(f"unrecognized values in {name}: {bad}")
        out[name] = recoded.astype(int)

    for name in COUNT_VARS:
        out[name] = _count_to_int(raw[name])

    if not set(out["race"]).issubset({"BLACK", "WHITE"}):
        raise ValueError(f"unexpected race values: {sorted(out['race'].unique())}")
    return out
