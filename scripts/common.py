"""Shared pieces for the model scripts."""

from pathlib import Path

import numpy as np
import pandas as pd

from conformalfair.conformal import (
    GROUP_ORDER,
    GROUPS,
    auc_score,
    brier_score,
    group_curves,
    realized_fp,
    thresholds_for_targets,
)
from conformalfair.data import feature_columns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "nij_year1.csv"
RESULTS = ROOT / "results"

TARGETS = [0.40, 0.45, 0.50, 0.55, 0.60]
MIN_FLAG = 50
THRESHOLDS = np.round(np.arange(0.02, 0.981, 0.005), 3)


def load() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    frame = pd.read_csv(DATA)
    features = feature_columns(frame)
    train = frame[frame["training"] == 1].reset_index(drop=True)
    test = frame[frame["training"] == 0].reset_index(drop=True)
    return train, test, features


def group_labels(frame: pd.DataFrame) -> pd.Series:
    sex = frame["Gender"].map({1: "men", 0: "women"})
    race = frame["race"].map({"BLACK": "Black", "WHITE": "White"})
    return race + " " + sex


def curves_for(group, y, score, split: str) -> pd.DataFrame:
    out = group_curves(group, y, score, THRESHOLDS)
    out.insert(0, "split", split)
    return out


def with_test(chosen: pd.DataFrame, test: pd.DataFrame, score: np.ndarray) -> pd.DataFrame:
    rows = []
    for rec in chosen.to_dict("records"):
        mask = test["group"].to_numpy() == rec["group"]
        got = realized_fp(test.loc[mask, "y"].to_numpy(), score[mask], rec["threshold"])
        rec["test_fp"] = got["fp"]
        rec["test_tpr"] = got["tpr"]
        rec["test_n_flag"] = got["n_flag"]
        rec["test_n"] = got["n"]
        rec["test_n_pos"] = got["n_pos"]
        rows.append(rec)
    return pd.DataFrame(rows)


def accuracy_table(model: str, sample: str, group, y, score, gender) -> pd.DataFrame:
    rows = []

    def add(group: str, mask) -> None:
        yy = np.asarray(y)[mask]
        ss = np.asarray(score)[mask]
        rows.append({
            "model": model,
            "sample": sample,
            "group": group,
            "n": int(mask.sum()),
            "base_rate": float(np.mean(yy)),
            "brier": brier_score(yy, ss),
            "auc": auc_score(yy, ss),
        })

    n = len(y)
    add("all", np.ones(n, dtype=bool))
    for name in GROUP_ORDER:
        add(name, np.asarray(group) == name)
    add("male", np.asarray(gender) == 1)
    add("female", np.asarray(gender) == 0)
    return pd.DataFrame(rows)


def choose(curves: pd.DataFrame, split: str) -> pd.DataFrame:
    return thresholds_for_targets(curves[curves["split"] == split], TARGETS, min_flag=MIN_FLAG)
