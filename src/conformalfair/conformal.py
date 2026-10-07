"""False discovery rates from class-conditional score coverage.

The quantity estimated here is the false discovery rate, the share of people
flagged by a threshold who do not have the outcome, FP / (FP + TP). Conformal
(class-conditional) coverage supplies the two column rates, and the base rate
turns those into this row rate. The score does not have to be a calibrated
probability. The `fp` columns hold this rate. The NIJ challenge's false
positive rate, FP / (FP + TN), is the column rate `fpr_col`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GROUPS = ("BLACK", "WHITE")
GROUP_ORDER = ("Black men", "Black women", "White men", "White women")


def decision_fp(tpr: float, fpr_col: float, prop: float) -> float:
    """FP / (FP + TP) from recall, P(flag | Y = 0), and P(Y = 1).

    Returns NaN when the threshold flags nobody, so the rate is undefined.
    """
    if not np.isfinite(prop) or prop <= 0 or prop >= 1:
        return np.nan
    m = prop / (1.0 - prop)
    denom = fpr_col + tpr * m
    if denom <= 0:
        return np.nan
    return float(fpr_col / denom)


def _rates_at(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    pos = y == 1
    neg = ~pos
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    tpr = float(np.mean(score[pos] >= threshold)) if n_pos else np.nan
    fpr_col = float(np.mean(score[neg] >= threshold)) if n_neg else np.nan
    prop = float(np.mean(y)) if len(y) else np.nan
    flagged = score >= threshold
    n_flag = int(flagged.sum())
    return {
        "n": int(len(y)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_flag": n_flag,
        "prop": prop,
        "tpr": tpr,
        "fpr_col": fpr_col,
        "fp": decision_fp(tpr, fpr_col, prop),
    }


def coverage_curve(y: np.ndarray, score: np.ndarray, thresholds: np.ndarray) -> pd.DataFrame:
    rows = []
    for t in thresholds:
        row = _rates_at(y, score, float(t))
        row["threshold"] = float(t)
        rows.append(row)
    return pd.DataFrame(rows)


def choose_threshold(curve: pd.DataFrame, target: float, min_flag: int = 50) -> pd.Series:
    """Threshold that meets `target` and catches the most arrests.

    Cuts that flag fewer than `min_flag` people are ignored. The rate in that
    tail is noisy and need not be monotone, which a grid search otherwise
    follows into a handful of cases. Among the remaining cuts with an estimated
    rate at or below the target, take the one with the highest recall. If none
    meet the target, return the cut with the smallest rate and `met` False.
    """
    usable = curve.dropna(subset=["fp"]).copy()
    usable = usable[usable["n_flag"] >= min_flag]
    if usable.empty:
        raise ValueError("no threshold flags enough people to estimate a rate")
    ok = usable[usable["fp"] <= target + 1e-12]
    if ok.empty:
        row = usable.loc[usable["fp"].idxmin()].copy()
        row["met"] = False
        return row
    ok = ok.sort_values(["tpr", "threshold"], ascending=[False, True])
    row = ok.iloc[0].copy()
    row["met"] = True
    return row


def realized_fp(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    """False discovery rate and recall on a labeled sample at one threshold."""
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    flagged = score >= threshold
    n_flag = int(flagged.sum())
    n_pos = int(y.sum())
    recall = float(np.mean(score[y == 1] >= threshold)) if n_pos else np.nan
    if n_flag == 0:
        fp = np.nan
    else:
        fp = float(1.0 - y[flagged].mean())
    return {"n": int(len(y)), "n_pos": n_pos, "n_flag": n_flag, "fp": fp, "tpr": recall}


def group_curves(group: np.ndarray, y: np.ndarray, score: np.ndarray, thresholds: np.ndarray, groups: tuple[str, ...] = GROUP_ORDER) -> pd.DataFrame:
    labels = np.asarray(group)
    frames = []
    for name in groups:
        mask = labels == name
        if mask.sum() == 0:
            continue
        curve = coverage_curve(y[mask], score[mask], thresholds)
        curve.insert(0, "group", name)
        frames.append(curve)
    return pd.concat(frames, ignore_index=True)


def thresholds_for_targets(curves: pd.DataFrame, targets: list[float], min_flag: int = 50, groups: tuple[str, ...] = GROUP_ORDER) -> pd.DataFrame:
    rows = []
    for group in groups:
        curve = curves[curves["group"] == group]
        if curve.empty:
            continue
        for target in targets:
            chosen = choose_threshold(curve, target, min_flag=min_flag)
            rows.append({
                "group": group,
                "target": target,
                "met": bool(chosen["met"]),
                "threshold": float(chosen["threshold"]),
                "calib_fp": float(chosen["fp"]),
                "calib_tpr": float(chosen["tpr"]),
                "calib_fpr_col": float(chosen["fpr_col"]),
                "calib_n_flag": int(chosen["n_flag"]),
                "calib_n": int(chosen["n"]),
                "calib_prop": float(chosen["prop"]),
            })
    return pd.DataFrame(rows)


def brier_score(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    return float(np.mean((score - y) ** 2))


def auc_score(y: np.ndarray, score: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y).astype(int)
    if y.min() == y.max():
        return np.nan
    return float(roc_auc_score(y, score))
