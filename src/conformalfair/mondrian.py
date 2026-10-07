"""Mondrian conformal coverage for the false discovery calculation.

A Mondrian taxonomy puts each calibration case in a cell, and the conformal
calibration is done separately inside each cell (Vovk et al. 2003). The two
column rates in `conformal.py` are already coverages inside cells: recall is
the share of the (group, Y = 1) cell at or above a cut, and the flag rate among
non-arrests is the same share for the (group, Y = 0) cell. Berk (2026) uses
the outcome class alone as the taxonomy. Crossing it with race and sex gives
each group its own pair of coverages, and so its own threshold.

The plug-in rate k / n is what `conformal.py` uses. With n calibration scores
in a cell and k of them at or above the cut, the conformal ranks bracket the
chance that a new case from that cell is at or above the cut between
k / (n + 1) and (k + 1) / (n + 1). The conservative false discovery rate takes
the upper end for non-arrests and the lower end for arrests.

All of this works on the threshold curves, which carry the cell sizes, so the
models do not need to be refit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from conformalfair.conformal import GROUP_ORDER, decision_fp


def rank_bounds(k: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Conformal bracket for the share of a cell at or above a cut.

    `k` of the `n` calibration scores in the cell are at or above it. A cell
    with no calibration scores has no bracket and returns NaN.
    """
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        lo = np.where(n > 0, k / (n + 1), np.nan)
        hi = np.where(n > 0, (k + 1) / (n + 1), np.nan)
    return lo, hi


def _counts(curve: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Recover the arrests and non-arrests at or above each cut from the rates."""
    k1 = np.rint(curve["tpr"].fillna(0) * curve["n_pos"]).astype(int).to_numpy()
    k0 = np.rint(curve["fpr_col"].fillna(0) * curve["n_neg"]).astype(int).to_numpy()
    return k1, k0


def add_rank_bounds(curve: pd.DataFrame) -> pd.DataFrame:
    """Add the conformal brackets and the conservative false discovery rate.

    New columns are `tpr_lo`, `fpr_col_hi`, and `fp_hi`. `fp_hi` uses the
    plug-in base rate; only the two column rates are bracketed.
    """
    out = curve.copy()
    k1, k0 = _counts(out)
    tpr_lo, _ = rank_bounds(k1, out["n_pos"])
    _, fpr_hi = rank_bounds(k0, out["n_neg"])
    out["tpr_lo"] = tpr_lo
    out["fpr_col_hi"] = fpr_hi
    out["fp_hi"] = [
        decision_fp(t, f, p) if np.isfinite(t) and np.isfinite(f) else np.nan
        for t, f, p in zip(tpr_lo, fpr_hi, out["prop"])
    ]
    return out


def conservative(curve: pd.DataFrame) -> pd.DataFrame:
    """Swap the conservative rates in, so `choose_threshold` can be reused unchanged."""
    out = add_rank_bounds(curve)
    out["fp"] = out["fp_hi"]
    out["tpr"] = out["tpr_lo"]
    out["fpr_col"] = out["fpr_col_hi"]
    return out


def pool_groups(curves: pd.DataFrame, label: str = "All") -> pd.DataFrame:
    """Collapse group curves into one curve, the outcome-only taxonomy.

    Counts are summed across groups at each threshold, so the result is the
    curve `coverage_curve` would give on the stacked calibration sample.
    """
    work = curves.copy()
    k1, k0 = _counts(work)
    work["k1"] = k1
    work["k0"] = k0
    keys = [c for c in ("split", "threshold") if c in work.columns]
    summed = work.groupby(keys, as_index=False)[["n", "n_pos", "n_neg", "n_flag", "k1", "k0"]].sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        summed["prop"] = summed["n_pos"] / summed["n"]
        summed["tpr"] = np.where(summed["n_pos"] > 0, summed["k1"] / summed["n_pos"], np.nan)
        summed["fpr_col"] = np.where(summed["n_neg"] > 0, summed["k0"] / summed["n_neg"], np.nan)
    summed["fp"] = [decision_fp(t, f, p) for t, f, p in zip(summed["tpr"], summed["fpr_col"], summed["prop"])]
    summed.insert(0, "group", label)
    return summed.drop(columns=["k1", "k0"])


def at_threshold(curves: pd.DataFrame, threshold: float, groups: tuple[str, ...] = GROUP_ORDER) -> pd.DataFrame:
    """Each group's row of a curve at one threshold on the shared grid."""
    hit = curves[np.isclose(curves["threshold"], threshold)]
    return hit[hit["group"].isin(groups)].set_index("group").reindex(list(groups))
