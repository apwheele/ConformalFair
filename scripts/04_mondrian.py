"""Mondrian taxonomies for the false discovery thresholds, from the saved curves.

Three ways to pick the threshold, each read off the calibration sample:

- outcome: Berk's taxonomy, the outcome class alone. One threshold for everyone.
- group: the outcome class crossed with race and sex, using plug-in rates k / n.
  This is what 02 and 03 already do.
- group_rank: the same cells, with the conservative conformal brackets.

Every threshold is then checked on the NIJ test sample, inside each group.
"""

import pandas as pd

from common import MIN_FLAG, RESULTS, TARGETS
from conformalfair.conformal import GROUP_ORDER, choose_threshold
from conformalfair.mondrian import at_threshold, conservative, pool_groups


def pick(curves: pd.DataFrame, scheme: str, target: float) -> dict[str, tuple[float, bool, float]]:
    calib = curves[curves["split"] == "calib"]
    if scheme == "outcome":
        row = choose_threshold(pool_groups(calib), target, min_flag=MIN_FLAG)
        return {g: (row["threshold"], bool(row["met"]), row["fp"]) for g in GROUP_ORDER}
    out = {}
    for group in GROUP_ORDER:
        curve = calib[calib["group"] == group]
        if scheme == "group_rank":
            curve = conservative(curve)
        row = choose_threshold(curve, target, min_flag=MIN_FLAG)
        out[group] = (row["threshold"], bool(row["met"]), row["fp"])
    return out


def main() -> None:
    rows = []
    for model in ("forest", "catboost"):
        curves = pd.read_csv(RESULTS / f"curves_{model}.csv")
        test = curves[curves["split"] == "test"]
        for target in TARGETS:
            for scheme in ("outcome", "group", "group_rank"):
                for group, (t, met, calib_fp) in pick(curves, scheme, target).items():
                    got = at_threshold(test, t).loc[group]
                    rows.append({
                        "model": model, "target": target, "scheme": scheme, "group": group,
                        "threshold": t, "met": met, "calib_fp": calib_fp,
                        "test_fp": got["fp"], "test_tpr": got["tpr"], "test_n_flag": int(got["n_flag"]),
                    })
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "mondrian.csv", index=False)
    show = out[out["target"] == 0.55].round(3)
    print(show.drop(columns="target").to_string(index=False))


if __name__ == "__main__":
    main()
