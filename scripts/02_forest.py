"""Random forest. Out-of-bag scores are the conformal sample."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from common import RESULTS, accuracy_table, choose, curves_for, group_labels, load, with_test

# Settings selected for this dataset in Wheeler (2022): depth 9, 90 rows to
# split a node, 8 features at each split, 500 trees.
N_TREES = 500
MAX_DEPTH = 9
MIN_SPLIT = 90
MAX_FEATURES = 8
SEED = 10


def main() -> None:
    train, test, features = load()
    train["group"] = group_labels(train)
    test["group"] = group_labels(test)
    model = RandomForestClassifier(
        n_estimators=N_TREES,
        max_depth=MAX_DEPTH,
        min_samples_split=MIN_SPLIT,
        max_features=MAX_FEATURES,
        oob_score=True,
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(train[features], train["y"])
    pos = list(model.classes_).index(1)
    oob = model.oob_decision_function_[:, pos]
    keep = ~np.isnan(oob)
    test_score = model.predict_proba(test[features])[:, pos]

    calib = train.loc[keep]
    curves = pd.concat([
        curves_for(calib["group"], calib["y"].to_numpy(), oob[keep], "calib"),
        curves_for(test["group"], test["y"].to_numpy(), test_score, "test"),
    ], ignore_index=True)
    chosen = with_test(choose(curves, "calib"), test, test_score)
    chosen.insert(0, "model", "forest")
    accuracy = pd.concat([
        accuracy_table("forest", "oob", calib["group"], calib["y"], oob[keep], calib["Gender"]),
        accuracy_table("forest", "test", test["group"], test["y"], test_score, test["Gender"]),
    ], ignore_index=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    curves.to_csv(RESULTS / "curves_forest.csv", index=False)
    chosen.to_csv(RESULTS / "chosen_forest.csv", index=False)
    accuracy.to_csv(RESULTS / "accuracy_forest.csv", index=False)
    print(f"oob rows {int(keep.sum())} of {len(train)}; features {len(features)}")
    print(accuracy.to_string(index=False))
    print(chosen[["group", "target", "threshold", "calib_fp", "test_fp", "calib_tpr", "test_tpr", "test_n_flag"]].to_string(index=False))


if __name__ == "__main__":
    main()
