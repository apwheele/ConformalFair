"""CatBoost. One stratified holdout of the training sample is the conformal sample.

A second model, fit on the entire training sample, is scored on the NIJ test
sample so the accuracy comparison is not penalized by the holdout.
"""

import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split

from common import RESULTS, accuracy_table, choose, curves_for, group_labels, load, with_test
from conformalfair.data import categorical_columns

HOLDOUT = 0.25
ITERATIONS = 500
DEPTH = 6
LEARNING_RATE = 0.08
SEED = 10


def _as_categories(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = frame.copy()
    for name in columns:
        out[name] = out[name].astype(str)
    return out


def _fit(frame: pd.DataFrame, features: list[str], cat_cols: list[str]) -> CatBoostClassifier:
    model = CatBoostClassifier(
        iterations=ITERATIONS,
        depth=DEPTH,
        learning_rate=LEARNING_RATE,
        loss_function="Logloss",
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
    )
    coded = _as_categories(frame, cat_cols)
    model.fit(coded[features], coded["y"], cat_features=cat_cols)
    return model


def _score(model: CatBoostClassifier, frame: pd.DataFrame, features: list[str], cat_cols: list[str]):
    coded = _as_categories(frame, cat_cols)
    proba = model.predict_proba(coded[features])
    pos = list(model.classes_).index(1)
    return proba[:, pos]


def main() -> None:
    train, test, features = load()
    cat_cols = categorical_columns(train)
    train["group"] = group_labels(train)
    test["group"] = group_labels(test)
    strata = train["group"] + "_" + train["y"].astype(str)
    fit, calib = train_test_split(train, test_size=HOLDOUT, random_state=SEED, stratify=strata)
    fit = fit.reset_index(drop=True)
    calib = calib.reset_index(drop=True)

    holdout_model = _fit(fit, features, cat_cols)
    calib_score = _score(holdout_model, calib, features, cat_cols)
    test_score = _score(holdout_model, test, features, cat_cols)

    curves = pd.concat([
        curves_for(calib["group"], calib["y"].to_numpy(), calib_score, "calib"),
        curves_for(test["group"], test["y"].to_numpy(), test_score, "test"),
    ], ignore_index=True)
    chosen = with_test(choose(curves, "calib"), test, test_score)
    chosen.insert(0, "model", "catboost")

    full_model = _fit(train, features, cat_cols)
    full_test = _score(full_model, test, features, cat_cols)

    accuracy = pd.concat([
        accuracy_table("catboost_holdout", "calib", calib["group"], calib["y"], calib_score, calib["Gender"]),
        accuracy_table("catboost_holdout", "test", test["group"], test["y"], test_score, test["Gender"]),
        accuracy_table("catboost_full", "test", test["group"], test["y"], full_test, test["Gender"]),
    ], ignore_index=True)

    sizes = pd.DataFrame([
        {"piece": "fit", "n": len(fit)},
        {"piece": "calib", "n": len(calib)},
        {"piece": "test", "n": len(test)},
        {"piece": "train", "n": len(train)},
    ])

    RESULTS.mkdir(parents=True, exist_ok=True)
    curves.to_csv(RESULTS / "curves_catboost.csv", index=False)
    chosen.to_csv(RESULTS / "chosen_catboost.csv", index=False)
    accuracy.to_csv(RESULTS / "accuracy_catboost.csv", index=False)
    sizes.to_csv(RESULTS / "catboost_split.csv", index=False)
    print(sizes.to_string(index=False))
    print(accuracy.to_string(index=False))
    print(chosen[["group", "target", "met", "threshold", "calib_fp", "test_fp", "calib_tpr", "test_tpr", "test_n_flag"]].to_string(index=False))


if __name__ == "__main__":
    main()
