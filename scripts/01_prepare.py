"""Encode the NIJ full dataset into the year-1 analysis table."""

from pathlib import Path

import pandas as pd

from conformalfair.data import prepare

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "NIJ_s_Recidivism_Challenge_Full_Dataset.csv"
OUT = ROOT / "data" / "nij_year1.csv"


def main() -> None:
    raw = pd.read_csv(RAW)
    frame = prepare(raw)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT, index=False)
    print(f"wrote {OUT} ({len(frame)} rows)")
    print(frame.groupby(["training", "race"])["y"].agg(["mean", "size"]).to_string())


if __name__ == "__main__":
    main()
