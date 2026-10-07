# ConformalFair

Setting a common false discovery rate for Black and White parolees with
Mondrian conformal prediction, on the NIJ recidivism forecasting data.

The false discovery rate here is the share of people flagged by a threshold
who are not arrested, FP / (FP + TP). That is not the false positive rate the
NIJ challenge penalized, which was the share of people not arrested who are
flagged, FP / (FP + TN). Class-conditional coverage of the predicted scores,
calibrated separately for each outcome class within each race and sex group,
plus the base rate, estimates the false discovery rate without requiring the
score to be a calibrated probability. Random forests
take the coverage from out-of-bag predictions. CatBoost uses one holdout from
the training sample. Group-specific thresholds are then chosen so each racial
group has the same rate.

The paper is `paper.pdf` (also built as `paper.md`), from `paper.qmd` and
`references.bib`.

## Reproducing

This project uses [uv](https://docs.astral.sh/uv/) for the Python environment
and [Quarto](https://quarto.org/) to render the paper.

```bash
uv sync
uv run python -m ipykernel install --user --name conformalfair --display-name "Python (conformalfair)"

uv run python scripts/01_prepare.py
uv run python scripts/02_forest.py
uv run python scripts/03_catboost.py
uv run python scripts/04_mondrian.py
quarto render paper.qmd
```

The processed data in `data/` and the results the paper reads are committed,
so the paper can be rendered without refitting the models. Run the tests with
`uv run pytest`.

## Layout

- `paper.qmd`, `references.bib` -- paper source and bibliography.
- `src/conformalfair/` -- data encoding, the false discovery calculation, and the Mondrian brackets.
- `scripts/` -- prepare the NIJ table, fit the random forest, fit CatBoost,
  and compare Mondrian taxonomies on the saved curves.
- `data/` -- the public NIJ full dataset and the encoded year-1 table.
- `results/` -- threshold curves, chosen thresholds, and accuracy.
- `filters/` -- pandoc Lua filter for the Markdown build.
- `tests/` -- pytest unit tests.

## Data

`data/NIJ_s_Recidivism_Challenge_Full_Dataset.csv` is the public NIJ Recidivism
Forecasting Challenge full dataset (training and test outcomes), originally
distributed at
<https://data.ojp.usdoj.gov/Courts/NIJ-s-Recidivism-Challenge-Full-Dataset/ynf5-u8nk>.
It has 25,835 people released from Georgia prisons to parole in 2013-2015.
The feature encoding is the round-1 encoding from
<https://andrewpwheeler.com/2021/07/24/variance-of-leaderboard-metrics-for-competitions/>,
except that race is not used as a predictor.

## License

MIT, see `LICENSE`.
