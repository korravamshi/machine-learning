# MLNN diabetes assignment

## Layout

```
workspace/
├── data/
│   └── MLNN_assignment_data_2026A.xlsx   (input, sheet "Data")
└── project/
    ├── clean_data.py     load and fix the sheet, dedupe, write cleaning counts
    ├── eda_charts.py     four EDA plots (PuBuGn)
    ├── train_eval.py     RF and XGBoost, grid search, metrics, plots
    ├── requirements.txt
    ├── README.md
    ├── clean/            written by clean_data.py
    ├── plots/            all PNGs
    └── results_summary.json
```

## Setup

```
cd project
pip install -r requirements.txt
```

## Run, in order

```
python clean_data.py     # cleaning counts, clean/ CSVs
python eda_charts.py     # plots/1-4
python train_eval.py     # models, metrics, plots/, "modelling" in results_summary.json
```

Run them without `python -I`, because the scripts import each other from this folder.

## Cleaning audit

Source: sheet "Data", 776 rows, 9 columns (6,984 cells).

| Quantity | Count |
|---|---|
| Cells recovered to numbers | 722 |
| Missing markers set to blank | 157 (148 placeholders, 9 × -999 sentinel) |
| Plain numeric cells, unchanged | 6,105 |
| Exact duplicate rows removed | 8 |
| Rows after dedupe | 768 |

Class counts: before dedupe, 505 negative (0) and 271 positive (1); after removing the 8 exact duplicates, 500 negative and 268 positive, with no missing outcomes.

| Column | Recovered | Missing markers | What was recovered / which marker |
|---|---|---|---|
| Pregnancies | 43 | 25 | quotes; `?` |
| glucose_level (mg/dL) | 66 | 34 | unit suffix; `?`, `N/A`, `missing`, `null` |
| Blood Pressure | 67 | 30 | unit suffix; `?`, `n/a`, `None` (21), -999 (9) |
| SKIN_THICKNESS | 0 | 0 | already numeric |
| Insulin (mu U/ml) | 16 | 47 | `zero` → 0; `N/A` |
| BMI | 85 | 21 | unit suffix (58), decimal comma (27); ` missing ` |
| Diabetes_Pedigree_Func | 119 | 0 | decimal comma (82), quotes (37) |
| Age | 0 | 0 | already numeric |
| Outcome / Target | 326 | 0 | text labels → 1/0 |

Full per-marker and per-type breakdowns are in `results_summary.json` under `cleaning`.

## What goes where

- `results_summary.json`
  - `cleaning`: recovered cells and missing-marker totals, per column, plus duplicate and class counts before and after the drop
  - `eda`: class counts and non-missing counts
  - `modelling`: split sizes, CV best params and scores, test and train metrics, bootstrap MCC intervals, false negatives vs false positives, learning-curve summaries, importances
- `plots/`: class counts, histograms with KDE, Kendall tau heatmap, glucose vs age, confusion matrices, learning curves (MCC and log loss), feature importance

## Leakage rules

- Zeros to NaN is stateless. The Age clip bounds and the Ridge imputer are fitted inside the pipeline, on training rows only.
- Grid-search folds refit the whole pipeline, so each fold's preprocessing comes from that fold's training rows.
- Validation is carved from the training fold and is used only for learning curves and permutation importance.
- The test set is scored once per model at threshold 0.5.

## Notes

- Zeros in glucose, blood pressure, skin thickness, insulin and BMI are treated as missing for modelling, but are kept as 0 in `clean/`.
- Two Age values are outside 0–120 (500 and -25). They remain in `clean/`; the Age clip in training limits their effect.