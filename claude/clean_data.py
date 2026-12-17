"""
Load and fix the MLNN diabetes workbook.

Reads sheet 'Data' from ../data/MLNN_assignment_data_2026A.xlsx (row 1 is blank,
headers are on row 2).

Per cell:
- recovered: quotes, unit suffixes (mg/dL, mmHg, kg/m2), decimal commas,
  the word 'zero', and outcome labels (Positive/Yes/true/... -> 1, Negative/No/false/... -> 0)
  are turned into numbers.
- missing marker: ?, N/A, n/a, None, null, missing, and the sentinel -999 become NaN.
  The row is kept; only that cell is missing.

Every column is a float64 array created before any NaN is assigned.
Exact duplicate rows are removed after cleaning.

Run directly to write:
  clean/mlnn_clean_full.csv   (before dedupe)
  clean/mlnn_clean_dedup.csv  (after dedupe)
  results_summary.json        (key "cleaning")
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
XLSX = HERE.parent / "data" / "MLNN_assignment_data_2026A.xlsx"
CLEAN_DIR = HERE / "clean"
SUMMARY = HERE / "results_summary.json"

TARGET = "Outcome / Target"
SENTINEL = -999.0
PLACEHOLDERS = {"?", "n/a", "na", "none", "null", "missing", "nan", ""}
WORD_NUMBERS = {"zero": 0.0}
OUTCOME_MAP = {
    "positive": 1.0, "yes": 1.0, "pos": 1.0, "true": 1.0, "1": 1.0,
    "negative": 0.0, "no": 0.0, "neg": 0.0, "false": 0.0, "0": 0.0,
}
UNIT_RE = re.compile(r"\s*(mg/dl|mmhg|kg/m2)\s*$", re.I)


def read_raw() -> pd.DataFrame:
    """Read the sheet as it is, with stripped headers and no value changes."""
    ws = load_workbook(XLSX, data_only=True)["Data"]
    rows = list(ws.iter_rows(values_only=True))
    headers = [str(h).strip() if h is not None else f"col_{i}"
               for i, h in enumerate(rows[1])]
    body = [r for r in rows[2:]
            if any(v is not None and str(v).strip() != "" for v in r)]
    return pd.DataFrame(body, columns=headers)


def fix_cell(col: str, value):
    """Return (float_value_or_nan, tag). tag is None, ('recovered', kind) or ('missing', marker)."""
    if value is None:
        return np.nan, ("missing", "empty_cell")
    if isinstance(value, bool):
        return float(value), ("recovered", "bool")
    if isinstance(value, (int, float, np.integer, np.floating)):
        f = float(value)
        if f == SENTINEL:
            return np.nan, ("missing", "sentinel_-999")
        return f, None

    s = str(value).strip()
    low = s.lower()
    if low in PLACEHOLDERS:
        return np.nan, ("missing", "placeholder")
    if col == TARGET:
        if low in OUTCOME_MAP:
            return OUTCOME_MAP[low], ("recovered", "label_to_0_1")
        return np.nan, ("missing", "unknown_label")
    if low in WORD_NUMBERS:
        return WORD_NUMBERS[low], ("recovered", "word_to_number")

    labels = []
    s2 = s.strip('"').strip("'").strip()
    if s2 != s:
        labels.append("quotes")
    s3 = UNIT_RE.sub("", s2).strip()
    if s3 != s2:
        labels.append("unit")
    if "," in s3:
        labels.append("decimal_comma")
        s3 = s3.replace(",", ".")
    try:
        num = float(s3)
    except ValueError:
        return np.nan, ("missing", "unparseable")
    if num == SENTINEL:
        return np.nan, ("missing", "sentinel_-999")
    return num, ("recovered", "+".join(labels) if labels else "plain_text")


def clean_frame(raw: pd.DataFrame):
    recovered = defaultdict(Counter)
    missing = defaultdict(Counter)
    columns = {}
    for col in raw.columns:
        arr = np.full(len(raw), np.nan, dtype="float64")      # float first
        for i, v in enumerate(raw[col].tolist()):
            val, tag = fix_cell(col, v)
            arr[i] = val                                       # NaN assigned into float64
            if tag is not None:
                kind, sub = tag
                (recovered if kind == "recovered" else missing)[col][sub] += 1
        columns[col] = arr
    clean = pd.DataFrame(columns, columns=list(raw.columns))
    return clean, recovered, missing


def dedupe(clean: pd.DataFrame):
    dup = clean.duplicated(keep="first")
    return clean.loc[~dup].reset_index(drop=True), int(dup.sum())


def cleaning_report(raw, clean_full, clean_dedup, recovered, missing, n_dups):
    n_cells = raw.shape[0] * raw.shape[1]
    rec_total = sum(sum(c.values()) for c in recovered.values())
    mis_total = sum(sum(c.values()) for c in missing.values())
    counts_before = clean_full[TARGET].value_counts().sort_index()
    counts_after = clean_dedup[TARGET].value_counts().sort_index()
    return {
        "source": "../data/MLNN_assignment_data_2026A.xlsx, sheet 'Data'",
        "rows_read": int(raw.shape[0]),
        "columns": list(raw.columns),
        "cells_total": int(n_cells),
        "cells_recovered_total": int(rec_total),
        "missing_markers_total": int(mis_total),
        "cells_plain_numeric": int(n_cells - rec_total - mis_total),
        "recovered_by_column": {
            col: {"total": int(sum(c.values())), "by_type": dict(c)}
            for col, c in recovered.items()},
        "missing_by_column": {
            col: {"total": int(sum(c.values())), "by_marker": dict(c)}
            for col, c in missing.items()},
        "duplicate_rows_removed": n_dups,
        "rows_after_dedupe": int(clean_dedup.shape[0]),
        "class_counts_before_dedupe": {str(int(k)): int(v) for k, v in counts_before.items()},
        "class_counts_after_dedupe": {str(int(k)): int(v) for k, v in counts_after.items()},
        "nan_after_cleaning_by_column": {
            col: int(clean_dedup[col].isna().sum()) for col in clean_dedup.columns},
    }


def load_clean() -> pd.DataFrame:
    """Used by the other scripts: returns the deduplicated, cleaned frame (float64, outcome 0/1)."""
    raw = read_raw()
    clean_full, _, _ = clean_frame(raw)
    clean_dedup, _ = dedupe(clean_full)
    return clean_dedup


def update_summary(section: str, payload) -> None:
    data = json.loads(SUMMARY.read_text()) if SUMMARY.exists() else {}
    data[section] = payload
    SUMMARY.write_text(json.dumps(_plain(data), indent=2))


def _plain(obj):
    """Make numpy types and NaN JSON-safe."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if not np.isfinite(f) else round(f, 6)
    if isinstance(obj, np.ndarray):
        return _plain(obj.tolist())
    return obj


if __name__ == "__main__":
    raw = read_raw()
    clean_full, recovered, missing = clean_frame(raw)
    clean_dedup, n_dups = dedupe(clean_full)

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    clean_full.to_csv(CLEAN_DIR / "mlnn_clean_full.csv", index=False)
    clean_dedup.to_csv(CLEAN_DIR / "mlnn_clean_dedup.csv", index=False)

    report = cleaning_report(raw, clean_full, clean_dedup, recovered, missing, n_dups)
    update_summary("cleaning", report)

    print(f"Cells: {report['cells_total']}  recovered: {report['cells_recovered_total']}  "
          f"missing markers: {report['missing_markers_total']}")
    print(f"Duplicates removed: {n_dups}  rows after dedupe: {report['rows_after_dedupe']}")
    print(f"Class counts after dedupe: {report['class_counts_after_dedupe']}")
    print(f"Saved to {CLEAN_DIR} and {SUMMARY}")