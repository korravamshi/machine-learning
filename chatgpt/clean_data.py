from pathlib import Path
import json
import re
import pandas as pd

DATA_PATH = Path('../data/MLNN_assignment_data_2026A.xlsx')
SUMMARY_PATH = Path('results_summary.json')
TARGET = 'Outcome / Target'
MISSING = {'', '?', 'n/a', 'na', 'missing', 'null', 'none'}
LABELS = {'positive': 1, 'pos': 1, 'yes': 1, 'true': 1,
          'negative': 0, 'neg': 0, 'no': 0, 'false': 0}


def clean_cell(value, column):
    if pd.isna(value):
        return float('nan'), 'missing_markers'
    if isinstance(value, str):
        text = value.strip().strip("\"'").strip()
        if text.lower() in MISSING:
            return float('nan'), 'missing_markers'
        if column == TARGET and text.lower() in LABELS:
            return LABELS[text.lower()], 'parsed'
        text = re.sub(r'\s*(?:mg/dl|mmhg|kg/m2)\s*$', '', text, flags=re.I)
        text = text.replace(',', '.')
        if text.lower() == 'zero':
            text = '0'
        try:
            number = float(text)
        except ValueError as exc:
            raise ValueError(f'Unrecognized value in {column}: {value!r}') from exc
        if column == 'Blood Pressure' and number == -999:
            return float('nan'), 'missing_markers'
        return number, 'parsed'
    if column == 'Blood Pressure' and value == -999:
        return float('nan'), 'missing_markers'
    return value, 'unchanged'


def load_clean_data(path=DATA_PATH):
    raw = pd.read_excel(path, sheet_name='Data', header=1, keep_default_na=False)
    raw.columns = raw.columns.str.strip()
    clean = raw.copy()
    counts = {}
    for col in raw.columns:
        pairs = [clean_cell(v, col) for v in raw[col]]
        clean[col] = pd.to_numeric([v for v, _ in pairs], errors='raise')
        counts[col] = {key: sum(status == key for _, status in pairs)
                       for key in ('parsed', 'missing_markers')}
    if not clean[TARGET].dropna().isin([0, 1]).all():
        raise ValueError('Outcome must contain only 0, 1, or missing values.')
    before = len(clean)
    clean = clean.drop_duplicates().reset_index(drop=True)
    report = {'input_rows': before, 'duplicate_rows_removed': before - len(clean),
              'rows_after_deduplication': len(clean), 'cells_by_column': counts,
              'parsed_total': sum(c['parsed'] for c in counts.values()),
              'missing_marker_total': sum(c['missing_markers'] for c in counts.values()),
              'class_counts': {str(k): int((clean[TARGET] == k).sum()) for k in (0, 1)},
              'missing_outcomes': int(clean[TARGET].isna().sum())}
    return clean, report


def update_summary(section, data):
    summary = json.loads(SUMMARY_PATH.read_text()) if SUMMARY_PATH.exists() else {}
    summary[section] = data
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    df, report = load_clean_data()
    update_summary('cleaning', report)
    print(json.dumps(report, indent=2))