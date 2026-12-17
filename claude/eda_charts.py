"""
Four EDA plots in the PuBuGn palette, using the deduplicated cleaned data.

  plots/1_class_counts_barh.png
  plots/2_feature_histograms_kde.png
  plots/3_kendall_tau_heatmap.png
  plots/4_glucose_vs_age_scatter.png

Adds key "eda" to results_summary.json.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib import colormaps

from clean_data import TARGET, load_clean, update_summary

HERE = Path(__file__).resolve().parent
PLOTS = HERE / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)

CMAP = colormaps["PuBuGn"]
GLUCOSE = "glucose_level (mg/dL)"
AGE = "Age"

df = load_clean()
features = [c for c in df.columns if c != TARGET]
counts = df[TARGET].astype(int).value_counts().sort_index()
c_neg, c_pos = CMAP(0.35), CMAP(0.85)

# 1) Class counts, horizontal bars
fig, ax = plt.subplots(figsize=(7, 2.8))
labels = ["Negative (0)", "Positive (1)"]
vals = [int(counts.get(0, 0)), int(counts.get(1, 0))]
ax.barh(labels, vals, color=[c_neg, c_pos])
for i, v in enumerate(vals):
    ax.text(v + 4, i, f"{v}", va="center")
ax.set_xlabel("Rows")
ax.set_title("Class counts after deduplication")
ax.set_xlim(0, max(vals) * 1.15)
sns.despine(ax=ax)
fig.tight_layout()
fig.savefig(PLOTS / "1_class_counts_barh.png", dpi=300)
plt.close(fig)

# 2) Histogram with KDE for each feature (missing cells excluded per feature)
ncols = 3
nrows = int(np.ceil(len(features) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.1 * nrows))
for ax, feat in zip(axes.flat, features):
    s = df[feat].dropna()
    sns.histplot(s, kde=True, ax=ax, color=CMAP(0.6), edgecolor="white",
                 line_kws={"color": CMAP(0.95), "lw": 2})
    ax.set_title(f"{feat} (n={len(s)})", fontsize=10)
    ax.set_xlabel("")
    sns.despine(ax=ax)
for ax in list(axes.flat)[len(features):]:
    ax.set_visible(False)
fig.suptitle("Feature distributions with KDE", y=1.0)
fig.tight_layout()
fig.savefig(PLOTS / "2_feature_histograms_kde.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# 3) Kendall tau heatmap (pairwise, missing excluded per pair)
tau = df[features].corr(method="kendall")
fig, ax = plt.subplots(figsize=(9, 7.5))
sns.heatmap(tau, annot=True, fmt=".2f", cmap="PuBuGn", vmin=-1, vmax=1, square=True,
            linewidths=0.5, cbar_kws={"label": "Kendall tau"}, ax=ax)
ax.set_title("Kendall tau correlation (pairwise, missing excluded)")
fig.tight_layout()
fig.savefig(PLOTS / "3_kendall_tau_heatmap.png", dpi=300)
plt.close(fig)

# 4) Glucose vs age, coloured by outcome
sub = df[[GLUCOSE, AGE, TARGET]].dropna()
fig, ax = plt.subplots(figsize=(7, 5.5))
for cls, lab, colour in [(0, "Negative (0)", c_neg), (1, "Positive (1)", c_pos)]:
    part = sub[sub[TARGET] == cls]
    ax.scatter(part[AGE], part[GLUCOSE], s=28, alpha=0.75, color=colour,
               edgecolor="white", linewidth=0.4, label=f"{lab}, n={len(part)}")
ax.set_xlabel("Age")
ax.set_ylabel("Glucose (mg/dL)")
ax.set_title("Glucose vs age by outcome")
ax.legend(frameon=False)
sns.despine(ax=ax)
fig.tight_layout()
fig.savefig(PLOTS / "4_glucose_vs_age_scatter.png", dpi=300)
plt.close(fig)

update_summary("eda", {
    "rows": int(len(df)),
    "class_counts": {str(k): int(v) for k, v in counts.items()},
    "non_missing_by_feature": {f: int(df[f].notna().sum()) for f in features},
    "plots": sorted(p.name for p in PLOTS.glob("*.png")),
})
print(f"Wrote 4 EDA plots to {PLOTS}")