from pathlib import Path
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from clean_data import load_clean_data, update_summary, TARGET


def main():
    df, report = load_clean_data()
    update_summary('cleaning', report)
    out = Path('plots')
    out.mkdir(exist_ok=True)
    sns.set_theme(style='whitegrid')
    cmap = sns.color_palette('PuBuGn', as_cmap=True)
    palette = {0: cmap(.45), 1: cmap(.85)}
    counts = df[TARGET].value_counts().reindex([0, 1], fill_value=0)
    print('Class counts after deduplication:', counts.to_dict())

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(['Negative (0)', 'Positive (1)'], counts.values, color=[palette[0], palette[1]])
    ax.invert_yaxis(); ax.set(xlabel='Count', title='Outcome classes')
    fig.tight_layout(); fig.savefig(out / 'class_counts.png', dpi=300); plt.close(fig)

    features = df.columns.drop(TARGET)
    fig, axes = plt.subplots(math.ceil(len(features) / 3), 3, figsize=(15, 12), squeeze=False)
    for ax, name in zip(axes.flat, features):
        sns.histplot(data=df, x=name, kde=True, color=cmap(.7), ax=ax)
        ax.set_title(name)
    for ax in list(axes.flat)[len(features):]:
        ax.remove()
    fig.tight_layout(); fig.savefig(out / 'feature_distributions.png', dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(df.corr(method='kendall', numeric_only=True), cmap='PuBuGn',
                vmin=-1, vmax=1, annot=True, fmt='.2f', square=True, ax=ax)
    ax.set_title('Kendall tau correlations')
    fig.tight_layout(); fig.savefig(out / 'kendall_heatmap.png', dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(data=df, x='Age', y='glucose_level (mg/dL)', hue=TARGET,
                    hue_order=[0, 1], palette=palette, alpha=.7, ax=ax)
    ax.set_title('Glucose versus age by outcome')
    fig.tight_layout(); fig.savefig(out / 'glucose_vs_age.png', dpi=300); plt.close(fig)


if __name__ == '__main__':
    main()