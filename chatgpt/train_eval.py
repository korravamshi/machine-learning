from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from xgboost import XGBClassifier

from clean_data import load_clean_data, update_summary, TARGET


SEED = 163

ZERO_COLS = [
    "glucose_level (mg/dL)",
    "Blood Pressure",
    "SKIN_THICKNESS",
    "Insulin (mu U/ml)",
    "BMI",
]


class ZeroToMissing(BaseEstimator, TransformerMixin):
    """Convert to float, then treat specified zero measurements as missing."""

    def fit(self, X, y=None):
        missing_columns = set(ZERO_COLS) - set(X.columns)
        if missing_columns:
            raise ValueError(f"Missing required columns: {sorted(missing_columns)}")
        return self

    def transform(self, X):
        # Integer columns cannot hold NaN safely without conversion.
        X = X.astype(float).copy()
        X.loc[:, ZERO_COLS] = X.loc[:, ZERO_COLS].mask(
            X.loc[:, ZERO_COLS].eq(0), np.nan
        )
        return X


class AgeClipper(BaseEstimator, TransformerMixin):
    """Learn the age limits from the current training rows only."""

    def fit(self, X, y=None):
        age = X["Age"].dropna()
        if age.empty:
            raise ValueError("Training ages are all missing.")

        self.low_, self.high_ = age.quantile([0.01, 0.99])
        return self

    def transform(self, X):
        check_is_fitted(self, ["low_", "high_"])
        X = X.copy()
        X["Age"] = X["Age"].clip(self.low_, self.high_)
        return X


class FinitePredictRidge(Ridge):
    """Ridge fitting with an einsum-based prediction step."""

    def predict(self, X):
        check_is_fitted(self, ["coef_", "intercept_"])

        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")
        if not np.isfinite(X).all():
            raise ValueError("Ridge prediction input contains non-finite values.")

        coef = np.asarray(self.coef_, dtype=np.float64)
        if X.shape[1] != coef.shape[-1]:
            raise ValueError("Feature count differs from the fitted Ridge model.")

        # Ridge can have either one target or multiple targets.
        if coef.ndim == 1:
            predicted = np.einsum("ij,j->i", X, coef) + self.intercept_
        else:
            predicted = np.einsum("ij,kj->ik", X, coef) + self.intercept_

        if not np.isfinite(predicted).all():
            raise FloatingPointError("Ridge prediction produced non-finite values.")

        return predicted


class BoundedRidgeImputer(BaseEstimator, TransformerMixin):
    """
    Iterative Ridge imputation with bounds learned from training rows.

    Predictors are scaled within each Ridge regression. Imputed values
    are bounded by the observed training range of each feature.
    """

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=np.float64)

        if not np.isfinite(values[~np.isnan(values)]).all():
            raise ValueError("Features contain infinite values.")

        empty_columns = np.isnan(values).all(axis=0)
        if empty_columns.any():
            names = (
                list(X.columns[empty_columns])
                if hasattr(X, "columns")
                else np.flatnonzero(empty_columns).tolist()
            )
            raise ValueError(
                f"Cannot impute columns with no observed training values: {names}"
            )

        self.n_features_in_ = values.shape[1]
        self.min_values_ = np.nanmin(values, axis=0)
        self.max_values_ = np.nanmax(values, axis=0)

        # IterativeImputer requires strictly different bounds.
        constant = self.min_values_ == self.max_values_
        lower = self.min_values_.copy()
        upper = self.max_values_.copy()
        padding = np.maximum(1.0, np.abs(lower[constant])) * 1e-9
        lower[constant] -= padding
        upper[constant] += padding

        ridge = Pipeline([
            ("scale", StandardScaler()),
            ("ridge", FinitePredictRidge(alpha=1.0, solver="svd")),
        ])

        self.imputer_ = IterativeImputer(
            estimator=ridge,
            min_value=lower,
            max_value=upper,
            random_state=SEED,
        )
        self.imputer_.fit(values)
        return self

    def transform(self, X):
        check_is_fitted(self, ["imputer_", "min_values_", "max_values_"])
        values = np.asarray(X, dtype=np.float64)

        if values.shape[1] != self.n_features_in_:
            raise ValueError("Feature count differs from the fitted training data.")

        transformed = self.imputer_.transform(values)

        if not np.isfinite(transformed).all():
            raise ValueError("Imputation produced non-finite values.")

        return transformed


def pipeline(model):
    return Pipeline([
        ("zeros", ZeroToMissing()),
        ("age", AgeClipper()),
        ("imputer", BoundedRidgeImputer()),
        ("model", model),
    ])


def scores(y, pred, prob):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    return {
        "mcc": float(matthews_corrcoef(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "average_precision": float(average_precision_score(y, prob)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def curve(ax, model, X, y, name):
    a, b, ya, yb = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=SEED,
    )

    # This preprocessing is fitted only on the internal training slice.
    prep = pipeline(clone(model))[:-1]
    a = prep.fit_transform(a)
    b = prep.transform(b)

    model = clone(model).fit(a, ya)
    total = model.n_estimators
    steps = sorted(set([1, total] + list(range(10, total + 1, 10))))

    train_scores = []
    validation_scores = []

    for n in steps:
        if name == "Random forest":
            pa = np.mean(
                [tree.predict_proba(a)[:, 1] for tree in model.estimators_[:n]],
                axis=0,
            )
            pb = np.mean(
                [tree.predict_proba(b)[:, 1] for tree in model.estimators_[:n]],
                axis=0,
            )
        else:
            pa = model.predict_proba(a, iteration_range=(0, n))[:, 1]
            pb = model.predict_proba(b, iteration_range=(0, n))[:, 1]

        train_scores.append(matthews_corrcoef(ya, pa >= 0.5))
        validation_scores.append(matthews_corrcoef(yb, pb >= 0.5))

    ax.plot(
        steps, train_scores, label="Train",
        color=plt.cm.PuBuGn(0.45),
    )
    ax.plot(
        steps, validation_scores, label="Validation",
        color=plt.cm.PuBuGn(0.85),
    )
    ax.set(xlabel="Trees / boosting rounds", ylabel="MCC")
    ax.legend()

    return {
        "steps": steps,
        "train_mcc": [float(x) for x in train_scores],
        "validation_mcc": [float(x) for x in validation_scores],
    }


def main():
    df, cleaning = load_clean_data()
    update_summary("cleaning", cleaning)

    if df[TARGET].isna().any():
        raise ValueError("Missing outcome labels must be resolved before training.")

    X = df.drop(columns=TARGET)
    y = df[TARGET].astype(int)

    models = {
        "Random forest": RandomForestClassifier(
            random_state=SEED,
            n_jobs=1,
        ),
        "XGBoost": XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=1,
            nthread=1,
        ),
    }

    # Same compact grids as before: four candidates per model.
    grids = {
        "Random forest": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 5],
        },
        "XGBoost": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [2, 4],
        },
    }

    scoring = {
        "mcc": "matthews_corrcoef",
        "balanced_accuracy": "balanced_accuracy",
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
    }

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    Path("plots").mkdir(exist_ok=True)

    records = []
    details = {}

    fig_cm, axes_cm = plt.subplots(2, 4, figsize=(17, 8))
    fig_curves, axes_curves = plt.subplots(2, 2, figsize=(12, 9))
    fig_imp, axes_imp = plt.subplots(2, 2, figsize=(13, 10))

    cm_i = 0
    model_i = 0

    for split, fraction in [("84/16", 0.16), ("68/32", 0.32)]:
        xt, xv, yt, yv = train_test_split(
            X,
            y,
            test_size=fraction,
            stratify=y,
            random_state=SEED,
        )

        for name, estimator in models.items():
            print(f"\nRunning {split} — {name}...", flush=True)

            # Default model.
            default = pipeline(clone(estimator)).fit(xt, yt)

            # The entire preprocessing pipeline is fitted inside each fold.
            search = GridSearchCV(
                pipeline(clone(estimator)),
                grids[name],
                scoring=scoring,
                refit="mcc",
                cv=cv,
                n_jobs=1,
                error_score="raise",
            )
            search.fit(xt, yt)
            tuned = search.best_estimator_

            key = f"{split} | {name}"
            details[key] = {
                "train_rows": len(xt),
                "test_rows": len(xv),
                "best_params": search.best_params_,
                "best_cv_scores": {
                    metric: float(
                        search.cv_results_[f"mean_test_{metric}"][search.best_index_]
                    )
                    for metric in scoring
                },
            }

            print("Best parameters:", search.best_params_)
            print(
                "CV MCC:",
                round(details[key]["best_cv_scores"]["mcc"], 3),
                "| CV balanced accuracy:",
                round(details[key]["best_cv_scores"]["balanced_accuracy"], 3),
            )

            for version, fitted in [("Default", default), ("Tuned", tuned)]:
                pred = fitted.predict(xv)
                prob = fitted.predict_proba(xv)[:, 1]

                records.append({
                    "split": split,
                    "model": name,
                    "version": version,
                    **scores(yv, pred, prob),
                })

                ax = axes_cm.flat[cm_i]
                cm_i += 1
                sns.heatmap(
                    confusion_matrix(yv, pred, labels=[0, 1]),
                    annot=True,
                    fmt="d",
                    cmap="PuBuGn",
                    cbar=False,
                    ax=ax,
                    xticklabels=["Negative", "Positive"],
                    yticklabels=["Negative", "Positive"],
                )
                ax.set(
                    title=f"{key} | {version}",
                    xlabel="Predicted",
                    ylabel="Actual",
                )

            ax = axes_curves.flat[model_i]
            details[key]["curve"] = curve(
                ax, tuned.named_steps["model"], xt, yt, name
            )
            ax.set_title(key)

            importance = pd.Series(
                tuned.named_steps["model"].feature_importances_,
                index=X.columns,
            ).sort_values()

            details[key]["feature_importance"] = {
                feature: float(value)
                for feature, value in importance.items()
            }

            ax = axes_imp.flat[model_i]
            model_i += 1
            ax.barh(
                importance.index,
                importance.values,
                color=plt.cm.PuBuGn(0.7),
            )
            ax.set(title=key, xlabel="Built-in importance")

    for fig, filename in [
        (fig_cm, "confusion_matrices.png"),
        (fig_curves, "training_curves.png"),
        (fig_imp, "feature_importance.png"),
    ]:
        fig.tight_layout()
        fig.savefig(Path("plots") / filename, dpi=300)
        plt.close(fig)

    update_summary("training", {
        "seed": SEED,
        "cv_folds": 10,
        "refit_metric": "mcc",
        "test_results": records,
        "models": details,
    })

    table = pd.DataFrame(records)
    print("\nTest scores and error counts:")
    print(table.round(3).to_string(index=False))
    print("\nCompare splits cautiously: they have different test sets.")


if __name__ == "__main__":
    main()