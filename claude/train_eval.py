"""
Random forest and XGBoost on two stratified splits (84/16 and 68/32, seed 163).

Leakage rules
- Every learned step (zero->NaN is stateless; the Age clip bounds and the Ridge
  imputer) sits inside a pipeline and is fitted on the training rows only.
  Grid-search folds refit the whole pipeline, so each fold's preprocessing is
  learned from that fold's training rows.
- Validation is carved from the training fold. It feeds the learning curves and
  permutation importance only.
- The test set is scored once per model, at threshold 0.5. Nothing is tuned on it.

Per split
1. Default RF (100 trees) and default XGBoost, fitted on the full training fold.
2. Grid search (8 combinations x 10 stratified folds), refit on MCC, for each model.
3. Tuned models, fitted on the full training fold.
4. Metrics, bootstrap CI for test MCC, false negatives vs false positives.

Writes plots/ (confusion matrices, learning curves, feature importance) and the
"modelling" key of results_summary.json.

Run after clean_data.py (it reads the cleaning from clean_data.load_clean()).
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import colormaps
from pathlib import Path
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, cohen_kappa_score, confusion_matrix, f1_score, log_loss,
    make_scorer, matthews_corrcoef, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from clean_data import TARGET, load_clean, update_summary

HERE = Path(__file__).resolve().parent
PLOTS = HERE / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)

SEED = 163
AGE = "Age"
ZERO_COLS = ["glucose_level (mg/dL)", "Blood Pressure", "SKIN_THICKNESS",
             "Insulin (mu U/ml)", "BMI"]
SPLITS = {"84_16": 0.16, "68_32": 0.32}
N_FOLDS = 10
N_BOOT = 1000
CMAP = colormaps["PuBuGn"]
C_TRAIN, C_VAL = CMAP(0.45), CMAP(0.9)

RF_GRID = {
    "clf__max_depth": [None, 8],
    "clf__min_samples_leaf": [1, 3],
    "clf__max_features": ["sqrt", 0.5],
}
XGB_GRID = {
    "clf__max_depth": [3, 5],
    "clf__learning_rate": [0.05, 0.1],
    "clf__n_estimators": [150, 300],
}


# ---- preprocessing (all learned state lives here) ---------------------------
class ZeroToNaN(BaseEstimator, TransformerMixin):
    """Stateless. Casts to float64 first, then sets zeros in the physiological columns to NaN."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X = X.astype({c: "float64" for c in self.columns})
        for c in self.columns:
            X[c] = X[c].replace(0.0, np.nan)
        return X


class AgeClipper(BaseEstimator, TransformerMixin):
    """Learns the 1st and 99th percentile of Age from the rows it is fitted on."""

    def __init__(self, column=AGE, lower_q=0.01, upper_q=0.99):
        self.column = column
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X, y=None):
        vals = X[self.column].dropna()
        self.lower_ = float(vals.quantile(self.lower_q))
        self.upper_ = float(vals.quantile(self.upper_q))
        return self

    def transform(self, X):
        X = X.copy()
        X[self.column] = X[self.column].astype("float64").clip(self.lower_, self.upper_)
        return X


class FiniteRidge(Ridge):
    """Ridge with an einsum predict that refuses non-finite inputs or outputs.

    Avoids the matmul warnings on some NumPy/BLAS builds and makes a bad value
    fail loudly inside the imputer instead of propagating silently.
    """

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        if not np.isfinite(X).all():
            raise ValueError("FiniteRidge.predict: non-finite values in input")
        coef = np.asarray(self.coef_, dtype=np.float64)
        pred = np.einsum("ij,j->i", X, coef) + float(self.intercept_)
        if not np.isfinite(pred).all():
            raise ValueError("FiniteRidge.predict: non-finite prediction")
        return pred


def make_prep() -> Pipeline:
    return Pipeline([
        ("zero_to_nan", ZeroToNaN(ZERO_COLS)),
        ("age_clip", AgeClipper(AGE)),
        ("impute", IterativeImputer(
            estimator=FiniteRidge(alpha=1.0), max_iter=25,
            random_state=SEED, sample_posterior=False)),
    ])


def make_model_pipeline(classifier) -> Pipeline:
    return Pipeline(list(make_prep().steps) + [("clf", classifier)])


def default_rf():
    return RandomForestClassifier(random_state=SEED, n_jobs=1)


def tuned_base_rf():
    return RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1)


def default_xgb():
    return XGBClassifier(eval_metric="logloss", random_state=SEED,
                         n_jobs=1, nthread=1, tree_method="hist")


def strip_prefix(params: dict) -> dict:
    return {k.replace("clf__", ""): v for k, v in params.items()}


# ---- metrics -----------------------------------------------------------------
def all_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall_sensitivity": recall_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "npv": tn / (tn + fn) if (tn + fn) else np.nan,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "brier": brier_score_loss(y_true, y_prob),
        "log_loss": log_loss(y_true, np.clip(y_prob, 1e-15, 1 - 1e-15)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "fnr": fn / (fn + tp) if (fn + tp) else np.nan,
        "fpr": fp / (fp + tn) if (fp + tn) else np.nan,
    }


def bootstrap_mcc_ci(y_true, y_prob, n: int = N_BOOT, seed: int = SEED):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_prob) >= 0.5).astype(int)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(matthews_corrcoef(y_true[idx], y_pred[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _curve_row(step, ta, tb, ys, yv):
    return {
        "step": step,
        "mcc_train": matthews_corrcoef(ys, ta >= 0.5),
        "mcc_val": matthews_corrcoef(yv, tb >= 0.5),
        "logloss_train": log_loss(ys, np.clip(ta, 1e-15, 1 - 1e-15)),
        "logloss_val": log_loss(yv, np.clip(tb, 1e-15, 1 - 1e-15)),
    }


# ---- learning curves on the carved validation set ----------------------------
def rf_curve(params: dict, n_trees: int, Xs, ys, Xv, yv) -> pd.DataFrame:
    prep = make_prep()
    A = prep.fit_transform(Xs, ys)
    B = prep.transform(Xv)
    rf = RandomForestClassifier(n_estimators=n_trees, random_state=SEED,
                                n_jobs=1, **params).fit(A, ys)
    pa = np.array([t.predict_proba(A)[:, 1] for t in rf.estimators_])
    pb = np.array([t.predict_proba(B)[:, 1] for t in rf.estimators_])
    rows = [_curve_row(k, pa[:k].mean(0), pb[:k].mean(0), ys, yv)
            for k in range(1, n_trees + 1)]
    return pd.DataFrame(rows)


def xgb_curve(params: dict, Xs, ys, Xv, yv) -> pd.DataFrame:
    prep = make_prep()
    A = prep.fit_transform(Xs, ys)
    B = prep.transform(Xv)
    m = XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=1,
                      nthread=1, tree_method="hist", **params).fit(A, ys)
    n_rounds = int(m.get_booster().num_boosted_rounds())
    rows = []
    for k in range(1, n_rounds + 1):
        ta = m.predict_proba(A, iteration_range=(0, k))[:, 1]
        tb = m.predict_proba(B, iteration_range=(0, k))[:, 1]
        rows.append(_curve_row(k, ta, tb, ys, yv))
    return pd.DataFrame(rows)


def curve_summary(cur: pd.DataFrame) -> dict:
    last = cur.iloc[-1]
    return {
        "steps": int(last["step"]),
        "final_mcc_train": float(last["mcc_train"]),
        "final_mcc_val": float(last["mcc_val"]),
        "final_logloss_train": float(last["logloss_train"]),
        "final_logloss_val": float(last["logloss_val"]),
        "best_mcc_val": float(cur["mcc_val"].max()),
        "best_mcc_val_step": int(cur.loc[cur["mcc_val"].idxmax(), "step"]),
        "best_logloss_val_step": int(cur.loc[cur["logloss_val"].idxmin(), "step"]),
    }


# ---- one split ---------------------------------------------------------------
def run_split(tag: str, test_frac: float, df: pd.DataFrame, features: list[str]) -> dict:
    X_all = df[features]
    y_all = df[TARGET].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_all, y_all, test_size=test_frac, stratify=y_all, random_state=SEED)
    X_sub, X_val, y_sub, y_val = train_test_split(
        X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=SEED)

    out = {"sizes": {"train": len(X_tr), "test": len(X_te),
                     "train_sub": len(X_sub), "validation": len(X_val)},
           "test_metrics": [], "train_metrics": [], "bootstrap_mcc_ci": [],
           "false_negatives_vs_positives": [], "cv": {}, "learning_curves": {},
           "importance": {}, "confusion": {}}

    # 10-fold grid search inside the training fold, refit on MCC
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    scoring = {
        "mcc": make_scorer(matthews_corrcoef),
        "balanced_accuracy": "balanced_accuracy",
        "roc_auc": "roc_auc",
        "neg_log_loss": "neg_log_loss",
    }
    gs = {
        "RF": GridSearchCV(make_model_pipeline(tuned_base_rf()), RF_GRID, cv=cv,
                           scoring=scoring, refit="mcc", n_jobs=1).fit(X_tr, y_tr),
        "XGB": GridSearchCV(make_model_pipeline(default_xgb()), XGB_GRID, cv=cv,
                            scoring=scoring, refit="mcc", n_jobs=1).fit(X_tr, y_tr),
    }
    for name, g in gs.items():
        i = g.best_index_
        out["cv"][name] = {
            "best_params": strip_prefix(g.best_params_),
            "cv_mcc_mean": float(g.cv_results_["mean_test_mcc"][i]),
            "cv_mcc_std": float(g.cv_results_["std_test_mcc"][i]),
            "cv_balanced_accuracy_mean": float(g.cv_results_["mean_test_balanced_accuracy"][i]),
            "cv_roc_auc_mean": float(g.cv_results_["mean_test_roc_auc"][i]),
        }

    # Final models on the full training fold
    models = {
        ("RF", "default"): make_model_pipeline(default_rf()).fit(X_tr, y_tr),
        ("RF", "tuned"): gs["RF"].best_estimator_,
        ("XGB", "default"): make_model_pipeline(default_xgb()).fit(X_tr, y_tr),
        ("XGB", "tuned"): gs["XGB"].best_estimator_,
    }
    for (name, variant), pipe in models.items():
        key = f"{name} {variant}"
        p_tr = pipe.predict_proba(X_tr)[:, 1]
        p_te = pipe.predict_proba(X_te)[:, 1]
        m_te = all_metrics(y_te, p_te)
        out["test_metrics"].append({"model": name, "variant": variant, **m_te})
        out["train_metrics"].append({"model": name, "variant": variant,
                                     **all_metrics(y_tr, p_tr)})
        out["confusion"][key] = [[m_te["tn"], m_te["fp"]], [m_te["fn"], m_te["tp"]]]
        lo, hi = bootstrap_mcc_ci(y_te, p_te)
        out["bootstrap_mcc_ci"].append({"model": name, "variant": variant,
                                        "test_mcc": m_te["mcc"],
                                        "ci95_low": lo, "ci95_high": hi})
        out["false_negatives_vs_positives"].append({
            "model": name, "variant": variant,
            "false_negatives": m_te["fn"], "false_positives": m_te["fp"],
            "fnr": m_te["fnr"], "fpr": m_te["fpr"],
            "fn_to_fp_ratio": m_te["fn"] / m_te["fp"] if m_te["fp"] else None})

    # Learning curves on the carved validation set
    rf_p = out["cv"]["RF"]["best_params"]
    xgb_p = out["cv"]["XGB"]["best_params"]
    curves = {
        "RF default": rf_curve({}, 100, X_sub, y_sub, X_val, y_val),
        "RF tuned": rf_curve(rf_p, 300, X_sub, y_sub, X_val, y_val),
        "XGB default": xgb_curve({}, X_sub, y_sub, X_val, y_val),
        "XGB tuned": xgb_curve(xgb_p, X_sub, y_sub, X_val, y_val),
    }
    out["learning_curves"] = {k: curve_summary(v) for k, v in curves.items()}

    # Feature importance
    rf_t = models[("RF", "tuned")].named_steps["clf"]
    xgb_t = models[("XGB", "tuned")].named_steps["clf"]
    mdi = pd.Series(rf_t.feature_importances_, index=features)
    raw_gain = xgb_t.get_booster().get_score(importance_type="gain")
    gain = pd.Series({features[int(k[1:])]: v for k, v in raw_gain.items()}
                     ).reindex(features).fillna(0.0)
    gain = gain / gain.sum()

    perm = {}
    for name, est in [
        ("RF", make_model_pipeline(RandomForestClassifier(
            n_estimators=300, random_state=SEED, n_jobs=1, **rf_p))),
        ("XGB", make_model_pipeline(XGBClassifier(
            eval_metric="logloss", random_state=SEED, n_jobs=1, nthread=1,
            tree_method="hist", **xgb_p))),
    ]:
        est.fit(X_sub, y_sub)
        pi = permutation_importance(est, X_val, y_val,
                                    scoring=make_scorer(matthews_corrcoef),
                                    n_repeats=20, random_state=SEED, n_jobs=1)
        perm[name] = pd.Series(pi.importances_mean, index=features)

    out["importance"] = {
        "RF impurity (MDI)": mdi.to_dict(),
        "XGB gain (normalised)": gain.to_dict(),
        "RF permutation (val MCC drop)": perm["RF"].to_dict(),
        "XGB permutation (val MCC drop)": perm["XGB"].to_dict(),
    }
    out["_curves"] = curves      # kept in memory for plotting only, removed before saving
    out["_importance"] = {
        "RF impurity (MDI)": mdi, "XGB gain (normalised)": gain,
        "RF permutation (val MCC drop)": perm["RF"], "XGB permutation (val MCC drop)": perm["XGB"],
    }
    return out


# ---- plots -------------------------------------------------------------------
def plot_confusions(results: dict) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    for r, tag in enumerate(SPLITS):
        for c, key in enumerate(["RF default", "RF tuned", "XGB default", "XGB tuned"]):
            ax = axes[r, c]
            cm = np.array(results[tag]["confusion"][key])
            sns.heatmap(cm, annot=True, fmt="d", cmap="PuBuGn", cbar=False, ax=ax,
                        xticklabels=["Neg", "Pos"], yticklabels=["Neg", "Pos"])
            ax.set_title(f"{tag} | {key}")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(PLOTS / "confusion_matrices.png", dpi=300)
    plt.close(fig)


def plot_learning_curves(results: dict, metric: str, fname: str) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for r, tag in enumerate(SPLITS):
        for c, key in enumerate(["RF default", "RF tuned", "XGB default", "XGB tuned"]):
            ax = axes[r, c]
            cur = results[tag]["_curves"][key]
            ax.plot(cur["step"], cur[f"{metric}_train"], color=C_TRAIN, label="train")
            ax.plot(cur["step"], cur[f"{metric}_val"], color=C_VAL, label="validation")
            ax.set_title(f"{tag} | {key}")
            ax.set_xlabel("trees" if key.startswith("RF") else "boosting rounds")
            ax.set_ylabel("MCC" if metric == "mcc" else "log loss")
            sns.despine(ax=ax)
            if r == 0 and c == 0:
                ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(PLOTS / fname, dpi=300)
    plt.close(fig)


def plot_importance(results: dict) -> None:
    keys = ["RF impurity (MDI)", "XGB gain (normalised)",
            "RF permutation (val MCC drop)", "XGB permutation (val MCC drop)"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for r, tag in enumerate(SPLITS):
        for c, key in enumerate(keys):
            ax = axes[r, c]
            s = results[tag]["_importance"][key].sort_values()
            ax.barh(s.index, s.values, color=CMAP(0.75))
            ax.set_title(f"{tag} | {key}", fontsize=10)
            sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "feature_importance.png", dpi=300)
    plt.close(fig)


def main() -> None:
    df = load_clean()
    features = [c for c in df.columns if c != TARGET]

    results = {tag: run_split(tag, frac, df, features) for tag, frac in SPLITS.items()}

    plot_confusions(results)
    plot_learning_curves(results, "mcc", "learning_curves_mcc.png")
    plot_learning_curves(results, "logloss", "learning_curves_logloss.png")
    plot_importance(results)

    # Strip in-memory objects before saving the numbers
    payload = {}
    for tag, res in results.items():
        payload[tag] = {k: v for k, v in res.items() if not k.startswith("_")}
    update_summary("modelling", {
        "seed": SEED,
        "splits": payload,
        "plots": sorted(p.name for p in PLOTS.glob("*.png")),
    })

    print("Test metrics")
    for tag, res in results.items():
        t = pd.DataFrame(res["test_metrics"])
        print(f"\n{tag}  (train {res['sizes']['train']}, test {res['sizes']['test']})")
        print(t[["model", "variant", "accuracy", "balanced_accuracy", "mcc", "f1",
                 "roc_auc", "pr_auc", "fn", "fp"]].round(3).to_string(index=False))
    print(f"\nWrote plots to {PLOTS} and the 'modelling' key to results_summary.json")


if __name__ == "__main__":
    main()