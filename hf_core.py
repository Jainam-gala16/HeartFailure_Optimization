"""
Core logic for the Heart Failure reproducibility dashboard.

Everything that is *not* UI lives here: data loading, model definitions,
the 100-split evaluation, feature importance, statistical tests and the
saving / loading of trained artifacts. Both `train.py` and `app.py` import
from this file, so the dashboard always shows exactly what the training
script produced.

Reproduces: Chicco & Jurman (2020), "Machine learning can predict survival of
patients with heart failure from serum creatinine and ejection fraction alone",
BMC Medical Informatics and Decision Making 20:16.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu, spearmanr
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    StratifiedShuffleSplit,
    cross_val_predict,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"

LOCAL_DATA_FILES = [
    DATA_DIR / "heart_failure.csv",
    DATA_DIR / "heart_failure_clinical_records_dataset.csv",  # Kaggle / UCI file name
]

TARGET = "death_event"
RANDOM_STATE = 42

# --------------------------------------------------------------------------
# Feature metadata (labels, units, input ranges for the prediction tool)
# --------------------------------------------------------------------------
FEATURE_INFO: dict[str, dict] = {
    "age": dict(label="Age", unit="years", kind="numeric", min=18, max=100, default=60, step=1,
                help="Age of the patient."),
    "anaemia": dict(label="Anaemia", unit="", kind="binary", default=0,
                    help="Decrease of red blood cells or hemoglobin."),
    "creatinine_phosphokinase": dict(label="Creatinine phosphokinase (CPK)", unit="mcg/L", kind="numeric",
                                     min=0, max=10000, default=250, step=1,
                                     help="Level of the CPK enzyme in the blood."),
    "diabetes": dict(label="Diabetes", unit="", kind="binary", default=0,
                     help="Whether the patient has diabetes."),
    "ejection_fraction": dict(label="Ejection fraction", unit="%", kind="numeric", min=5, max=85,
                              default=38, step=1,
                              help="Percentage of blood leaving the heart at each contraction."),
    "high_blood_pressure": dict(label="High blood pressure", unit="", kind="binary", default=0,
                                help="Whether the patient has hypertension."),
    "platelets": dict(label="Platelets", unit="kiloplatelets/mL", kind="numeric", min=10000,
                      max=900000, default=263000, step=1000, help="Platelets in the blood."),
    "serum_creatinine": dict(label="Serum creatinine", unit="mg/dL", kind="numeric", min=0.3, max=10.0,
                             default=1.1, step=0.1, help="Level of serum creatinine in the blood."),
    "serum_sodium": dict(label="Serum sodium", unit="mEq/L", kind="numeric", min=100, max=160,
                         default=137, step=1, help="Level of serum sodium in the blood."),
    "sex": dict(label="Sex", unit="", kind="binary", default=1, help="0 = female, 1 = male."),
    "smoking": dict(label="Smoking", unit="", kind="binary", default=0,
                    help="Whether the patient smokes."),
    "time": dict(label="Follow-up period", unit="days", kind="numeric", min=0, max=300, default=130,
                 step=1, help="Follow-up period (excluded from the models)."),
}

BINARY_FEATURES = [f for f, i in FEATURE_INFO.items() if i["kind"] == "binary"]
NUMERIC_FEATURES = [f for f, i in FEATURE_INFO.items() if i["kind"] == "numeric"]

# Same choices as the notebook: exclude follow-up time and the outcome.
FULL_FEATURES = [
    "age", "anaemia", "creatinine_phosphokinase", "diabetes", "ejection_fraction",
    "high_blood_pressure", "platelets", "serum_creatinine", "serum_sodium", "sex", "smoking",
]
TWO_FEATURES = ["serum_creatinine", "ejection_fraction"]

FEATURE_SETS = {
    "Full Model": FULL_FEATURES,
    "Two-Feature Model": TWO_FEATURES,
}

METRICS = ["MCC", "F1", "Accuracy", "Sensitivity", "Specificity", "PR AUC", "ROC AUC"]


def label(feature: str) -> str:
    info = FEATURE_INFO.get(feature)
    return info["label"] if info else feature


# --------------------------------------------------------------------------
# Models (identical to the notebook)
# --------------------------------------------------------------------------
def make_models() -> dict:
    return {
        "Random Forest": RandomForestClassifier(n_estimators=500, random_state=RANDOM_STATE, n_jobs=-1),
        "Gaussian Naive Bayes": GaussianNB(),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "K-Nearest Neighbors": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(n_neighbors=5)),
        ]),
    }


MODEL_NAMES = list(make_models().keys())


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def load_data() -> pd.DataFrame:
    """Load the UCI heart failure dataset (299 patients).

    Order of preference:
      1. a local CSV in ./data (works offline and on Streamlit Cloud)
      2. download via `ucimlrepo` (id=519), then cache to ./data/heart_failure.csv
    """
    for path in LOCAL_DATA_FILES:
        if path.exists():
            return _normalise_columns(pd.read_csv(path))

    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "Dataset not found. Put the UCI CSV in data/heart_failure.csv "
            "or `pip install ucimlrepo`."
        ) from exc

    hf = fetch_ucirepo(id=519)
    df = pd.concat([hf.data.features, hf.data.targets], axis=1)
    df = _normalise_columns(df)
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(LOCAL_DATA_FILES[0], index=False)
    return df


# --------------------------------------------------------------------------
# Metrics / evaluation
# --------------------------------------------------------------------------
def score(y_true, y_pred, y_prob) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "MCC": matthews_corrcoef(y_true, y_pred),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Sensitivity": recall_score(y_true, y_pred, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "PR AUC": average_precision_score(y_true, y_prob),
        "ROC AUC": roc_auc_score(y_true, y_prob),
    }


def evaluate_models(df: pd.DataFrame, n_splits: int = 100, test_size: float = 0.30,
                    progress=None) -> pd.DataFrame:
    """Repeated stratified 70/30 splits, exactly like the notebook. One row per split."""
    y = df[TARGET].astype(int)
    models = make_models()
    splitter = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=RANDOM_STATE)
    splits = list(splitter.split(df[FULL_FEATURES], y))

    rows = []
    total = len(FEATURE_SETS) * len(models) * n_splits
    done = 0
    for fs_name, cols in FEATURE_SETS.items():
        X = df[cols]
        for model_name, model in models.items():
            for split_id, (tr, te) in enumerate(splits):
                est = clone(model).fit(X.iloc[tr], y.iloc[tr])
                pred = est.predict(X.iloc[te])
                prob = est.predict_proba(X.iloc[te])[:, 1]
                rows.append({"Feature Set": fs_name, "Model": model_name, "Split": split_id,
                             **score(y.iloc[te], pred, prob)})
                done += 1
                if progress and done % 20 == 0:
                    progress(done / total, f"{fs_name} · {model_name} · split {split_id + 1}/{n_splits}")
    return pd.DataFrame(rows)


def summarise_results(split_results: pd.DataFrame) -> pd.DataFrame:
    """Mean and std per (feature set, model) – long format."""
    long = split_results.melt(id_vars=["Feature Set", "Model", "Split"], value_vars=METRICS,
                              var_name="Metric", value_name="Value")
    return (long.groupby(["Feature Set", "Model", "Metric"])["Value"]
            .agg(Mean="mean", Std="std", Median="median").reset_index())


# --------------------------------------------------------------------------
# Statistical tests (notebook cell 10)
# --------------------------------------------------------------------------
def statistical_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feat in FULL_FEATURES:
        if feat in BINARY_FEATURES:
            stat, p, _, _ = chi2_contingency(pd.crosstab(df[feat], df[TARGET]))
            test = "Chi-square"
        else:
            stat, p = mannwhitneyu(df.loc[df[TARGET] == 0, feat], df.loc[df[TARGET] == 1, feat],
                                   alternative="two-sided")
            test = "Mann-Whitney U"
        rows.append({"Feature": feat, "Test": test, "Statistic": stat, "P-value": p})
    out = pd.DataFrame(rows).sort_values("P-value").reset_index(drop=True)
    out["Rank"] = np.arange(1, len(out) + 1)
    return out


# --------------------------------------------------------------------------
# Feature importance (notebook cells 11-14, with the ranking bugs fixed)
# --------------------------------------------------------------------------
def feature_importance(df: pd.DataFrame, n_repeats: int = 50):
    """Returns (permutation_df, model_specific_df).

    permutation_df  – permutation importance (ROC AUC drop) for every model & feature set
    model_specific_df – RF Gini (MDI) importance and Logistic Regression standardised coefficients
    """
    y = df[TARGET].astype(int)
    perm_rows, spec_rows = [], []
    for fs_name, cols in FEATURE_SETS.items():
        X_tr, X_te, y_tr, y_te = train_test_split(df[cols], y, test_size=0.30,
                                                  random_state=RANDOM_STATE, stratify=y)
        for model_name, model in make_models().items():
            est = clone(model).fit(X_tr, y_tr)
            perm = permutation_importance(est, X_te, y_te, scoring="roc_auc",
                                          n_repeats=n_repeats, random_state=RANDOM_STATE, n_jobs=-1)
            for i, feat in enumerate(cols):
                perm_rows.append({"Feature Set": fs_name, "Model": model_name, "Feature": feat,
                                  "Importance": perm.importances_mean[i], "Std": perm.importances_std[i]})
            if model_name == "Random Forest":
                for i, feat in enumerate(cols):
                    # FIX: the notebook stored the whole array here instead of element [i]
                    spec_rows.append({"Feature Set": fs_name, "Model": model_name, "Feature": feat,
                                      "Method": "Gini (MDI)",
                                      "Importance": est.feature_importances_[i],
                                      "Signed": est.feature_importances_[i]})
            if model_name == "Logistic Regression":
                coefs = est.named_steps["classifier"].coef_[0]
                for i, feat in enumerate(cols):
                    spec_rows.append({"Feature Set": fs_name, "Model": model_name, "Feature": feat,
                                      "Method": "|Standardised coefficient|",
                                      "Importance": abs(coefs[i]), "Signed": coefs[i]})
    return pd.DataFrame(perm_rows), pd.DataFrame(spec_rows)


def ranking_table(perm_df: pd.DataFrame, spec_df: pd.DataFrame, stat_df: pd.DataFrame) -> pd.DataFrame:
    """One row per feature (full model), one rank column per method.

    FIX vs notebook cell 13: the notebook's "Gini_Rank" was built from the permutation
    table for *all* models stacked together (so features appeared several times and the
    Spearman correlations were computed on duplicated rows). Here every ranking is
    computed once, on the full feature set only.
    """
    full = "Full Model"

    def rank(frame, col="Importance"):
        f = frame.sort_values(col, ascending=False).reset_index(drop=True)
        return dict(zip(f["Feature"], range(1, len(f) + 1)))

    ranks = pd.DataFrame({"Feature": FULL_FEATURES})
    for model in MODEL_NAMES:
        sub = perm_df[(perm_df["Feature Set"] == full) & (perm_df["Model"] == model)]
        ranks[f"Permutation · {model}"] = ranks["Feature"].map(rank(sub))
    gini = spec_df[(spec_df["Feature Set"] == full) & (spec_df["Method"] == "Gini (MDI)")]
    ranks["RF Gini (MDI)"] = ranks["Feature"].map(rank(gini))
    coef = spec_df[(spec_df["Feature Set"] == full) & (spec_df["Method"] != "Gini (MDI)")]
    ranks["LR |coefficient|"] = ranks["Feature"].map(rank(coef))
    ranks["Statistical test (p-value)"] = ranks["Feature"].map(dict(zip(stat_df["Feature"], stat_df["Rank"])))
    rank_cols = [c for c in ranks.columns if c != "Feature"]
    ranks["Mean rank"] = ranks[rank_cols].mean(axis=1)
    return ranks.sort_values("Mean rank").reset_index(drop=True)


def rank_agreement(ranks: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ranks.columns if c not in ("Feature", "Mean rank")]
    mat = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for a in cols:
        for b in cols:
            mat.loc[a, b] = spearmanr(ranks[a], ranks[b]).statistic
    return mat


# --------------------------------------------------------------------------
# Final models + out-of-fold predictions
# --------------------------------------------------------------------------
def fit_final_models(df: pd.DataFrame) -> dict:
    """Fit every model on all 299 patients for each feature set (used by the prediction tool)."""
    y = df[TARGET].astype(int)
    return {(fs, m): clone(est).fit(df[cols], y)
            for fs, cols in FEATURE_SETS.items()
            for m, est in make_models().items()}


def out_of_fold_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """5-fold out-of-fold risk for every patient & model – honest 'population' of risks
    to place a new patient on (in-sample RF probabilities are overfit)."""
    y = df[TARGET].astype(int)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    out = pd.DataFrame({TARGET: y})
    for fs, cols in FEATURE_SETS.items():
        for m, est in make_models().items():
            out[f"{fs}|{m}"] = cross_val_predict(clone(est), df[cols], y, cv=cv,
                                                 method="predict_proba")[:, 1]
    return out


# --------------------------------------------------------------------------
# Artifacts
# --------------------------------------------------------------------------
def build_artifacts(df: pd.DataFrame, n_splits: int = 100, n_repeats: int = 50, progress=None,
                    save: bool = True, out_dir: Path = ARTIFACT_DIR) -> dict:
    def step(frac, msg):
        if progress:
            progress(frac, msg)

    split_results = evaluate_models(df, n_splits=n_splits,
                                    progress=lambda f, m: step(0.75 * f, m))
    step(0.78, "Permutation importance…")
    perm_df, spec_df = feature_importance(df, n_repeats=n_repeats)
    step(0.88, "Statistical tests…")
    stat_df = statistical_tests(df)
    step(0.90, "Fitting final models…")
    models = fit_final_models(df)
    step(0.95, "Out-of-fold predictions…")
    oof = out_of_fold_predictions(df)

    import sklearn
    meta = {"n_splits": n_splits, "n_repeats": n_repeats, "test_size": 0.30,
            "random_state": RANDOM_STATE, "n_patients": int(len(df)),
            "sklearn_version": sklearn.__version__,
            "created": datetime.now().strftime("%Y-%m-%d %H:%M")}

    art = dict(split_results=split_results, perm=perm_df, spec=spec_df, stats=stat_df,
               models=models, oof=oof, meta=meta)
    if save:
        save_artifacts(art, out_dir)
    step(1.0, "Done")
    return art


def save_artifacts(art: dict, out_dir: Path = ARTIFACT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    art["split_results"].to_csv(out_dir / "split_results.csv", index=False)
    art["perm"].to_csv(out_dir / "permutation_importance.csv", index=False)
    art["spec"].to_csv(out_dir / "model_importance.csv", index=False)
    art["stats"].to_csv(out_dir / "statistical_tests.csv", index=False)
    art["oof"].to_csv(out_dir / "oof_predictions.csv", index=False)
    joblib.dump(art["models"], out_dir / "models.joblib", compress=3)
    (out_dir / "meta.json").write_text(json.dumps(art["meta"], indent=2))


def artifacts_exist(out_dir: Path = ARTIFACT_DIR) -> bool:
    needed = ["split_results.csv", "permutation_importance.csv", "model_importance.csv",
              "statistical_tests.csv", "oof_predictions.csv", "models.joblib", "meta.json"]
    return all((out_dir / n).exists() for n in needed)


def load_artifacts(out_dir: Path = ARTIFACT_DIR) -> dict:
    return dict(
        split_results=pd.read_csv(out_dir / "split_results.csv"),
        perm=pd.read_csv(out_dir / "permutation_importance.csv"),
        spec=pd.read_csv(out_dir / "model_importance.csv"),
        stats=pd.read_csv(out_dir / "statistical_tests.csv"),
        oof=pd.read_csv(out_dir / "oof_predictions.csv"),
        models=joblib.load(out_dir / "models.joblib"),
        meta=json.loads((out_dir / "meta.json").read_text()),
    )


# --------------------------------------------------------------------------
# Published / reference results
# --------------------------------------------------------------------------
def load_reference_results() -> pd.DataFrame:
    """Paper results + authors'-code results (long format), from the CSVs in ./data."""
    frames = []
    for fname, source in [("paper_results.csv", "Paper"),
                          ("authors_code_results.csv", "Authors' code")]:
        path = DATA_DIR / fname
        if not path.exists():
            continue
        f = pd.read_csv(path, comment="#")
        f["Source"] = source
        frames.append(f)
    if not frames:
        return pd.DataFrame(columns=["Source", "Feature Set", "Model", "Paper name", "Metric", "Value"])
    wide = pd.concat(frames, ignore_index=True)
    long = wide.melt(id_vars=["Source", "Feature Set", "Model", "Paper name"],
                     value_vars=[m for m in METRICS if m in wide.columns],
                     var_name="Metric", value_name="Value")
    return long.dropna(subset=["Value"])
