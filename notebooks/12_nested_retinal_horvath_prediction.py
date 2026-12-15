# Databricks notebook source
# MAGIC %md
# MAGIC # Nested retinal + Horvath disease-prediction analysis
# MAGIC
# MAGIC This notebook compares four **prespecified** models on identical participants
# MAGIC and identical held-out folds:
# MAGIC
# MAGIC 1. Clinical base model
# MAGIC 2. Base + Horvath acceleration
# MAGIC 3. Base + retinal acceleration
# MAGIC 4. Base + Horvath + retinal acceleration
# MAGIC
# MAGIC Horvath is the primary DNAm comparator because it was selected before this
# MAGIC analysis as the available general-purpose DNAm clock. Hannum can be run only
# MAGIC as a clearly labeled sensitivity by changing the widget. Do not choose between
# MAGIC clocks after comparing their results.
# MAGIC
# MAGIC Binary outcomes use five-fold out-of-fold logistic prediction. Overall disease
# MAGIC burden uses five-fold out-of-fold Poisson mean prediction. All preprocessing is
# MAGIC learned within the training fold. Paired participant bootstraps quantify changes
# MAGIC in held-out metrics. Conventional likelihood-ratio tests are reported separately
# MAGIC and FDR-corrected within analysis stage; they are not substitutes for held-out
# MAGIC prediction.
# MAGIC
# MAGIC Use a Databricks ML Runtime or install the pinned minimum dependencies from
# MAGIC `requirements-nested-prediction.txt` before running this notebook.

# COMMAND ----------

from __future__ import annotations

import io
import json
import os
import platform
import sys
import warnings
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, PoissonRegressor
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_poisson_deviance,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import statsmodels.api as sm


def widget(name: str, default: str, label: str) -> str:
    """Read a Databricks text widget, with an environment-variable fallback."""
    try:
        dbutils.widgets.text(name, default, label)  # noqa: F821
        return dbutils.widgets.get(name)  # noqa: F821
    except Exception:
        return os.environ.get(name.upper(), default)


PRIVATE_SOURCE = widget(
    "private_source",
    "/Volumes/REPLACE_ME/CLSA/01_private",
    "Directory or ZIP containing the two private parquet inputs",
)
OUTPUT_ROOT = widget(
    "output_root",
    "/Volumes/REPLACE_ME/CLSA/08_nested_retinal_horvath_prediction",
    "Output directory",
)
PRIMARY_DNAM = widget("primary_dnam", "horvath", "Primary DNAm clock: horvath or hannum").lower()
N_SPLITS = int(widget("n_splits", "5", "Cross-validation folds"))
BOOTSTRAPS = int(widget("bootstraps", "2000", "Paired bootstrap repetitions"))
SEED = int(widget("seed", "20261214", "Random seed"))
INCLUDE_BMI = widget("include_bmi", "auto", "BMI: auto, true, or false").lower()
EXTRA_NUMERIC = [x.strip() for x in widget("extra_numeric_covariates", "", "Comma-separated numeric covariates").split(",") if x.strip()]
EXTRA_CATEGORICAL = [x.strip() for x in widget("extra_categorical_covariates", "", "Comma-separated categorical covariates").split(",") if x.strip()]

if PRIMARY_DNAM not in {"horvath", "hannum"}:
    raise ValueError("primary_dnam must be 'horvath' or 'hannum'")
if N_SPLITS < 3:
    raise ValueError("Use at least three cross-validation folds")
if BOOTSTRAPS < 200:
    raise ValueError("Use at least 200 bootstrap repetitions; 2000 is the reporting default")


@dataclass(frozen=True)
class AnalysisConfig:
    private_source: str
    output_root: str
    primary_dnam: str
    n_splits: int
    bootstraps: int
    seed: int
    include_bmi: str
    extra_numeric_covariates: tuple[str, ...]
    extra_categorical_covariates: tuple[str, ...]


CONFIG = AnalysisConfig(
    private_source=PRIVATE_SOURCE,
    output_root=OUTPUT_ROOT,
    primary_dnam=PRIMARY_DNAM,
    n_splits=N_SPLITS,
    bootstraps=BOOTSTRAPS,
    seed=SEED,
    include_bmi=INCLUDE_BMI,
    extra_numeric_covariates=tuple(EXTRA_NUMERIC),
    extra_categorical_covariates=tuple(EXTRA_CATEGORICAL),
)

# COMMAND ----------

DISEASES = {
    "diabetes": "Diabetes",
    "hypertension": "Hypertension",
    "heart_disease": "Heart disease",
    "asthma_or_copd": "Asthma or COPD",
    "osteoporosis": "Osteoporosis",
    "low_back_pain": "Low back pain",
    "arthritis_any": "Arthritis",
    "cancer": "Cancer",
}

CLOCK_COLUMNS = {
    "retinal": "z_retinal_acceleration",
    "horvath": "z_horvath_acceleration",
    "hannum": "z_hannum_acceleration",
}

MODEL_CLOCKS = {
    "clinical_base": [],
    "base_plus_dnam": [CLOCK_COLUMNS[PRIMARY_DNAM]],
    "base_plus_retinal": [CLOCK_COLUMNS["retinal"]],
    "base_plus_both": [CLOCK_COLUMNS[PRIMARY_DNAM], CLOCK_COLUMNS["retinal"]],
}

COMPARISONS = {
    "dnam_vs_base": ("clinical_base", "base_plus_dnam"),
    "retinal_vs_base": ("clinical_base", "base_plus_retinal"),
    "both_vs_base": ("clinical_base", "base_plus_both"),
    "retinal_beyond_dnam": ("base_plus_dnam", "base_plus_both"),
    "dnam_beyond_retinal": ("base_plus_retinal", "base_plus_both"),
}


def filesystem_path(value: str) -> Path:
    if value.startswith("dbfs:/"):
        return Path("/dbfs") / value.removeprefix("dbfs:/").lstrip("/")
    return Path(value)


def read_private(source: str, filename: str) -> pd.DataFrame:
    root = filesystem_path(source)
    if root.is_file() and root.suffix.lower() == ".zip":
        with zipfile.ZipFile(root) as archive:
            matches = [x for x in archive.namelist() if x.endswith("/" + filename) or x == filename]
            if len(matches) != 1:
                raise FileNotFoundError(f"Expected exactly one {filename} in {root}; found {matches}")
            return pd.read_parquet(io.BytesIO(archive.read(matches[0])))
    candidates = [root / filename, root / "01_private" / filename]
    for path in candidates:
        if path.is_file():
            return pd.read_parquet(path)
    raise FileNotFoundError(f"Could not locate {filename}; checked {candidates}")


def identifiers(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip()


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def binary(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip().str.upper()
    mapped = text.map({"YES": 1.0, "Y": 1.0, "TRUE": 1.0, "T": 1.0,
                       "NO": 0.0, "N": 0.0, "FALSE": 0.0, "F": 0.0})
    as_number = pd.to_numeric(series, errors="coerce")
    mapped = mapped.fillna(as_number.where(as_number.isin([0, 1])))
    return mapped.astype(float)


baseline = read_private(PRIVATE_SOURCE, "patient_three_clock_phenotypes_private.parquet")
followup = read_private(PRIVATE_SOURCE, "participant_visit_covariates_private.parquet")

required = {
    "participant_id",
    "chronological_age",
    "n_embedded_images",
    CLOCK_COLUMNS["retinal"],
    CLOCK_COLUMNS[PRIMARY_DNAM],
}
missing = required - set(baseline.columns)
if missing:
    raise ValueError(f"Baseline input is missing required columns: {sorted(missing)}")

baseline = baseline.copy()
baseline["participant_id"] = identifiers(baseline["participant_id"])
if baseline["participant_id"].duplicated().any():
    raise ValueError("Baseline participant IDs are not unique")
baseline["chronological_age"] = numeric(baseline["chronological_age"])
baseline["chronological_age_sq"] = baseline["chronological_age"] ** 2
baseline["log_n_embedded_images"] = np.log1p(numeric(baseline["n_embedded_images"]).clip(lower=0))
for column in CLOCK_COLUMNS.values():
    if column in baseline:
        baseline[column] = numeric(baseline[column])

followup = followup.copy()
followup["participant_id"] = identifiers(followup["participant_id"])
if "visit" not in followup:
    raise ValueError("Follow-up input is missing visit")
followup["visit"] = followup["visit"].astype("string").str.strip().str.upper().replace({"FUP1": "F1"})
followup = followup.loc[followup["visit"].eq("F1")].copy()
if followup["participant_id"].duplicated().any():
    raise ValueError("F1 participant IDs are not unique")

# COMMAND ----------

BASE_NUMERIC = ["chronological_age", "chronological_age_sq", "log_n_embedded_images"]
BASE_CATEGORICAL = [x for x in ["sex_labeled", "racial_background", "smoking_status"] if x in baseline]

bmi_column = next((x for x in ["bmi", "body_mass_index"] if x in baseline), None)
if INCLUDE_BMI not in {"auto", "true", "false"}:
    raise ValueError("include_bmi must be auto, true, or false")
if INCLUDE_BMI == "true" and bmi_column is None:
    raise ValueError("BMI was requested but neither bmi nor body_mass_index is present")
if bmi_column is not None:
    coverage = float(numeric(baseline[bmi_column]).notna().mean())
    use_bmi = INCLUDE_BMI == "true" or (INCLUDE_BMI == "auto" and coverage >= 0.80)
    if use_bmi:
        baseline[bmi_column] = numeric(baseline[bmi_column])
        BASE_NUMERIC.append(bmi_column)

for column in EXTRA_NUMERIC:
    if column not in baseline:
        raise ValueError(f"Requested numeric covariate is absent: {column}")
    baseline[column] = numeric(baseline[column])
    BASE_NUMERIC.append(column)
for column in EXTRA_CATEGORICAL:
    if column not in baseline:
        raise ValueError(f"Requested categorical covariate is absent: {column}")
    BASE_CATEGORICAL.append(column)

BASE_NUMERIC = list(dict.fromkeys(BASE_NUMERIC))
BASE_CATEGORICAL = list(dict.fromkeys(BASE_CATEGORICAL))


def baseline_disease(frame: pd.DataFrame, disease: str) -> pd.Series:
    if disease + "_binary" in frame:
        return binary(frame[disease + "_binary"])
    if disease in frame:
        return binary(frame[disease])
    return pd.Series(np.nan, index=frame.index, dtype=float)


for disease in DISEASES:
    baseline["outcome_" + disease] = baseline_disease(baseline, disease)

followup_columns = [x for x in DISEASES if x in followup]
for disease in followup_columns:
    followup["followup_" + disease] = binary(followup[disease])

merged = baseline.merge(
    followup[["participant_id", *["followup_" + x for x in followup_columns]]],
    on="participant_id",
    how="left",
    validate="one_to_one",
)


def outcome_dataset(stage: str, disease: str | None = None) -> tuple[pd.DataFrame, str, str, str]:
    if stage == "burden":
        if "comorbidity_burden" in merged:
            outcome = "comorbidity_burden"
        elif "burden" in merged:
            outcome = "burden"
        else:
            raise ValueError("No disease-burden count found")
        frame = merged.copy()
        frame[outcome] = numeric(frame[outcome])
        return frame, outcome, "Overall disease burden", "count"
    if disease is None:
        raise ValueError("A disease is required for prevalence or incidence")
    if stage == "prevalent":
        outcome = "outcome_" + disease
        return merged.copy(), outcome, DISEASES[disease], "binary"
    if stage == "incident":
        outcome = "followup_" + disease
        if outcome not in merged:
            raise KeyError(f"No F1 outcome for {disease}")
        frame = merged.loc[merged["outcome_" + disease].eq(0)].copy()
        return frame, outcome, DISEASES[disease], "binary"
    raise ValueError(stage)


def one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def estimator(kind: str, features: list[str]) -> Pipeline:
    num = [x for x in features if x in BASE_NUMERIC or x in CLOCK_COLUMNS.values()]
    cat = [x for x in features if x in BASE_CATEGORICAL]
    transformers = []
    if num:
        transformers.append(("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), num))
    if cat:
        transformers.append(("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", one_hot_encoder()),
        ]), cat))
    prep = ColumnTransformer(transformers, remainder="drop")
    if kind == "binary":
        # A very weak fixed penalty stabilizes sparse folds without tuning on outcomes.
        model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=5000)
    else:
        model = PoissonRegressor(alpha=1e-6, max_iter=2000)
    return Pipeline([("preprocess", prep), ("model", model)])


def held_out_predictions(frame: pd.DataFrame, outcome: str, kind: str, outcome_seed: int):
    y = numeric(frame[outcome]).to_numpy()
    if kind == "binary":
        events = int(np.sum(y == 1))
        nonevents = int(np.sum(y == 0))
        splits = min(N_SPLITS, events, nonevents)
        if splits < 3:
            raise ValueError(f"Too few events/non-events for cross-validation: {events}/{nonevents}")
        splitter = StratifiedKFold(n_splits=splits, shuffle=True, random_state=outcome_seed)
        split_iter = splitter.split(frame, y)
    else:
        splits = min(N_SPLITS, len(frame))
        splitter = KFold(n_splits=splits, shuffle=True, random_state=outcome_seed)
        split_iter = splitter.split(frame)

    predictions = {name: np.full(len(frame), np.nan) for name in MODEL_CLOCKS}
    fold_rows = []
    for fold, (train, test) in enumerate(split_iter, 1):
        for name, clocks in MODEL_CLOCKS.items():
            features = [*BASE_NUMERIC, *BASE_CATEGORICAL, *clocks]
            pipe = estimator(kind, features)
            pipe.fit(frame.iloc[train][features], y[train])
            if kind == "binary":
                pred = pipe.predict_proba(frame.iloc[test][features])[:, 1]
                pred = np.clip(pred, 1e-6, 1 - 1e-6)
            else:
                pred = np.clip(pipe.predict(frame.iloc[test][features]), 1e-6, None)
            predictions[name][test] = pred
        fold_rows.append({
            "fold": fold,
            "training_n": len(train),
            "validation_n": len(test),
            "training_events": int(y[train].sum()) if kind == "binary" else np.nan,
            "validation_events": int(y[test].sum()) if kind == "binary" else np.nan,
        })
    if any(np.isnan(x).any() for x in predictions.values()):
        raise RuntimeError("At least one participant lacks an out-of-fold prediction")
    return y, predictions, fold_rows


def binary_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
    }


def count_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "r2": float(r2_score(y, p)),
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "poisson_deviance": float(mean_poisson_deviance(y, p)),
    }


def calibration_metrics(y: np.ndarray, p: np.ndarray, kind: str) -> dict[str, float]:
    if kind == "binary":
        logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))[:, None]
        recal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=5000).fit(logit, y)
        return {"calibration_intercept": float(recal.intercept_[0]),
                "calibration_slope": float(recal.coef_[0, 0]),
                "observed_mean": float(np.mean(y)), "predicted_mean": float(np.mean(p))}
    recal = LinearRegression().fit(p[:, None], y)
    return {"calibration_intercept": float(recal.intercept_),
            "calibration_slope": float(recal.coef_[0]),
            "observed_mean": float(np.mean(y)), "predicted_mean": float(np.mean(p))}


def improvement(metric: str, reduced: float, full: float) -> float:
    higher_is_better = metric in {"auc", "average_precision", "r2"}
    return full - reduced if higher_is_better else reduced - full


def paired_bootstrap(y, reduced, full, kind: str, repetitions: int, seed: int):
    metric_function = binary_metrics if kind == "binary" else count_metrics
    point_reduced = metric_function(y, reduced)
    point_full = metric_function(y, full)
    names = list(point_reduced)
    samples = {name: [] for name in names}
    rng = np.random.default_rng(seed)
    for _ in range(repetitions):
        idx = rng.integers(0, len(y), len(y))
        if kind == "binary" and np.unique(y[idx]).size < 2:
            continue
        try:
            a = metric_function(y[idx], reduced[idx])
            b = metric_function(y[idx], full[idx])
        except ValueError:
            continue
        for name in names:
            samples[name].append(improvement(name, a[name], b[name]))
    rows = []
    for name in names:
        values = np.asarray(samples[name], dtype=float)
        if len(values) < max(100, repetitions // 2):
            raise RuntimeError(f"Too few valid bootstrap draws for {name}: {len(values)}")
        rows.append({
            "metric": name,
            "reduced_value": point_reduced[name],
            "full_value": point_full[name],
            "improvement": improvement(name, point_reduced[name], point_full[name]),
            "ci_low": float(np.quantile(values, 0.025)),
            "ci_high": float(np.quantile(values, 0.975)),
            "bootstrap_valid": len(values),
        })
    return rows


def design_matrix(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    numeric_features = [x for x in features if x in BASE_NUMERIC or x in CLOCK_COLUMNS.values()]
    categorical_features = [x for x in features if x in BASE_CATEGORICAL]
    parts = []
    if numeric_features:
        values = frame[numeric_features].apply(pd.to_numeric, errors="coerce")
        values = values.fillna(values.median())
        sd = values.std(ddof=1).replace(0, 1)
        parts.append((values - values.mean()) / sd)
    if categorical_features:
        cat = frame[categorical_features].astype("string").fillna("Missing")
        parts.append(pd.get_dummies(cat, drop_first=True, dtype=float))
    x = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=frame.index)
    return sm.add_constant(x, has_constant="add").astype(float)


def likelihood_ratio_tests(frame: pd.DataFrame, outcome: str, kind: str):
    fits = {}
    y = numeric(frame[outcome]).astype(float)
    for name, clocks in MODEL_CLOCKS.items():
        features = [*BASE_NUMERIC, *BASE_CATEGORICAL, *clocks]
        x = design_matrix(frame, features)
        family = sm.families.Binomial() if kind == "binary" else sm.families.NegativeBinomial(alpha=1.0)
        fit = sm.GLM(y, x, family=family, missing="raise").fit(maxiter=300)
        if not fit.converged:
            raise RuntimeError(f"Likelihood model did not converge: {name}")
        fits[name] = fit
    rows = []
    for label, (reduced_name, full_name) in COMPARISONS.items():
        reduced, full = fits[reduced_name], fits[full_name]
        statistic = max(0.0, 2 * (full.llf - reduced.llf))
        df = int(full.df_model - reduced.df_model)
        rows.append({
            "comparison": label,
            "reduced_model": reduced_name,
            "full_model": full_name,
            "lr_chi2": statistic,
            "df": df,
            "p_value": float(stats.chi2.sf(statistic, df)),
            "reduced_aic": float(reduced.aic),
            "full_aic": float(full.aic),
            "status": "ok",
        })
    return rows


def bh(values: pd.Series) -> np.ndarray:
    p = pd.to_numeric(values, errors="coerce").fillna(1).to_numpy(float)
    order = np.argsort(p)
    ranked = p[order]
    adjusted = np.minimum.accumulate((ranked * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    result = np.empty(len(p))
    result[order] = np.minimum(adjusted, 1)
    return result

# COMMAND ----------

metric_rows = []
calibration_rows = []
increment_rows = []
lrt_rows = []
flow_rows = []
fold_rows = []
correlation_rows = []
plot_predictions = {}

analysis_targets = [("prevalent", disease) for disease in DISEASES]
analysis_targets += [("incident", disease) for disease in DISEASES]
analysis_targets += [("burden", None)]

for target_number, (stage, disease) in enumerate(analysis_targets, 1):
    try:
        frame, outcome, label, kind = outcome_dataset(stage, disease)
    except (KeyError, ValueError) as error:
        flow_rows.append({"stage": stage, "outcome": disease or "burden", "status": "not_available", "reason": str(error)})
        continue

    needed = [outcome, CLOCK_COLUMNS["retinal"], CLOCK_COLUMNS[PRIMARY_DNAM], "chronological_age", "log_n_embedded_images"]
    start_n = len(frame)
    frame = frame.dropna(subset=needed).copy().reset_index(drop=True)
    if kind == "binary":
        frame = frame.loc[numeric(frame[outcome]).isin([0, 1])].reset_index(drop=True)
        events = int(numeric(frame[outcome]).sum())
        if len(frame) < 100 or min(events, len(frame) - events) < 30:
            flow_rows.append({"stage": stage, "outcome": disease, "outcome_label": label,
                              "starting_n": start_n, "analysis_n": len(frame), "events": events,
                              "status": "insufficient_n_or_events"})
            continue
    else:
        frame = frame.loc[numeric(frame[outcome]).ge(0)].reset_index(drop=True)
        events = np.nan
        if len(frame) < 100:
            continue

    flow_rows.append({"stage": stage, "outcome": disease or "burden", "outcome_label": label,
                      "starting_n": start_n, "analysis_n": len(frame), "events": events, "status": "ok"})

    correlation_rows.append({
        "stage": stage,
        "outcome": disease or "burden",
        "outcome_label": label,
        "n": len(frame),
        "pearson_r": float(frame[CLOCK_COLUMNS["retinal"]].corr(frame[CLOCK_COLUMNS[PRIMARY_DNAM]], method="pearson")),
        "spearman_r": float(frame[CLOCK_COLUMNS["retinal"]].corr(frame[CLOCK_COLUMNS[PRIMARY_DNAM]], method="spearman")),
    })

    y, predictions, audit = held_out_predictions(frame, outcome, kind, SEED + target_number)
    for row in audit:
        fold_rows.append({"stage": stage, "outcome": disease or "burden", **row})

    metric_function = binary_metrics if kind == "binary" else count_metrics
    for model_name, pred in predictions.items():
        metrics = metric_function(y, pred)
        metric_rows.append({"stage": stage, "outcome": disease or "burden", "outcome_label": label,
                            "kind": kind, "model": model_name, "n": len(y), "events": events, **metrics})
        calibration_rows.append({"stage": stage, "outcome": disease or "burden", "outcome_label": label,
                                 "kind": kind, "model": model_name, "n": len(y), **calibration_metrics(y, pred, kind)})

    for comparison_number, (comparison, (reduced_name, full_name)) in enumerate(COMPARISONS.items(), 1):
        rows = paired_bootstrap(
            y,
            predictions[reduced_name],
            predictions[full_name],
            kind,
            BOOTSTRAPS,
            SEED + target_number * 100 + comparison_number,
        )
        for row in rows:
            increment_rows.append({"stage": stage, "outcome": disease or "burden", "outcome_label": label,
                                   "kind": kind, "comparison": comparison,
                                   "reduced_model": reduced_name, "full_model": full_name,
                                   "n": len(y), "events": events, **row})

    try:
        for row in likelihood_ratio_tests(frame, outcome, kind):
            lrt_rows.append({"stage": stage, "outcome": disease or "burden", "outcome_label": label,
                             "kind": kind, "n": len(y), "events": events, **row})
    except Exception as error:
        # Prediction results remain valid if a conventional unpenalized GLM is unstable.
        # Record every planned comparison as failed so it remains in the multiplicity family.
        for comparison, (reduced_name, full_name) in COMPARISONS.items():
            lrt_rows.append({"stage": stage, "outcome": disease or "burden", "outcome_label": label,
                             "kind": kind, "n": len(y), "events": events,
                             "comparison": comparison, "reduced_model": reduced_name,
                             "full_model": full_name, "p_value": np.nan,
                             "status": "failed", "error": str(error)})

    if kind == "binary":
        plot_predictions[(stage, disease or "burden")] = (y, predictions)

# COMMAND ----------

metrics = pd.DataFrame(metric_rows)
calibration = pd.DataFrame(calibration_rows)
increments = pd.DataFrame(increment_rows)
likelihood_tests = pd.DataFrame(lrt_rows)
flow = pd.DataFrame(flow_rows)
fold_audit = pd.DataFrame(fold_rows)
correlations = pd.DataFrame(correlation_rows)

if not likelihood_tests.empty:
    # One prespecified FDR family per analysis stage across all outcomes and nested comparisons.
    likelihood_tests["q_stage"] = likelihood_tests.groupby("stage", dropna=False)["p_value"].transform(bh)

output = filesystem_path(OUTPUT_ROOT)
output.mkdir(parents=True, exist_ok=True)
metrics.to_csv(output / "nested_model_metrics.csv", index=False)
calibration.to_csv(output / "nested_model_calibration.csv", index=False)
increments.to_csv(output / "nested_model_incremental_metrics.csv", index=False)
likelihood_tests.to_csv(output / "nested_model_likelihood_ratio_tests.csv", index=False)
flow.to_csv(output / "nested_model_cohort_flow.csv", index=False)
fold_audit.to_csv(output / "nested_model_fold_audit.csv", index=False)
correlations.to_csv(output / "retinal_dnam_correlations.csv", index=False)

manifest = {
    "analysis": "nested retinal plus prespecified DNAm disease prediction",
    "config": asdict(CONFIG),
    "models": MODEL_CLOCKS,
    "comparisons": COMPARISONS,
    "base_numeric_covariates": BASE_NUMERIC,
    "base_categorical_covariates": BASE_CATEGORICAL,
    "binary_validation": "participant-level shuffled stratified K-fold; identical folds across models",
    "count_validation": "participant-level shuffled K-fold; identical folds across models",
    "preprocessing": "median imputation/scaling and categorical encoding fitted within training folds",
    "bootstrap": "paired participant bootstrap of fixed out-of-fold predictions; does not include model-refitting uncertainty",
    "likelihood_tests": "full-sample conventional nested GLM likelihood-ratio tests; BH FDR across outcomes and comparisons within stage",
    "limitations": [
        "Observational associations and prediction increments are not causal effects.",
        "Fixed-F1 incident status is modeled with logistic regression because event times are unavailable.",
        "Horvath is a first-generation DNAm clock; second-generation morbidity clocks were unavailable.",
        "External validation was not performed.",
        "Bootstrap intervals condition on the fitted cross-validation predictions.",
    ],
    "software": {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "statsmodels": sm.__version__,
    },
}
(output / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))

# COMMAND ----------

# Compact reporting plot: held-out AUC change for the two scientifically central increments.
binary_auc = increments[
    increments["kind"].eq("binary")
    & increments["metric"].eq("auc")
    & increments["comparison"].isin(["retinal_beyond_dnam", "dnam_beyond_retinal"])
].copy()

if not binary_auc.empty:
    stages = [x for x in ["prevalent", "incident"] if x in set(binary_auc.stage)]
    fig, axes = plt.subplots(len(stages), 2, figsize=(9, 3.8 * len(stages)), squeeze=False, sharex=True)
    for i, stage in enumerate(stages):
        for j, comparison in enumerate(["retinal_beyond_dnam", "dnam_beyond_retinal"]):
            ax = axes[i, j]
            data = binary_auc[(binary_auc.stage == stage) & (binary_auc.comparison == comparison)].copy()
            data = data.sort_values("improvement")
            yloc = np.arange(len(data))
            ax.errorbar(data.improvement, yloc,
                        xerr=[data.improvement - data.ci_low, data.ci_high - data.improvement],
                        fmt="o", color="#2F5597" if comparison.startswith("retinal") else "#D97706",
                        capsize=2)
            ax.axvline(0, color="#6B7280", linestyle="--", linewidth=0.8)
            ax.set_yticks(yloc, data.outcome_label)
            ax.set_title(("Retinal beyond Horvath" if PRIMARY_DNAM == "horvath" else "Retinal beyond Hannum")
                         if comparison.startswith("retinal") else
                         (("Horvath" if PRIMARY_DNAM == "horvath" else "Hannum") + " beyond retinal"))
            ax.set_xlabel("Change in held-out AUC (95% paired-bootstrap CI)")
            ax.grid(axis="x", color="#E5E7EB", linewidth=0.6)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(axis="y", length=0)
        axes[i, 0].set_ylabel(stage.title())
    fig.tight_layout()
    fig.savefig(output / "incremental_auc_primary_comparisons.png", dpi=300, bbox_inches="tight")
    plt.show()

display(metrics.sort_values(["stage", "outcome", "model"])) if "display" in globals() else print(metrics.head(20).to_string(index=False))
display(increments.sort_values(["stage", "outcome", "comparison", "metric"])) if "display" in globals() else print(increments.head(20).to_string(index=False))
display(likelihood_tests.sort_values(["stage", "q_stage", "p_value"])) if "display" in globals() else print(likelihood_tests.head(20).to_string(index=False))

# MAGIC %md
# MAGIC ## Interpretation rules
# MAGIC
# MAGIC - The primary predictive questions are **retinal beyond DNAm** and **DNAm beyond retinal**.
# MAGIC - Positive improvement values always mean better held-out performance.
# MAGIC - A confidence interval spanning zero is inconclusive; it is not evidence of equivalence.
# MAGIC - Likelihood-ratio q values answer an in-sample nested-model question and must not be described as held-out improvement.
# MAGIC - Do not switch the primary DNAm clock after viewing these results. A Hannum rerun is a sensitivity analysis.
# MAGIC - Do not claim clinical utility without external validation and decision-analytic evaluation.
