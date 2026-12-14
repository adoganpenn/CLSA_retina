"""Internally validated baseline CLSA disease prediction on the three-clock cohort."""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from pyarrow.parquet import ParquetFile
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import average_precision_score, brier_score_loss, r2_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from manuscript_clinical import DISEASES, binary, fdr, identifiers, numeric, write_csv, write_json
from manuscript_pipeline import sha256_file
from three_clock_calibration import CalibrationConfig, DEFAULT_CLOCK_COLUMNS, make_calibrator


VERSION = "1.0"
PREDICTION_DIR = "manuscript_disease_prediction"
METRICS_FILE = "disease_prediction_metrics.csv"
FOLDS_FILE = "disease_prediction_fold_audit.csv"
CLOCKS = tuple(DEFAULT_CLOCK_COLUMNS.values())
BIOMARKERS = {
    "retinal": ("Retinal", (0,)),
    "horvath": ("Horvath", (1,)),
    "hannum": ("Hannum", (2,)),
    "dnam": ("Both DNAm clocks", (1, 2)),
    "combined": ("Retinal and both DNAm", (0, 1, 2)),
}
TAILS = (0.20, 0.80)


def load_prediction_cohort(phenotype_path, clock_path):
    """Join observed survey labels to the fixed baseline clock inputs."""
    available = set(ParquetFile(phenotype_path).schema_arrow.names)
    fields = {disease: f"{disease}_binary" if f"{disease}_binary" in available else disease
              for disease in DISEASES}
    survey_columns = ["participant_id", "chronological_age", *fields.values()]
    missing = set(survey_columns) - available
    if missing:
        raise ValueError(f"Baseline survey table lacks required fields: {sorted(missing)}")
    if "visit" in available:
        survey_columns.append("visit")
    survey = pd.read_parquet(phenotype_path, columns=survey_columns)
    ages = pd.read_parquet(clock_path, columns=["participant_id", "chronological_age", *CLOCKS])
    for frame in (survey, ages):
        frame["participant_id"] = identifiers(frame["participant_id"])
        if frame["participant_id"].duplicated().any():
            raise ValueError("Disease prediction requires one baseline row per participant per input.")
        frame["chronological_age"] = numeric(frame["chronological_age"])
    if "visit" in survey and not survey.visit.astype("string").str.upper().eq("BL").fillna(False).all():
        raise ValueError("Disease prediction labels must come from baseline survey rows.")
    for disease, field in fields.items():
        if field.endswith("_binary"):
            values = numeric(survey[field])
            if not values.dropna().isin([0, 1]).all():
                raise ValueError(f"Invalid baseline labels in {field}")
            survey[disease] = values
        else:
            survey[disease] = binary(survey[field])
    for column in CLOCKS:
        ages[column] = numeric(ages[column])
    cohort = ages.merge(survey[["participant_id", "chronological_age", *DISEASES]],
                        on="participant_id", validate="one_to_one", suffixes=("", "_survey"))
    comparable = cohort[["chronological_age", "chronological_age_survey"]].dropna()
    if not np.allclose(comparable.iloc[:, 0], comparable.iloc[:, 1], atol=1e-6, rtol=0):
        raise ValueError("The survey and clock inputs disagree on chronological age.")
    eligible = cohort.dropna(subset=["chronological_age", "chronological_age_survey", *CLOCKS])
    counts = {"survey_n": len(survey), "clock_n": len(ages), "joined_n": len(cohort),
              "complete_clock_age_n": len(eligible)}
    return eligible.sort_values("participant_id", kind="stable").reset_index(drop=True), counts


def fit_clock_features(age, clocks, train, test, config):
    """Estimate age calibration, age trends, and acceleration cutoffs in each training fold."""
    estimated_train, estimated_test, status_train, status_test, cutoffs = [], [], [], [], []
    for clock in clocks.T:
        clock = clock[:, None]
        calibrator = make_calibrator(config).fit(clock[train], age[train, 0])
        estimated_train.append(calibrator.predict(clock[train]))
        estimated_test.append(calibrator.predict(clock[test]))

        trend = make_calibrator(config).fit(age[train], clock[train, 0])
        train_residual = clock[train, 0] - trend.predict(age[train])
        test_residual = clock[test, 0] - trend.predict(age[test])
        low, high = np.quantile(train_residual, TAILS)
        if low >= high:
            raise ValueError("Acceleration categories require distinct training-fold percentile cutoffs.")
        # The intermediate category is represented by both indicators being zero.
        status_train.append(np.column_stack((train_residual <= low, train_residual >= high)))
        status_test.append(np.column_stack((test_residual <= low, test_residual >= high)))
        cutoffs.append((float(low), float(high)))
    return (np.column_stack(estimated_train), np.column_stack(estimated_test),
            np.stack(status_train, axis=1), np.stack(status_test, axis=1), cutoffs)


def model_features(age, calibrated, status):
    yield "chronological_age", "Chronological age", "reference", False, age
    for family, features in (("age", calibrated), ("acceleration", status)):
        for key, (label, columns) in BIOMARKERS.items():
            selected = features[:, columns].reshape(len(age), -1)
            yield f"{family}_{key}", label, family, False, selected
            yield f"age_plus_{family}_{key}", label, family, True, np.column_stack((age, selected))


def auc_samples(y, scores, weights):
    """Weighted empirical ROC AUC, with half credit for tied case/control scores."""
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]
    ranked = weights[:, order]
    positive = np.add.reduceat(ranked * y[order], starts, axis=1)
    negative = np.add.reduceat(ranked * (1 - y[order]), starts, axis=1)
    negative_below = negative.cumsum(axis=1) - 0.5 * negative
    return (positive * negative_below).sum(axis=1) / (positive.sum(axis=1) * negative.sum(axis=1))


def bootstrap_weights(y, is_count, repetitions, seed):
    rng = np.random.default_rng(seed)
    if is_count:
        return rng.multinomial(len(y), np.full(len(y), 1 / len(y)), size=repetitions)
    weights = np.empty((repetitions, len(y)), dtype=np.int32)
    for label in (0, 1):
        group = y == label
        n = int(group.sum())
        weights[:, group] = rng.multinomial(n, np.full(n, 1 / n), size=repetitions)
    return weights


def evaluate_outcome(work, outcome, label, y, stage, seed, repetitions, config):
    is_count = stage == "burden"
    n = len(work)
    events = None if is_count else int(y.sum())
    common = {"stage": stage, "outcome": outcome, "outcome_label": label, "n": n, "events": events}
    if n < max(100, config.n_splits) or (is_count and np.unique(y).size < 2) or (
        not is_count and min(events, n - events) < max(30, config.n_splits)
    ):
        return [{**common, "status": "insufficient_sample_or_events"}], []

    age = work[["chronological_age"]].to_numpy(float)
    clocks = work[list(CLOCKS)].to_numpy(float)
    splitter = KFold if is_count else StratifiedKFold
    splits = splitter(n_splits=config.n_splits, shuffle=True, random_state=seed)
    predictions, specification, audits = {}, {}, []
    held_out = np.zeros(n, dtype=int)
    for fold, (train, test) in enumerate(splits.split(age, y), 1):
        held_out[test] += 1
        a_train, a_test, s_train, s_test, thresholds = fit_clock_features(
            age, clocks, train, test, config,
        )
        for clock, (low, high) in zip(DEFAULT_CLOCK_COLUMNS, thresholds):
            audits.append({**common, "fold": fold, "clock": clock,
                           "train_n": len(train), "test_n": len(test),
                           "decelerated_max_years": low, "accelerated_min_years": high})
        sets = zip(model_features(age[train], a_train, s_train),
                   model_features(age[test], a_test, s_test), strict=True)
        for (key, name, family, plus_age, x_train), (test_key, _, _, _, x_test) in sets:
            if key != test_key:
                raise AssertionError("Train and test model definitions differ.")
            estimator = (
                PoissonRegressor(alpha=0.1, max_iter=1000)
                if is_count else LogisticRegression(max_iter=1000)
            )
            model = make_pipeline(StandardScaler(), estimator)
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model.fit(x_train, y[train])
            estimate = (model.predict(x_test) if is_count else model.predict_proba(x_test)[:, 1])
            predictions.setdefault(key, np.full(n, np.nan))[test] = estimate
            specification[key] = (name, family, plus_age)
    if not np.all(held_out == 1) or not all(np.isfinite(p).all() for p in predictions.values()):
        raise ValueError(f"Incomplete held-out predictions for {outcome}.")

    weights = np.vstack((np.ones(n, dtype=int), bootstrap_weights(y, is_count, repetitions, seed)))
    primary = {
        key: (weights @ np.abs(y - values) / n if is_count else auc_samples(y, values, weights))
        for key, values in predictions.items()
    }
    reference = primary["chronological_age"]
    results = []
    for key, values in predictions.items():
        name, family, plus_age = specification[key]
        scores = primary[key]
        # A positive difference always favors the clock model. Inference conditions on OOF predictions.
        benefit = reference - scores if is_count else scores - reference
        lo, hi = np.quantile(scores[1:], [0.025, 0.975])
        delta_lo, delta_hi = np.quantile(benefit[1:], [0.025, 0.975])
        centered = benefit[1:] - benefit[0]
        p = (1 + np.sum(np.abs(centered) >= abs(benefit[0]))) / (repetitions + 1)
        row = {**common, "model": key, "model_label": name, "family": family,
               "added_to_chronological_age": plus_age, "status": "ok",
               "primary_metric": "MAE" if is_count else "AUROC", "score": scores[0],
               "ci_low": lo, "ci_high": hi, "benefit_vs_chronological_age": benefit[0],
               "benefit_ci_low": delta_lo, "benefit_ci_high": delta_hi,
               "p_value": np.nan if key == "chronological_age" else p,
               "mean_observed": float(np.mean(y)), "mean_predicted": float(np.mean(values))}
        if is_count:
            row.update(rmse=np.sqrt(np.mean((y - values) ** 2)), r2=r2_score(y, values))
        else:
            row.update(average_precision=average_precision_score(y, values),
                       brier=brier_score_loss(y, values))
        results.append(row)
    return results, audits


def run_disease_prediction(phenotype_path, clock_path, output_root, *, config, repetitions, seed):
    if repetitions < 100:
        raise ValueError("Disease prediction requires at least 100 bootstrap replicates.")
    cohort, coverage = load_prediction_cohort(phenotype_path, clock_path)
    complete = cohort.dropna(subset=list(DISEASES))
    endpoints = [("burden", "burden", "Nine-condition count", complete,
                  complete[list(DISEASES)].sum(axis=1).to_numpy(int))]
    for disease, label in DISEASES.items():
        observed = cohort.dropna(subset=[disease])
        endpoints.append(("prevalent", disease, label, observed, observed[disease].to_numpy(int)))

    rows, fold_rows = [], []
    for stage, outcome, label, frame, target in endpoints:
        estimates, audits = evaluate_outcome(frame, outcome, label, target, stage, seed, repetitions, config)
        rows.extend(estimates)
        fold_rows.extend(audits)
    metrics = pd.DataFrame(rows)
    if not (metrics.stage.eq("burden") & metrics.status.eq("ok")).any():
        raise ValueError("No estimable complete nine-condition disease-count models.")
    is_test = metrics["status"].eq("ok") & metrics["model"].ne("chronological_age")
    metrics.loc[is_test, "q_global"] = fdr(metrics.loc[is_test], ["stage"])["q_global"]
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    outputs = [output_root / METRICS_FILE, output_root / FOLDS_FILE]
    write_csv(metrics, outputs[0])
    write_csv(pd.DataFrame(fold_rows), outputs[1])
    write_json({
        "analysis_version": VERSION, "seed": seed, "bootstrap_repetitions": repetitions,
        "calibration": vars(config), "cohort": coverage, "folds": config.n_splits,
        "sources": {str(p): sha256_file(p) for p in (phenotype_path, clock_path)},
        "outputs": {p.name: sha256_file(p) for p in outputs},
        "outcomes": "Baseline survey prevalence; count requires all nine conditions recorded.",
        "model": "Regularized Poisson for count (alpha=0.1); logistic with default L2 penalty for individual diseases.",
        "acceleration": "Within-fold raw clock minus age trend. Low/high are training 20th/80th percentiles.",
        "validation": "Shuffled K-fold for count; stratified K-fold for disease. Same splits per outcome.",
        "uncertainty": "Paired participant bootstrap of fixed OOF predictions; stratified for binary outcomes.",
        "multiplicity": "BH within burden and within prevalent outcomes across all estimable comparisons.",
        "prediction_scope": "Internal prediction of baseline reports using fixed upstream clocks.",
    }, output_root / "disease_prediction_manifest.json")
    return metrics


def read_current_disease_prediction(phenotype_path, clock_path, output_root, *, config, repetitions, seed):
    output_root = Path(output_root)
    path = output_root / "disease_prediction_manifest.json"
    if not path.is_file():
        raise FileNotFoundError("Disease prediction is missing. Set run_disease_prediction=true.")
    manifest = json.loads(path.read_text())
    if (
        manifest.get("analysis_version") != VERSION
        or manifest.get("sources") != {str(p): sha256_file(p) for p in (phenotype_path, clock_path)}
        or manifest.get("calibration") != vars(config)
        or manifest.get("bootstrap_repetitions") != repetitions
        or manifest.get("seed") != seed
        or manifest.get("outputs") != {
            name: sha256_file(output_root / name) for name in (METRICS_FILE, FOLDS_FILE)
            if (output_root / name).is_file()
        }
    ):
        raise ValueError("Saved disease prediction differs from this run. Set run_disease_prediction=true.")
    return pd.read_csv(output_root / METRICS_FILE)
