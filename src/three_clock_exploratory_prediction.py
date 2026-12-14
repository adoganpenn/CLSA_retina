"""Matched three-clock prediction comparisons for chronological age and baseline outcomes."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, PoissonRegressor, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, r2_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from age_bias_exploratory import DISCOVERY, VALIDATION, age_metrics
from manuscript_clinical import DISEASES, binary, fdr, numeric
from three_clock_calibration import CalibrationConfig, make_calibrator

CLOCK_COLUMNS = ("retinal_age_oof", "epigenetic_dnam_age", "epigenetic_hannum_age")
CLOCK_SETS = {
    "retinal": [0],
    "horvath": [1],
    "hannum": [2],
    "both_dnam": [1, 2],
    "all_three": [0, 1, 2],
}


def paired_improvements(losses, seed, repetitions, common, groups=None):
    """Positive values favor the all-three model. Use identical participant bootstrap draws."""
    rng = np.random.default_rng(seed)
    n = len(next(iter(losses.values())))
    if groups is None:
        weights = rng.multinomial(n, np.full(n, 1 / n), size=repetitions)
    else:
        weights = np.zeros((repetitions, n), dtype=int)
        for label in np.unique(groups):
            mask = groups == label
            size = int(mask.sum())
            weights[:, mask] = rng.multinomial(size, np.full(size, 1 / size), size=repetitions)
    rows = []
    for model, loss in losses.items():
        if model == "all_three":
            continue
        difference = loss - losses["all_three"]
        point = difference.mean()
        boot = weights @ difference / n
        lo, hi = np.quantile(boot, [0.025, 0.975])
        p = (1 + np.sum(np.abs(boot - point) >= abs(point))) / (repetitions + 1)
        rows.append({**common, "reference_model": model, "improvement_all_three": point,
                     "ci_low": lo, "ci_high": hi, "p_value": p, "n": n})
    return rows


def chronological_age_prediction(locked, clock_frame, seed, repetitions):
    methylation = clock_frame[["participant_id", "chronological_age", *CLOCK_COLUMNS[1:]]].copy()
    methylation = methylation.rename(columns={"chronological_age": "age_three_clock_file"})
    joined = locked[["participant_id", "analysis_phase", "chronological_age", "raw"]].merge(
        methylation, on="participant_id", validate="one_to_one",
    ).dropna()
    if not np.allclose(joined.chronological_age, joined.age_three_clock_file, atol=1e-6, rtol=0):
        raise ValueError("Locked and baseline methylation cohorts disagree on chronological age.")
    discovery = joined.loc[joined.analysis_phase.eq(DISCOVERY)]
    validation = joined.loc[joined.analysis_phase.eq(VALIDATION)]
    if min(len(discovery), len(validation)) < 30:
        raise ValueError("Too few complete three-clock participants in the original split.")
    cols = ["raw", *CLOCK_COLUMNS[1:]]
    x_train, x_test = discovery[cols].to_numpy(float), validation[cols].to_numpy(float)
    y_train, y_test = discovery.chronological_age.to_numpy(float), validation.chronological_age.to_numpy(float)
    context = {"domain": "age", "outcome": "chronological_age", "feature_set": "clock_ages",
               "validation": "original_locked_validation", "primary_metric": "MAE"}
    rows, losses = [], {}
    for key, cols in CLOCK_SETS.items():
        fit = make_calibrator(CalibrationConfig()).fit(x_train[:, cols], y_train)
        predicted = fit.predict(x_test[:, cols])
        metric = age_metrics(y_test, predicted)
        rows.append({**context, "model": key, **metric, "score": metric["mae"],
                     "training_n": len(discovery), "status": "ok"})
        losses[key] = np.abs(y_test - predicted)
    return rows, paired_improvements(losses, seed, repetitions, context)


def evaluate_baseline(frame, outcome, domain, kind, seed, repetitions):
    work = frame.dropna(subset=["chronological_age", *CLOCK_COLUMNS, outcome])
    n = len(work)
    target = work[outcome]
    categorical = kind == "categorical"
    constraints = {"domain": domain, "outcome": outcome, "n": n,
                   "validation": "five_fold_oof", "target_type": kind}
    if n < 100 or target.nunique() < 2 or (categorical and int(target.value_counts().min()) < 5):
        return [{**constraints, "status": "insufficient_n_or_category_support"}], []

    x = work[list(CLOCK_COLUMNS)].to_numpy(float)
    age = work[["chronological_age"]].to_numpy(float)
    y = pd.factorize(target, sort=True)[0] if categorical else target.to_numpy(float)
    classes = len(np.unique(y)) if categorical else 0
    split = StratifiedKFold if categorical else KFold
    folds = split(n_splits=5, shuffle=True, random_state=seed).split(x, y)
    sets = ("clock_ages", "chronological_age_plus_acceleration")
    shape = (n, classes) if categorical else n
    output = {mode: {key: np.full(shape, np.nan) for key in (*CLOCK_SETS, "chronological_age")}
              for mode in sets}
    for train, test in folds:
        age_model = make_calibrator(CalibrationConfig())
        age_basis = age_model.named_steps["spline"]
        train_age = age_basis.fit_transform(age[train])
        test_age = age_basis.transform(age[test])
        residual_train, residual_test = [], []
        for j in range(len(CLOCK_COLUMNS)):
            trend = Ridge(alpha=1).fit(train_age, x[train, j])
            residual_train.append(x[train, j] - trend.predict(train_age))
            residual_test.append(x[test, j] - trend.predict(test_age))
        residual_train, residual_test = np.column_stack(residual_train), np.column_stack(residual_test)
        # The age-only benchmark is fitted once on each training fold.
        for mode in sets:
            inputs = {"chronological_age": (train_age, test_age)}
            for key, cols in CLOCK_SETS.items():
                inputs[key] = (
                    (x[train][:, cols], x[test][:, cols]) if mode == "clock_ages"
                    else (np.column_stack((train_age, residual_train[:, cols])),
                          np.column_stack((test_age, residual_test[:, cols])))
                )
            for key, (train_x, test_x) in inputs.items():
                if mode == sets[1] and key == "chronological_age":
                    output[mode][key][test] = output[sets[0]][key][test]
                    continue
                estimator = (LogisticRegression(max_iter=1000) if categorical else
                             PoissonRegressor(alpha=0.1, max_iter=1000) if kind == "count" else
                             Ridge(alpha=1.0))
                fitted = make_pipeline(StandardScaler(), estimator).fit(train_x, y[train])
                if categorical:
                    output[mode][key][test] = fitted.predict_proba(test_x)
                else:
                    output[mode][key][test] = fitted.predict(test_x)
    results, comparisons = [], []
    for mode, predictions in output.items():
        common = {**constraints, "feature_set": mode, "primary_metric": "log_loss" if categorical else "MAE"}
        losses = {}
        for key, prediction in predictions.items():
            if not np.isfinite(prediction).all():
                raise ValueError(f"Incomplete out-of-fold predictions for {outcome}, {mode}, {key}.")
            if categorical:
                losses[key] = -np.log(np.clip(prediction[np.arange(n), y], 1e-15, 1))
                labels = prediction.argmax(axis=1)
                secondary = {"accuracy": accuracy_score(y, labels),
                             "balanced_accuracy": balanced_accuracy_score(y, labels), "levels": classes}
            else:
                losses[key] = np.abs(y - prediction)
                secondary = {"r2": r2_score(y, prediction), "rmse": np.sqrt(np.mean((y - prediction)**2))}
            results.append({**common, "model": key, "score": losses[key].mean(), "status": "ok", **secondary})
        comparisons.extend(paired_improvements(losses, seed, repetitions, common, y if categorical else None))
    return results, comparisons


def compare_three_clocks(locked, baseline, questionnaire, types, constructs, seed, repetitions):
    if repetitions < 100:
        raise ValueError("At least 100 participant bootstrap repetitions are required.")
    age_columns = ["participant_id", "chronological_age", *CLOCK_COLUMNS]
    clocks = baseline[age_columns].copy()
    for column in age_columns[1:]:
        clocks[column] = numeric(clocks[column])
    rows, comparisons = chronological_age_prediction(locked, clocks, seed, repetitions)

    # Require all nine recorded survey indicators for a comparable disease count.
    indicators = {}
    for disease in DISEASES:
        saved = f"{disease}_binary"
        if saved in baseline:
            values = numeric(baseline[saved])
            if not values.dropna().isin([0, 1]).all():
                raise ValueError(f"Expected 0/1 labels in {saved}.")
        else:
            values = binary(baseline[disease])
        indicators[disease] = values
    clocks["disease_count"] = pd.DataFrame(indicators).sum(axis=1, min_count=len(DISEASES))
    survey = clocks.merge(questionnaire, on="participant_id", how="left", validate="one_to_one")
    endpoints = [("disease_count", "disease_burden", "count")]
    for variable in constructs:
        if variable not in types or variable not in survey:
            rows.append({"domain": "questionnaire", "outcome": variable, "status": "no_saved_eligible_field"})
            continue
        kind = types[variable]
        if kind == "numeric":
            survey[variable] = numeric(survey[variable])
        endpoints.append((variable, "questionnaire", kind))
    for outcome, domain, kind in endpoints:
        summary, differences = evaluate_baseline(survey, outcome, domain, kind, seed, repetitions)
        rows.extend(summary)
        comparisons.extend(differences)
    performance = pd.DataFrame(rows)
    paired = pd.DataFrame(comparisons)
    paired = fdr(paired, ["domain"], q_column="q")
    return performance, paired
