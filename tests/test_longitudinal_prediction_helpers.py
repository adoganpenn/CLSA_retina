import ast
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


pytest.importorskip("lifelines")

from lifelines import CoxPHFitter, KaplanMeierFitter
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor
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
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "13_longitudinal_mortality_multimorbidity_prediction.py"
)


def load_helpers(names):
    tree = ast.parse(NOTEBOOK.read_text())
    selected = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in names
    ]
    namespace = {
        "np": np,
        "pd": pd,
        "math": math,
        "CoxPHFitter": CoxPHFitter,
        "KaplanMeierFitter": KaplanMeierFitter,
        "ColumnTransformer": ColumnTransformer,
        "SimpleImputer": SimpleImputer,
        "LogisticRegression": LogisticRegression,
        "PoissonRegressor": PoissonRegressor,
        "average_precision_score": average_precision_score,
        "brier_score_loss": brier_score_loss,
        "log_loss": log_loss,
        "mean_absolute_error": mean_absolute_error,
        "mean_poisson_deviance": mean_poisson_deviance,
        "mean_squared_error": mean_squared_error,
        "r2_score": r2_score,
        "roc_auc_score": roc_auc_score,
        "KFold": KFold,
        "make_pipeline": make_pipeline,
        "OneHotEncoder": OneHotEncoder,
        "StandardScaler": StandardScaler,
        "EVALUATION_HORIZONS": (5.0, 10.0),
        "outer_folds": 3,
        "minimum_events": 5,
    }
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    return namespace


def test_within_fold_concordance_and_paired_bootstrap_smoke():
    helpers = load_helpers(
        {
            "_admissible_pair_count",
            "require_columns",
            "comparable_pair_counts",
            "within_fold_c_index",
            "paired_survival_bootstrap",
        }
    )
    rng = np.random.default_rng(12)
    base = pd.DataFrame(
        {
            "participant_id": [f"{index:07d}" for index in range(90)],
            "fold": np.repeat([1, 2, 3], 30),
            "followup_years": rng.uniform(1, 12, 90),
            "event": np.tile([1, 0, 0], 30),
            "log_risk": rng.normal(size=90),
            "model": "clinical_base",
        }
    )
    augmented = base.copy()
    augmented["model"] = "base_plus_marker"
    augmented["log_risk"] = augmented["log_risk"] + 0.2 * augmented["event"]
    predictions = pd.concat([base, augmented], ignore_index=True)
    metrics, increments = helpers["paired_survival_bootstrap"](
        predictions,
        {"marker_vs_base": ("clinical_base", "base_plus_marker")},
        repetitions=25,
        seed=99,
    )
    assert set(metrics["model"]) == {"clinical_base", "base_plus_marker"}
    assert len(increments) == 1
    assert np.isfinite(increments.loc[0, "delta_c_index"])


def test_fast_concordance_matches_original_pair_definition():
    helpers = load_helpers({"_admissible_pair_count", "comparable_pair_counts"})
    rng = np.random.default_rng(121)
    frame = pd.DataFrame(
        {
            "followup_years": rng.integers(1, 15, 140).astype(float),
            "event": rng.integers(0, 2, 140),
            "log_risk": rng.normal(size=140),
        }
    )
    time = frame["followup_years"].to_numpy(float)
    event = frame["event"].to_numpy(int)
    risk = frame["log_risk"].to_numpy(float)
    i, j = np.triu_indices(len(frame), 1)
    eligible = (
        ((time[i] < time[j]) & (event[i] == 1))
        | ((time[j] < time[i]) & (event[j] == 1))
        | ((time[i] == time[j]) & (event[i] != event[j]))
    )
    i = i[eligible]
    j = j[eligible]
    expected_i_higher = (
        ((time[i] < time[j]) & (event[i] == 1))
        | ((time[i] == time[j]) & (event[i] == 1))
    )
    correct = np.where(expected_i_higher, risk[i] > risk[j], risk[j] > risk[i])
    tied = risk[i] == risk[j]
    expected_numerator = float(correct.sum() + 0.5 * tied.sum())

    numerator, pairs = helpers["comparable_pair_counts"](frame)
    assert pairs == len(i)
    assert numerator == pytest.approx(expected_numerator)


def test_disease_accumulation_oof_and_metrics_smoke():
    helpers = load_helpers(
        {
            "count_preprocessor",
            "disease_oof_predictions",
            "count_metrics",
            "metric_value",
            "metric_improvement",
            "_weighted_auc_and_average_precision",
            "_count_metric_values",
            "paired_count_bootstrap",
        }
    )
    rng = np.random.default_rng(33)
    n = 180
    frame = pd.DataFrame(
        {
            "participant_id": [f"{index:07d}" for index in range(n)],
            "chronological_age_bl": rng.normal(63, 8, n),
            "followup_interval_years": rng.uniform(2, 4, n),
            "baseline_disease_burden": rng.integers(0, 5, n),
            "at_risk_disease_count": rng.integers(4, 10, n),
            "sex_female": rng.integers(0, 2, n),
            "smoking_status_bl": rng.choice(["never", "former", "current"], n),
            "retinal_acceleration_bl": rng.normal(size=n),
        }
    )
    intensity = np.exp(-1.2 + 0.12 * frame["baseline_disease_burden"] + 0.1 * frame["retinal_acceleration_bl"])
    frame["new_disease_count"] = rng.poisson(intensity)
    frame["incident_multimorbidity"] = (frame["new_disease_count"] >= 2).astype(float)
    predictions = helpers["disease_oof_predictions"](
        frame,
        {
            "clinical_base": [],
            "base_plus_retinal": ["retinal_acceleration_bl"],
        },
        seed=44,
    )
    metrics = helpers["count_metrics"](predictions)
    increments = helpers["paired_count_bootstrap"](
        predictions,
        {"retinal_vs_base": ("clinical_base", "base_plus_retinal")},
        repetitions=25,
        seed=55,
    )
    assert {"r2", "mae", "rmse", "poisson_deviance"}.issubset(set(metrics["metric"]))
    assert set(increments["comparison"]) == {"retinal_vs_base"}
    assert increments["improvement"].notna().any()


def test_weighted_binary_metrics_match_explicit_resampling():
    helpers = load_helpers(
        {
            "_weighted_auc_and_average_precision",
            "_count_metric_values",
            "metric_value",
        }
    )
    outcome = np.array([0, 1, 0, 1, 1, 0])
    prediction = np.array([0.1, 0.8, 0.2, 0.8, 0.6, 0.4])
    weights = np.array(
        [
            [2, 1, 0, 3, 1, 2],
            [1, 2, 3, 0, 2, 1],
        ],
        dtype=int,
    )
    auc, average_precision = helpers["_weighted_auc_and_average_precision"](
        outcome,
        prediction,
        weights,
    )
    for row in range(len(weights)):
        repeated_outcome = np.repeat(outcome, weights[row])
        repeated_prediction = np.repeat(prediction, weights[row])
        assert auc[row] == pytest.approx(
            roc_auc_score(repeated_outcome, repeated_prediction)
        )
        assert average_precision[row] == pytest.approx(
            average_precision_score(repeated_outcome, repeated_prediction)
        )

    frame = pd.DataFrame(
        {
            "new_disease_count": np.array([0, 2, 1, 3, 2, 0], dtype=float),
            "predicted_count": np.array([0.2, 1.4, 0.8, 2.1, 1.2, 0.3]),
            "incident_multimorbidity": outcome.astype(float),
            "predicted_multimorbidity": prediction,
        }
    )
    weighted = helpers["_count_metric_values"](frame, weights)
    for row in range(len(weights)):
        repeated = frame.iloc[np.repeat(np.arange(len(frame)), weights[row])]
        for metric, values in weighted.items():
            assert values[row] == pytest.approx(
                helpers["metric_value"](repeated, metric)
            )
