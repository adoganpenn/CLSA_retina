from pathlib import Path
import runpy
import sys

import numpy as np
import pandas as pd
from patsy import dmatrix
import pytest
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from manuscript_clinical import DISEASES
from manuscript_disease_prediction import (
    CLOCKS,
    METRICS_FILE,
    auc_samples,
    fit_clock_features,
    read_current_disease_prediction,
    run_disease_prediction,
)
from manuscript_pipeline import BMI_CATEGORY_COLUMN, BMI_CATEGORY_TERM
from three_clock_calibration import CalibrationConfig


def test_four_bmi_levels_use_healthy_reference():
    bmi_notebook = runpy.run_path(str(REPO_ROOT / "notebooks/10_check_figure5_bmi.py"))
    values = pd.Series([0.0, 18.49, 18.5, 24.99, 25.0, 29.99, 30.0, np.nan])
    groups = bmi_notebook["categorize_bmi"](values)
    assert groups.iloc[[0, 7]].isna().all()
    assert groups.iloc[1:7].tolist() == [
        "Underweight", "Healthy weight", "Healthy weight", "Overweight", "Overweight", "Obesity",
    ]
    covariate = dmatrix(BMI_CATEGORY_TERM, {BMI_CATEGORY_COLUMN: groups.iloc[1:7]})
    assert np.all(covariate[np.array([1, 2]), 1:] == 0)
    assert np.all(covariate[np.array([0, 3, 4, 5]), 1:].sum(axis=1) == 1)


def test_acceleration_thresholds_do_not_use_held_out_values():
    rng = np.random.default_rng(25)
    age = rng.uniform(45, 85, size=(150, 1))
    clocks = age + rng.normal(0, 4, size=(150, 3))
    train, test = np.arange(100), np.arange(100, 150)
    config = CalibrationConfig()
    first = fit_clock_features(age, clocks, train, test, config)
    clocks[test] += 30
    second = fit_clock_features(age, clocks, train, test, config)
    assert first[-1] == second[-1]
    np.testing.assert_array_equal(first[2], second[2])
    assert not np.array_equal(first[3], second[3])


def test_auc_bootstrap_with_ties_matches_sklearn():
    y = np.array([0, 0, 1, 1, 1])
    scores = np.array([0.25, 0.70, 0.70, 0.10, 0.99])
    weights = np.array([[1, 1, 1, 1, 1], [3, 2, 4, 1, 3]])
    expected = [roc_auc_score(y, scores, sample_weight=w) for w in weights]
    np.testing.assert_allclose(auc_samples(y, scores, weights), expected)


def test_disease_prediction_writes_matched_held_out_summary(tmp_path):
    n = 300
    rng = np.random.default_rng(24)
    age = rng.uniform(45, 85, n)
    ids = [f"test-{i:04d}" for i in range(n)]
    survey = pd.DataFrame({"participant_id": ids, "chronological_age": age, "visit": "BL"})
    for disease in DISEASES:
        survey[f"{disease}_binary"] = rng.binomial(1, 0.3, size=n).astype(float)
    survey.loc[:4, "diabetes_binary"] = np.nan
    survey["stroke_binary"] = 0
    survey.loc[:8, "stroke_binary"] = 1
    clocks = pd.DataFrame({
        "participant_id": ids, "chronological_age": age,
        **{col: age + rng.normal(0, 5, size=n) for col in CLOCKS},
    })
    survey_path, clock_path = tmp_path / "survey.parquet", tmp_path / "clock.parquet"
    survey.to_parquet(survey_path, index=False)
    clocks.to_parquet(clock_path, index=False)
    output = tmp_path / "statistics"
    settings = {"config": CalibrationConfig(n_splits=3), "repetitions": 100, "seed": 111}
    result = run_disease_prediction(survey_path, clock_path, output, **settings)
    burden = result.loc[result.stage.eq("burden")]
    assert len(burden) == 21
    assert burden.n.eq(n - 5).all()
    assert burden.score.notna().all()
    assert set(burden.family) == {"age", "acceleration", "reference"}
    assert burden.q_global.notna().sum() == 20
    assert result.loc[result.outcome.eq("stroke"), "status"].item() == "insufficient_sample_or_events"
    prevalence = result.loc[result.stage.eq("prevalent") & result.status.eq("ok")]
    assert prevalence.score.between(0, 1).all()
    assert prevalence.brier.between(0, 1).all()
    assert prevalence.groupby("outcome")["n"].nunique().eq(1).all()
    assert "participant_id" not in result.columns
    saved = read_current_disease_prediction(survey_path, clock_path, output, **settings)
    assert len(saved) == len(result)
    path = output / METRICS_FILE
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="Set run_disease_prediction=true"):
        read_current_disease_prediction(survey_path, clock_path, output, **settings)
