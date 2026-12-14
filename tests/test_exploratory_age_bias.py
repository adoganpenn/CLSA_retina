from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from age_bias_exploratory import (
    DISCOVERY, VALIDATION, fit_downstream_residuals, locked_validation,
)
from three_clock_exploratory_prediction import paired_improvements


def test_locked_age_parameters_use_discovery_only():
    rng = np.random.default_rng(15)
    ages = rng.uniform(45, 85, 180)
    phase = np.where(np.arange(len(ages)) < 120, DISCOVERY, VALIDATION)
    retinal = 20 + .7 * ages + rng.normal(0, .9, len(ages))
    frame = pd.DataFrame({"chronological_age": ages, "raw": retinal,
                          "retinal_age_locked": retinal, "analysis_phase": phase})
    metrics, strata, original = locked_validation(frame)
    edited = frame.copy()
    edited.loc[edited.analysis_phase.eq(VALIDATION), "raw"] += 12
    _, _, changed = locked_validation(edited)
    assert original == changed
    assert set(metrics.loc[metrics.uses_observed_age_to_correct, "method"]) == {
        "linear_gap", "quadratic_gap",
    }
    assert strata.loc[strata.method.eq("raw") & strata.age_group.str.startswith("decile_"), "n"].sum() == 60


def test_affine_residualization_matches_but_quadratic_can_change():
    rng = np.random.default_rng(11)
    age = rng.uniform(45, 85, 140)
    score = 20 + .7 * age + .03 * (age - 65)**2 + rng.normal(size=len(age))
    training = np.arange(len(age)) < 100
    residual, params = fit_downstream_residuals(age, score, training)
    np.testing.assert_allclose(residual["raw"], residual["linear_gap"], atol=1e-10)
    np.testing.assert_allclose(residual["raw"], residual["inversion"] * params["inversion"][0], atol=1e-10)
    assert np.max(np.abs(residual["quadratic_gap"] - residual["raw"])) > 1


def test_paired_improvement_has_benefit_orientation():
    rows = paired_improvements({
        "all_three": np.array([1., 2., 3., 4.]),
        "retinal": np.array([2., 3., 4., 5.]),
        "horvath": np.array([0., 1., 2., 3.]),
    }, 1, 100, {})
    results = {row["reference_model"]: row for row in rows}
    assert results["retinal"]["improvement_all_three"] == pytest.approx(1)
    assert results["retinal"]["ci_low"] == pytest.approx(1)
    assert results["horvath"]["improvement_all_three"] == pytest.approx(-1)
