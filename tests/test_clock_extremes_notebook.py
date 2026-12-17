import ast
from pathlib import Path

import numpy as np
import pandas as pd


NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "14_clock_extremes_disease_mortality.py"
)


def source_code() -> str:
    return "\n".join(
        line for line in NOTEBOOK.read_text().splitlines() if not line.startswith("# MAGIC")
    )


def load_helpers(names):
    tree = ast.parse(source_code())
    selected = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    namespace = {"np": np, "pd": pd, "multipletests": __import__(
        "statsmodels.stats.multitest", fromlist=["multipletests"]
    ).multipletests}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    return namespace


def test_notebook_is_valid_python_source():
    ast.parse(source_code())


def test_three_clocks_equal_weight_combination_and_strict_five_percent_tails():
    text = NOTEBOOK.read_text()
    for token in [
        '"retinal": ("z_retinal_acceleration", "Retinal")',
        '"horvath": ("z_horvath_acceleration", "Horvath")',
        '"hannum": ("z_hannum_acceleration", "Hannum")',
        'lower_quantile", "0.05"',
        'upper_quantile", "0.95"',
        ".mean(axis=1, skipna=False)",
        '"outcome_used_to_define_score_or_threshold": False',
        '"n_rapid_clocks"',
        '"clock_extreme_overlap"',
        'cox_penalizer", "0.0"',
        'minimum_reporting_n", "10"',
        '"small_death_count_suppressed"',
    ]:
        assert token in text
    assert "value < lower threshold; value > upper threshold" in text


def test_extreme_group_helper_assigns_expected_tails_and_keeps_ties_middle():
    helper = load_helpers({"make_extreme_groups"})["make_extreme_groups"]
    values = pd.Series(np.arange(100, dtype=float))
    groups, details = helper(values, 0.05, 0.95)
    assert details["n_decelerated"] == 5
    assert details["n_rapid"] == 5
    assert details["n_middle"] == 90
    assert set(groups.iloc[:5]) == {"decelerated"}
    assert set(groups.iloc[-5:]) == {"rapid"}


def test_planned_outcomes_covariates_and_multiplicity_are_explicit():
    text = NOTEBOOK.read_text()
    for token in [
        '"baseline_disease_burden"',
        '"new_disease_count"',
        '"incident_multimorbidity"',
        '"all_cause_mortality"',
        '"arthritis_any": "Arthritis"',
        '"low_back_pain": "Low back pain"',
        "chronological_age_z_sq",
        "Benjamini-Hochberg within each stage",
        "baseline_disease_burden_z",
        "failed planned fits remain in the family as p=1",
        '"rapid_vs_decelerated"',
        '"rapid_vs_middle"',
        '"decelerated_vs_middle"',
    ]:
        assert token in text


def test_private_and_aggregate_outputs_remain_separate():
    text = NOTEBOOK.read_text()
    assert 'private_output = output_root / "01_private"' in text
    assert 'table_output = output_root / "02_tables"' in text
    assert "clock_extreme_groups_private" in text
    assert "clock_extreme_associations" in text
    assert "participant_id" not in text[text.index("def write_aggregate"):text.index("def write_private")]


def test_bh_helper_corrects_within_requested_family():
    helper = load_helpers({"benjamini_hochberg"})["benjamini_hochberg"]
    frame = pd.DataFrame(
        {
            "stage": ["a", "a", "b", "b"],
            "p_value": [0.01, 0.04, 0.03, 0.20],
        }
    )
    result = helper(frame, ["stage"])
    assert np.allclose(result.loc[result.stage.eq("a"), "q_value"], [0.02, 0.04])
    assert np.allclose(result.loc[result.stage.eq("b"), "q_value"], [0.06, 0.20])
