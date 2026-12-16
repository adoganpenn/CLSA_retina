import ast
from pathlib import Path


NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "13_longitudinal_mortality_multimorbidity_prediction.py"
)
RECOVERY = NOTEBOOK.parent / "analysis3_bootstrap_recovery_cell.py"


def source_code() -> str:
    lines = NOTEBOOK.read_text().splitlines()
    return "\n".join(line for line in lines if not line.startswith("# MAGIC"))


def test_notebook_is_valid_python_source():
    ast.parse(source_code())


def test_confirmed_mortality_release_and_f1_landmark_contract():
    text = NOTEBOOK.read_text()
    for token in [
        "2209017_UOttawa_EFreeman_Mortality_DRU_Aug2025.zip",
        "ParticipantStatus_CoP_v4_May2025.csv",
        '"death_date"',
        '"censor_date"',
        '"f1_date"',
        "positive prospective follow-up",
        "F1 landmark longitudinal retinal cohort",
    ]:
        assert token in text


def test_visit_timestamps_cross_arrow_as_strings():
    text = NOTEBOOK.read_text()
    expression = (
        '"cast(fundus_visit_timestamp_proxy as string) "\n'
        '        "as fundus_visit_timestamp_proxy"'
    )
    assert text.count(expression) == 2
    assert text.count(".selectExpr(") >= 2
    assert text.count('.rename(columns={"fundus_visit_timestamp_proxy": "index_date"})') == 2


def test_trajectory_feature_is_cross_fitted_and_incremental():
    text = NOTEBOOK.read_text()
    for token in [
        "inner_predictions",
        "unexpected_retinal_aging",
        '"base_plus_baseline_and_trajectory"',
        '"unexpected_beyond_baseline"',
        "trajectory_mortality_incremental_metrics",
    ]:
        assert token in text
    assert "np.triu_indices" not in text
    assert "Survival bootstrap" in text
    assert "bootstrap_values" in text


def test_retinal_horvath_stack_has_nested_leakage_guards():
    text = NOTEBOOK.read_text()
    for token in [
        "outer_test_ids",
        "inner_valid_ids",
        "Outer test IDs leaked",
        "Inner validation IDs leaked",
        '"base_plus_dnam"',
        '"base_plus_retinal_score"',
        '"base_plus_both"',
        '"retinal_beyond_dnam"',
        '"dnam_beyond_retinal"',
    ]:
        assert token in text


def test_incident_disease_accumulation_is_baseline_only_and_auditable():
    text = NOTEBOOK.read_text()
    for token in [
        '"new_disease_count"',
        '"incident_multimorbidity"',
        '"baseline_disease_burden"',
        '"at_risk_disease_count"',
        "PoissonRegressor",
        "LogisticRegression",
        "disease_accumulation_incremental_metrics",
    ]:
        assert token in text


def test_analysis3_consolidates_in_spark_before_collection_and_reports_progress():
    text = NOTEBOOK.read_text()
    for token in [
        '.filter("upper(visit) in (\'BL\', \'F1\', \'FUP1\')")',
        '.groupBy("participant_id", "visit")',
        "spark_functions.first(column, ignorenulls=True)",
        'Disease prediction outer fold {fold}/{splitter.n_splits} starting.',
    ]:
        assert token in text
    recovery = RECOVERY.read_text()
    ast.parse(recovery)
    assert "Recovery stage 1/6" in recovery
    assert "aggregations =" not in recovery
    assert "sap_prediction.groupby" not in recovery


def test_private_and_aggregate_outputs_are_separated():
    text = NOTEBOOK.read_text()
    assert 'private_output = output_root / "01_private"' in text
    assert 'table_output = output_root / "02_tables"' in text
    assert '"raw_dates_persisted": False' in text
    assert "write_private" in text
    assert "write_aggregate" in text
