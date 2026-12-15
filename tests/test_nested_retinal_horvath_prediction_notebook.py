import ast
from pathlib import Path


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "12_nested_retinal_horvath_prediction.py"


def source_code() -> str:
    lines = NOTEBOOK.read_text().splitlines()
    return "\n".join(line for line in lines if not line.startswith("# MAGIC"))


def test_notebook_is_valid_python_source():
    ast.parse(source_code())


def test_prespecified_four_model_contract():
    text = NOTEBOOK.read_text()
    for token in [
        '"clinical_base": []',
        '"base_plus_dnam"',
        '"base_plus_retinal"',
        '"base_plus_both"',
        '"retinal_beyond_dnam"',
        '"dnam_beyond_retinal"',
    ]:
        assert token in text


def test_no_outcome_driven_clock_selection():
    text = NOTEBOOK.read_text()
    assert 'widget("primary_dnam", "horvath"' in text
    assert "Do not choose between" in text


def test_validation_and_outputs_are_auditable():
    text = NOTEBOOK.read_text()
    for token in [
        "StratifiedKFold",
        "paired_bootstrap",
        "calibration_metrics",
        "likelihood_ratio_tests",
        "q_stage",
        "nested_model_metrics.csv",
        "nested_model_incremental_metrics.csv",
        "analysis_manifest.json",
    ]:
        assert token in text


def test_same_analysis_rows_are_used_for_all_models():
    text = NOTEBOOK.read_text()
    assert "y, predictions, audit = held_out_predictions(frame, outcome, kind" in text
    assert "for name, clocks in MODEL_CLOCKS.items()" in text
