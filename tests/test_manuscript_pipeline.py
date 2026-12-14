import ast
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import zipfile

REPO_ROOT = Path(__file__).parents[1]
SOURCE_ROOT = REPO_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from manuscript_pipeline import (  # noqa: E402
    CANONICAL_FIGURE_IDS,
    CANONICAL_PROFILES,
    StageRecord,
    audit_required_statistics,
    build_governed_bundle,
    discover_renderer_statistics,
    require_complete_statistics,
    validate_figure_manifest,
    write_run_manifest,
)
import manuscript_pipeline as manuscript_pipeline_module  # noqa: E402


def test_canonical_renderer_statistics_inventory_is_complete():
    renderer = (
        REPO_ROOT
        / "Age_Glaucoma"
        / "Algorithm Fairness"
        / "clsa_figure_renderer.py"
    )
    requirements = discover_renderer_statistics(renderer)
    files = {requirement.file for requirement in requirements}
    assert len(files) == len(requirements)
    assert "figure_01_cohort_flow.csv" in files
    assert "../06_symmetric_calibration/01_private/three_clock_crossfitted_calibrated_predictions_private.parquet" in files
    assert "../06_symmetric_calibration/02_statistics/three_clock_calibration_metrics.csv" in files
    assert "table_S4_bmi_sensitivity.csv" in files
    assert CANONICAL_FIGURE_IDS[-1] == "S14"
    assert manuscript_pipeline_module.MAIN_FIGURE_IDS == ("02", "S3", "03", "05")
    assert "manuscript_disease_prediction/disease_prediction_metrics.csv" in files
    assert "restricted_phenotypes/all_restricted_associations.csv" in files
    assert "restricted_phenotypes/figure_S10_restricted_associations.csv" in files
    assert "manuscript_figure5/03_statistics/bidirectional_scalar_age_prediction.csv" in files
    assert "figure_S2_profile_counts.csv" in files
    assert "longitudinal_quality_adjusted_stability.csv" in files
    assert all(requirement.producing_cell > 0 for requirement in requirements)


def test_statistics_audit_names_missing_file_and_cell():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        renderer = root / "renderer.py"
        renderer.write_text(
            'a = Source("present.csv", 12)\nb = Source("missing.parquet", 55)\n',
            encoding="utf-8",
        )
        (root / "present.csv").write_text("x\n1\n", encoding="utf-8")
        requirements = discover_renderer_statistics(renderer)
        audit = audit_required_statistics(root, requirements)
        assert audit["exists"].sum() == 1
        try:
            require_complete_statistics(audit)
        except FileNotFoundError as error:
            message = str(error)
            assert "missing.parquet" in message
            assert "55" in message
        else:
            raise AssertionError("Missing statistics should fail the audit")


def test_manifest_validation_requires_every_figure_and_profile():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        figures = {}
        for figure_id in CANONICAL_FIGURE_IDS:
            profiles = {}
            for profile in CANONICAL_PROFILES:
                path = root / profile / f"figure_{figure_id}.dat"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"figure")
                profiles[profile] = {"paths": [str(path)]}
            figures[f"figure_{figure_id}"] = {"profiles": profiles, "panels": {}}
        manifest = root / "figure_manifest.json"
        manifest.write_text(json.dumps({"figures": figures}), encoding="utf-8")
        result = validate_figure_manifest(manifest)
        assert len(result) == len(CANONICAL_FIGURE_IDS) * len(CANONICAL_PROFILES)
        assert result["all_outputs_exist"].all()


def test_governed_bundle_excludes_private_paths():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        figures = root / "figures"
        statistics = root / "statistics"
        (figures / "slide").mkdir(parents=True)
        (figures / "01_private").mkdir(parents=True)
        statistics.mkdir()
        (figures / "slide" / "figure_01.png").write_bytes(b"png")
        (figures / "01_private" / "participant.png").write_bytes(b"private")
        (statistics / "metrics.csv").write_text("metric,value\nmae,4.2\n")
        (statistics / "patient_private.csv").write_text("id\n1\n")
        destination = root / "bundle.zip"
        inventory = build_governed_bundle(
            destination,
            figure_root=figures,
            statistics_roots=[("main", statistics)],
        )
        with zipfile.ZipFile(destination) as archive:
            names = archive.namelist()
            assert archive.testzip() is None
        assert "figures/slide/figure_01.png" in names
        assert "statistics/main/metrics.csv" in names
        assert not any("private" in name.lower() for name in names)
        assert destination.is_file()
        assert not destination.with_name(destination.name + ".partial").exists()
        assert len(inventory) == 2


def test_governed_bundle_falls_back_when_volume_replace_is_unsupported():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        figures = root / "figures"
        figures.mkdir()
        (figures / "figure.png").write_bytes(b"figure")
        destination = root / "bundle.zip"
        with patch.object(
            manuscript_pipeline_module.os,
            "replace",
            side_effect=OSError(5, "Input/output error"),
        ):
            build_governed_bundle(
                destination,
                figure_root=figures,
                statistics_roots=[],
            )
        with zipfile.ZipFile(destination) as archive:
            assert archive.namelist() == ["figures/figure.png"]
            assert archive.testzip() is None
        assert not destination.with_name(destination.name + ".partial").exists()


def test_run_manifest_records_configuration_and_stages():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "manifest.json"
        stage = StageRecord(
            stage="analysis",
            status="completed",
            started_utc="2026-01-01T00:00:00+00:00",
            finished_utc="2026-01-01T00:01:00+00:00",
            elapsed_seconds=60.0,
        )
        write_run_manifest(
            path,
            configuration={"run": True},
            stages=[stage],
            required_statistics_count=34,
            figure_count=16,
            bundle_path=Path("/governed/bundle.zip"),
        )
        payload = json.loads(path.read_text())
        assert payload["required_statistics_count"] == 34
        assert payload["canonical_figure_count"] == 16
        assert payload["stages"][0]["status"] == "completed"


def test_master_databricks_notebook_is_single_complete_entrypoint():
    notebook = REPO_ROOT / "notebooks" / "09_run_complete_manuscript_pipeline.py"
    source = notebook.read_text(encoding="utf-8")
    ast.parse(source)
    for required in (
        "epigenetics.ipynb",
        "08_three_clock_symmetric_calibration.py",
        "06_retinal_epigenetic_2x2_figure_s2_source.py",
        "export_restricted_phenotypes",
        "run_bidirectional_age_prediction",
        "export_bmi_sensitivity_summary",
        "10_check_figure5_bmi.py",
        "discover_renderer_statistics",
        "render_all",
        "validate_figure_manifest",
        "canonical_slide_previews",
        "build_governed_bundle",
        "show_figures_inline",
        "show_statistics_previews",
        "Figure statistics and provenance",
        "revisions_11_24_26",
        "All manuscript outputs for this revision must be written under",
        '"stop_on_child_failure"',
        "continue_on_error=not stop_on_child_failure",
        "pipeline.PipelineAudit",
        "audit.failure_path",
        "figure2_calibration_validation",
        "on_render",
        "contact_sheet.pdf",
    ):
        assert required in source


def test_bmi_summary_uses_the_matched_model_outputs(tmp_path):
    import pandas as pd
    import pytest

    private = tmp_path / "baseline_bmi_private.parquet"
    private.write_bytes(b"test BMI source")
    source = {"path": str(private), "sha256": manuscript_pipeline_module.sha256_file(private)}
    main = tmp_path / "main"
    main.mkdir()
    bmi = tmp_path / "completed_bmi"
    bmi.mkdir()
    (main / "analysis_manifest.json").write_text(json.dumps({
        "sources": [source], "covariate_terms": ["age_z"],
    }))
    (bmi / "bmi_sensitivity_manifest.json").write_text(json.dumps({
        "bmi_source": str(private), "bmi_source_sha256": source["sha256"],
        "bmi_specification": manuscript_pipeline_module.BMI_SPECIFICATION,
    }))
    for spec, n, successes in [
        ("full_without_bmi", 1405, (6, 6)),
        ("matched_without_bmi", 1402, (6, 6)),
        ("matched_with_bmi", 1402, (4, 0)),
    ]:
        stats = bmi / spec / "03_statistics"
        stats.mkdir(parents=True)
        terms = ["age_z"]
        if spec == "matched_with_bmi":
            terms.append(manuscript_pipeline_module.BMI_CATEGORY_TERM)
        (stats.parent / "analysis_manifest.json").write_text(json.dumps({
            "sources": [source], "covariate_terms": terms,
        }))
        pd.DataFrame({"stage": ["prevalent"], "common_model_n": [n]}).to_csv(
            stats / "cohort_flow.csv", index=False,
        )
        pd.DataFrame({
            "stage": ["burden", "burden_complete"], "metric": ["retinal", "retinal"],
            "n": [n, n - 36], "status": ["ok", "ok"],
        }).to_csv(stats / "separate_clock_associations.csv", index=False)
        pd.DataFrame({
            "stage": ["burden", "burden_complete"], "estimable_associations": [7, 7],
            "nominal_p_lt_0_05": [successes[0], 2 if spec == "matched_with_bmi" else 6],
            "global_q_lt_0_05": [successes[1], successes[1]],
        }).to_csv(stats / "high_level_summary.csv", index=False)

    result = manuscript_pipeline_module.export_bmi_sensitivity_summary(bmi, tmp_path, main)
    adjusted = result.loc[result.specification.eq("matched_with_bmi")]
    assert adjusted["n"].tolist() == [1402, 1366]
    assert adjusted["nominal_p_lt_0_05"].tolist() == [4, 2]
    assert adjusted["global_q_lt_0_05"].tolist() == [0, 0]
    assert (tmp_path / "table_S4_bmi_sensitivity.csv").is_file()
    assert adjusted["bmi_specification"].eq(manuscript_pipeline_module.BMI_SPECIFICATION).all()

    bmi_manifest_path = bmi / "bmi_sensitivity_manifest.json"
    categorical_manifest = bmi_manifest_path.read_text()
    old_manifest = json.loads(categorical_manifest)
    old_manifest["bmi_specification"] = "Continuous baseline BMI"
    bmi_manifest_path.write_text(json.dumps(old_manifest))
    with pytest.raises(ValueError, match="older specification"):
        manuscript_pipeline_module.export_bmi_sensitivity_summary(bmi, tmp_path, main)
    bmi_manifest_path.write_text(categorical_manifest)

    changed_flow = bmi / "matched_with_bmi/03_statistics/cohort_flow.csv"
    pd.DataFrame({"stage": ["prevalent"], "common_model_n": [1401]}).to_csv(
        changed_flow, index=False,
    )
    with pytest.raises(AssertionError):
        manuscript_pipeline_module.export_bmi_sensitivity_summary(bmi, tmp_path, main)


def test_master_audit_captures_original_calibration_failure(tmp_path):
    from types import SimpleNamespace

    import pytest

    notebook = REPO_ROOT / "notebooks/09_run_complete_manuscript_pipeline.py"
    source = notebook.read_text(encoding="utf-8").replace(
        "/Volumes/ophthalmology_analytics/dev_optic/clsa_dataset/revisions_11_24_26",
        str(tmp_path),
    )
    values = {"repo_root": str(REPO_ROOT), "run_main_analysis": "false"}
    widgets = SimpleNamespace(text=lambda name, default, _: values.setdefault(name, default), get=values.get)
    with pytest.raises(FileNotFoundError, match="Three-clock input not found"):
        exec(compile(source, str(notebook), "exec"), {"dbutils": SimpleNamespace(widgets=widgets)})

    audit_root = tmp_path / "07_complete_manuscript_run/audit"
    directory, = audit_root.iterdir()
    failure = (directory / "pipeline_failure_diagnostic.md").read_text()
    assert "First failed stage: symmetric_three_clock_calibration" in failure
    assert "08_three_clock_symmetric_calibration.py" in failure
    assert "FileNotFoundError: Three-clock input not found" in failure
    audit = json.loads((directory / "run_audit.json").read_text())
    assert audit["status"] == "failed"
    assert [(s["stage"], s["status"]) for s in audit["stages"]] == [
        ("configuration", "completed"),
        ("main_epigenetics_analysis", "skipped"),
        ("symmetric_three_clock_calibration", "failed"),
    ]
    probe = next(event for event in audit["events"] if event["action"] == "locate_inputs")
    assert probe["primary_exists"] is False
    assert probe["fallback_exists"] is False
    assert probe["retinal_oof_exists"] is False


def test_audit_keeps_the_first_failure_and_run_history(tmp_path):
    import pandas as pd
    import pytest

    first = manuscript_pipeline_module.PipelineAudit(tmp_path)
    with first.stage("main", continue_on_error=True):
        raise RuntimeError("Databricks child failed")
    with pytest.raises(ValueError, match="metrics disagree"):
        with first.stage("figure_render"):
            assert pd.read_csv(first.stage_path).iloc[-1]["status"] == "running"
            first.event("figure_render", "render_figure", figure="02", profile="publication")
            raise ValueError("metrics disagree")
    second = manuscript_pipeline_module.PipelineAudit(tmp_path)
    second.finish()
    assert first.directory != second.directory
    report = first.failure_path.read_text()
    assert "First failed stage: main" in report
    assert "Databricks child failed" in report
    assert "metrics disagree" in report
    assert not second.failure_path.exists()


def test_matched_bmi_burden_report_includes_nonsignificant_estimates(tmp_path):
    import pandas as pd
    import pytest

    rows = []
    for stage, n in (("burden", 1402), ("burden_complete", 1366), ("prevalent", 1400)):
        row = {"stage": stage, "metric": "retinal"}
        for spec, ratio, q in (("matched_without_bmi", 1.060, 0.0243),
                               ("matched_with_bmi", 1.038, 0.115)):
            values = {"n": n, "status": "ok", "effect_ratio": ratio, "ci_low": 0.998,
                      "ci_high": 1.103, "p_value": q / 2, "q_global": q}
            row.update({f"{key}_{spec}": val for key, val in values.items()})
        rows.append(row)
    path = tmp_path / "compare_separate_clock_associations.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    report = manuscript_pipeline_module.read_matched_bmi_burden(tmp_path)
    assert report.stage.tolist() == ["burden", "burden_complete"]
    assert report.effect_ratio_matched_with_bmi.tolist() == [1.038, 1.038]
    assert report.q_global_matched_with_bmi.tolist() == [0.115, 0.115]

    rows[0]["n_matched_with_bmi"] = 1401
    pd.DataFrame(rows).to_csv(path, index=False)
    with pytest.raises(ValueError, match="sample sizes differ"):
        manuscript_pipeline_module.read_matched_bmi_burden(tmp_path)
