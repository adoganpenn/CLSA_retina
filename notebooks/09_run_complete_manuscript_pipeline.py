# Databricks notebook source
# MAGIC %md
# MAGIC # Complete CLSA retinal-aging manuscript pipeline
# MAGIC
# MAGIC Run this single notebook to reproduce the analyses, persisted statistics, main
# MAGIC and supplemental figures, publication exports, slide-size previews,
# MAGIC provenance manifests, and an internal governed results bundle for the retinal–DNA
# MAGIC methylation aging manuscript. Each run prints a unique audit directory under
# MAGIC `07_complete_manuscript_run/audit` with stage progress and failure details.
# MAGIC
# MAGIC The main epigenetics notebook remains the source of statistical estimates. This runner
# MAGIC also launches the symmetric three-clock calibration and matched BMI sensitivity analyses,
# MAGIC runs the granular
# MAGIC retinal-by-individual-clock concordance analysis, audits every statistics file named by
# MAGIC the canonical renderer, rebuilds all figures, and displays all canonical figures inline.
# MAGIC
# MAGIC Cross-validation, reporting, and visualization implementation was audited with
# MAGIC procedural guidance from Kassis T, Agarwal V, He Y, Patel D, and Brueckner AM.
# MAGIC *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*.
# MAGIC arXiv:2609.00065 (2026). https://doi.org/10.48550/arXiv.2609.00065

# COMMAND ----------
# MAGIC %pip install pypdf Pillow openpyxl statsmodels

# COMMAND ----------

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import runpy
import sys

import pandas as pd


REPO_ROOT_DEFAULT = Path(
    "/Workspace/Users/ad0038@pennmedicine.upenn.edu/CLSA/CLSA_retina"
)
EPIGENETICS_ROOT_DEFAULT = Path(
    "/Volumes/ophthalmology_analytics/dev_optic/clsa_dataset/revisions_11_24_26"
)


def widget(name: str, default: str, label: str) -> str:
    try:
        dbutils.widgets.text(name, default, label)  # noqa: F821
        return dbutils.widgets.get(name).strip()  # noqa: F821
    except NameError:
        return default


def as_bool(value: str) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"Expected a boolean value, received {value!r}")


repo_root = Path(widget("repo_root", str(REPO_ROOT_DEFAULT), "Repository root"))
epigenetics_root = Path(
    widget("epigenetics_root", str(EPIGENETICS_ROOT_DEFAULT), "Epigenetics output root")
)
source_root = repo_root / "src"
renderer_root = repo_root / "Age_Glaucoma" / "Algorithm Fairness"
run_root = EPIGENETICS_ROOT_DEFAULT / "07_complete_manuscript_run"
print(f"Notebook 09 repository: {repo_root}", flush=True)
if not (source_root / "manuscript_pipeline.py").is_file():
    raise FileNotFoundError(f"Cannot initialize the audit: missing {source_root / 'manuscript_pipeline.py'}")
for import_root in (source_root, renderer_root):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

import manuscript_pipeline as pipeline  # noqa: E402

pipeline = importlib.reload(pipeline)
audit = pipeline.PipelineAudit(run_root)
stage_records = audit.records

with audit.stage("configuration"):
    if epigenetics_root != EPIGENETICS_ROOT_DEFAULT:
        raise ValueError(
            "All manuscript outputs for this revision must be written under "
            f"{EPIGENETICS_ROOT_DEFAULT}. Set the epigenetics_root widget to that exact path; "
            f"received {epigenetics_root}."
        )
    if not renderer_root.is_dir():
        raise FileNotFoundError(f"Renderer directory not found: {renderer_root}")
    calibration_only = as_bool(
        widget("calibration_only", "false", "Run only the Figure 2 calibration check")
    )
    run_main_analysis = as_bool(widget("run_main_analysis", "true", "Run main analysis"))
    run_symmetric_calibration = as_bool(
        widget("run_symmetric_calibration", "true", "Run symmetric calibration")
    )
    run_pairwise_concordance = as_bool(
        widget("run_pairwise_concordance", "true", "Run pairwise concordance")
    )
    run_figure5_analysis = as_bool(
        widget("run_figure5_analysis", "true", "Fit manuscript Figure 5 models")
    )
    run_disease_prediction = as_bool(
        widget("run_disease_prediction", "true", "Fit held-out baseline disease prediction")
    )
    run_bmi_sensitivity = as_bool(
        widget("run_bmi_sensitivity", "true", "Fit matched categorical BMI models")
    )
    render_canonical_figures = as_bool(
        widget("render_canonical_figures", "true", "Render all canonical figures")
    )
    show_figures_inline = as_bool(widget("show_figures_inline", "true", "Display figures"))
    show_statistics_previews = as_bool(
        widget("show_statistics_previews", "true", "Display figure statistics previews")
    )
    statistics_preview_rows = int(
        widget("statistics_preview_rows", "20", "Rows per statistics preview")
    )
    build_results_bundle = as_bool(widget("build_results_bundle", "true", "Build results ZIP"))
    stop_on_child_failure = as_bool(
        widget(
            "stop_on_child_failure",
            "false",
            "Stop immediately on child-notebook failure",
        )
    )
    timeout_seconds = int(widget("timeout_seconds", "0", "Child notebook timeout; 0 = unlimited"))
    bootstrap_repetitions = int(
        widget("bootstrap_repetitions", "2000", "Calibration bootstrap repetitions")
    )
    paired_repetitions = int(
        widget("paired_repetitions", "10000", "Calibration paired repetitions")
    )
    random_seed = int(widget("random_seed", "20261118", "Calibration random seed"))

    statistics_root = epigenetics_root / "03_statistics"
    figure_root = epigenetics_root / "04_figures"
    symmetric_root = epigenetics_root / "06_symmetric_calibration"

    configuration = {
        "repo_root": str(repo_root),
        "epigenetics_root": str(epigenetics_root),
        "calibration_only": calibration_only,
        "run_main_analysis": run_main_analysis,
        "run_symmetric_calibration": run_symmetric_calibration,
        "run_pairwise_concordance": run_pairwise_concordance,
        "run_figure5_analysis": run_figure5_analysis,
        "run_disease_prediction": run_disease_prediction,
        "run_bmi_sensitivity": run_bmi_sensitivity,
        "render_canonical_figures": render_canonical_figures,
        "show_figures_inline": show_figures_inline,
        "show_statistics_previews": show_statistics_previews,
        "statistics_preview_rows": statistics_preview_rows,
        "build_results_bundle": build_results_bundle,
        "stop_on_child_failure": stop_on_child_failure,
        "timeout_seconds": timeout_seconds,
        "bootstrap_repetitions": bootstrap_repetitions,
        "paired_repetitions": paired_repetitions,
        "random_seed": random_seed,
    }
    print(json.dumps(configuration, indent=2))
    audit.event(
        "configuration", "settings", configuration=configuration, python=sys.version.split()[0],
        source_sha256={
            "notebook_09": pipeline.sha256_file(repo_root / "notebooks/09_run_complete_manuscript_pipeline.py"),
            "notebook_08": pipeline.sha256_file(repo_root / "notebooks/08_three_clock_symmetric_calibration.py"),
            "pipeline": pipeline.sha256_file(source_root / "manuscript_pipeline.py"),
        },
    )

# COMMAND ----------
# MAGIC %md
# MAGIC ## Run the analysis notebooks
# MAGIC
# MAGIC The main analysis can run as a child notebook. Calibration runs in this session
# MAGIC so an error is reported directly before Figure 2 validation or downstream models.
# MAGIC Existing checkpoints are reused by the analysis notebooks.

# COMMAND ----------

def notebook_candidates(relative_path: str) -> list[str]:
    path = repo_root / relative_path
    without_suffix = str(path.with_suffix(""))
    with_suffix = str(path)
    if path.suffix.lower() == ".py":
        return [without_suffix, with_suffix]
    return [with_suffix, without_suffix]


def missing_notebook_error(error: Exception) -> bool:
    message = str(error).lower()
    return (
        "notebook not found" in message
        or "notebook does not exist" in message
        or ("unable to access the notebook" in message and "does not exist" in message)
        or ("resource_does_not_exist" in message and "notebook" in message)
    )


def run_main_notebook(relative_path: str) -> None:
    stage = "main_epigenetics_analysis"
    last_lookup_error = None
    with audit.stage(stage, detail=relative_path, continue_on_error=not stop_on_child_failure):
        for candidate in notebook_candidates(relative_path):
            audit.event(stage, "child_notebook_started", path=candidate, timeout_seconds=timeout_seconds)
            try:
                dbutils.notebook.run(candidate, timeout_seconds, {})  # noqa: F821
            except Exception as error:
                audit.event(stage, "child_notebook_error", path=candidate,
                            error_type=type(error).__name__, message=str(error))
                if missing_notebook_error(error):
                    last_lookup_error = error
                    continue
                raise
            audit.event(stage, "child_notebook_completed", path=candidate)
            return
        raise FileNotFoundError(f"No Databricks notebook path resolved for {relative_path}") from last_lookup_error


if calibration_only:
    audit.skip("main_epigenetics_analysis", "calibration_only=true. Using the saved epigenetics inputs.")
elif run_main_analysis:
    run_main_notebook("Age_Glaucoma/Algorithm Fairness/epigenetics.ipynb")
else:
    audit.skip("main_epigenetics_analysis", "run_main_analysis=false. Reusing saved main-analysis outputs.")

calibration_input = epigenetics_root / "01_private" / "baseline_three_age_master_private.parquet"
retinal_oof_input = (
    epigenetics_root / "02_models" / "retfound_chronological_age"
    / "retfound_chronological_age_oof.parquet"
)


calibration_stage = "symmetric_three_clock_calibration"
if calibration_only or run_symmetric_calibration:
    with audit.stage(calibration_stage):
        notebook = repo_root / "notebooks" / "08_three_clock_symmetric_calibration.py"
        runpy.run_path(
            str(notebook),
            init_globals={
                "calibration_parameters": {
                    "repo_root": str(repo_root),
                    "input_path": str(calibration_input),
                    "retinal_oof_path": str(retinal_oof_input),
                    "output_root": str(symmetric_root),
                    "bootstrap_repetitions": str(bootstrap_repetitions),
                    "paired_repetitions": str(paired_repetitions),
                    "random_seed": str(random_seed),
                    "require_raw_retinal_oof": "true",
                },
                "calibration_audit": lambda action, **facts: audit.event(calibration_stage, action, **facts),
            },
        )
else:
    audit.skip(calibration_stage, "run_symmetric_calibration=false. Checking saved calibration outputs.")

with audit.stage("figure2_calibration_validation"):
    calibration_manifest_path = symmetric_root / "02_statistics" / "three_clock_calibration_manifest.json"
    inputs = (
        calibration_input,
        calibration_input.with_name("patient_three_clock_phenotypes_private.parquet"),
        retinal_oof_input,
        calibration_manifest_path,
    )
    audit.event("figure2_calibration_validation", "check_inputs",
                inputs=[{"path": str(path), "exists": path.is_file()} for path in inputs])
    calibration_manifest = pipeline.require_current_three_clock_calibration(
        symmetric_root, calibration_input, retinal_oof_input,
    )
    audit.event(
        "figure2_calibration_validation", "manifest_verified",
        input_path=calibration_manifest["input_path"],
        n=calibration_manifest["n_common_participants"],
        folds=calibration_manifest["folds"],
        raw_retinal_source=calibration_manifest.get("retinal_raw_merge_status"),
    )


if calibration_only:
    with audit.stage("calibration_only_summary"):
        metrics_path = symmetric_root / "02_statistics" / "three_clock_calibration_metrics.csv"
        metrics = pd.read_csv(metrics_path, usecols=["stage", "clock", "n", "mae", "predictive_r2"])
        print(metrics.round(4).to_string(index=False))
    audit.skip("remaining_manuscript_stages", "calibration_only=true. Figure 2 inputs verified.")
    audit.finish()
    dbutils.notebook.exit(  # noqa: F821
        f"Figure 2 calibration completed. Metrics: {metrics_path}. Run audit: {audit.directory}"
    )


def render_pairwise_concordance():
    source = repo_root / "notebooks" / "06_retinal_epigenetic_2x2_figure_s2_source.py"
    runpy.run_path(str(source))["main"](show_figures=False)


if run_pairwise_concordance:
    with audit.stage("pairwise_acceleration_concordance"):
        render_pairwise_concordance()
else:
    audit.skip("pairwise_acceleration_concordance", "run_pairwise_concordance=false. Checking saved concordance.")

concordance_manifest = statistics_root / "figure_S2_manifest.json"
phenotype_parquet = epigenetics_root / "01_private" / "patient_three_clock_phenotypes_private.parquet"
with audit.stage("concordance_validation"):
    audit.event("concordance_validation", "check_inputs",
                manifest=str(concordance_manifest), phenotype=str(phenotype_parquet))
    phenotype_sha256 = pipeline.sha256_file(phenotype_parquet)
    if not concordance_manifest.is_file() or (
        json.loads(concordance_manifest.read_text(encoding="utf-8")).get("source_sha256")
        != phenotype_sha256
    ):
        raise RuntimeError(
            "Table S2 and Figure S3 require concordance results from the current phenotype parquet. "
            "Set run_pairwise_concordance=true."
        )

with audit.stage("restricted_phenotype_tables"):
    from manuscript_phenotypes import export_restricted_phenotypes  # noqa: E402

    export_restricted_phenotypes(statistics_root)

with audit.stage("released_acceleration_correlations"):
    from manuscript_clinical import fdr, write_csv

    correlations = pd.read_csv(statistics_root / "figure_02_acceleration_correlation_forest.csv")
    correlations = correlations.loc[correlations["measure"].isin([
        "epigenetic_age_acceleration_residual", "epigenetic_ieaa", "epigenetic_eeaa",
    ])].copy()
    if len(correlations) != 3 or correlations.measure.nunique() != 3:
        raise ValueError("Expected one correlation for each retained released DNAm definition.")
    correlations = fdr(correlations, [], p_column="pearson_p", q_column="pearson_fdr_q")
    correlations = fdr(correlations, [], p_column="spearman_p", q_column="spearman_fdr_q")
    correlations["fdr_q_global"] = correlations["pearson_fdr_q"]
    write_csv(correlations, statistics_root / "figure_released_acceleration_correlations.csv")


figure5_root = statistics_root / "manuscript_figure5"


def build_figure5_statistics():
    from manuscript_bidirectional import run_bidirectional_age_prediction
    from manuscript_clinical import IndividualClockAnalysis

    private_root = epigenetics_root / "01_private"
    IndividualClockAnalysis(private_root, figure5_root, include_bmi=False).run()
    run_bidirectional_age_prediction(private_root, figure5_root)


with audit.stage("manuscript_figure5_analyses", detail="refit" if run_figure5_analysis else "verify saved models"):
    if run_figure5_analysis:
        build_figure5_statistics()
    else:
        clinical_path = figure5_root / "analysis_manifest.json"
        prediction_path = figure5_root / "bidirectional_prediction_manifest.json"
        if not clinical_path.is_file() or not prediction_path.is_file():
            raise FileNotFoundError("Figure 5 manifests are missing. Set run_figure5_analysis=true.")
        from manuscript_clinical import VERSION as CLINICAL_VERSION

        clinical_manifest = json.loads(clinical_path.read_text(encoding="utf-8"))
        if clinical_manifest.get("analysis_version") != CLINICAL_VERSION:
            raise ValueError("Refit the association models with run_figure5_analysis=true.")
        prediction_manifest = json.loads(prediction_path.read_text(encoding="utf-8"))
        clinical_hashes = {
            Path(source["path"]).name: source["sha256"] for source in clinical_manifest["sources"]
        }
        visit_parquet = phenotype_parquet.with_name("participant_visit_covariates_private.parquet")
        if (
            prediction_manifest["source"]["sha256"] != phenotype_sha256
            or clinical_hashes.get(phenotype_parquet.name) != phenotype_sha256
            or clinical_hashes.get(visit_parquet.name) != pipeline.sha256_file(visit_parquet)
        ):
            raise ValueError("Figure 5 tables are from different inputs. Set run_figure5_analysis=true.")

with audit.stage("baseline_disease_prediction",
                 detail="refit" if run_disease_prediction else "verify saved models"):
    from manuscript_disease_prediction import (
        METRICS_FILE, PREDICTION_DIR, read_current_disease_prediction, run_disease_prediction as fit_prediction,
    )
    from three_clock_calibration import CalibrationConfig

    disease_prediction_root = statistics_root / PREDICTION_DIR
    clock_input = (
        symmetric_root / "01_private" / "three_clock_crossfitted_calibrated_predictions_private.parquet"
    )
    calibrator = calibration_manifest["calibrator"]
    config = CalibrationConfig(
        n_splits=calibration_manifest["folds"], n_knots=calibrator["spline_knots"],
        degree=calibrator["spline_degree"], ridge_alpha=calibrator["ridge_alpha"], seed=random_seed,
    )
    runner = fit_prediction if run_disease_prediction else read_current_disease_prediction
    disease_metrics = runner(
        phenotype_parquet, clock_input, disease_prediction_root,
        config=config, repetitions=bootstrap_repetitions, seed=random_seed,
    )
    audit.event("baseline_disease_prediction", "statistics",
                path=str(disease_prediction_root / METRICS_FILE), rows=len(disease_metrics))
    print(disease_metrics.loc[disease_metrics.stage.eq("burden"), [
        "model", "n", "score", "ci_low", "ci_high", "benefit_vs_chronological_age", "q_global",
    ]].round(4).to_string(index=False))


def build_bmi_sensitivity_statistics():
    notebook = repo_root / "notebooks" / "10_check_figure5_bmi.py"
    if run_bmi_sensitivity:
        bmi_run = runpy.run_path(str(notebook))["main"](repo_root, epigenetics_root)
    else:
        bmi_root = statistics_root / "manuscript_figure5_bmi_sensitivity"
        completed = sorted(bmi_root.glob("*/bmi_sensitivity_manifest.json"))
        if not completed:
            raise FileNotFoundError("No completed BMI models. Set run_bmi_sensitivity=true.")
        bmi_run = completed[-1].parent
    audit.event("manuscript_bmi_sensitivity", "model_outputs", run_path=str(bmi_run))
    pipeline.export_bmi_sensitivity_summary(bmi_run, statistics_root, figure5_root)
    burden = pipeline.read_matched_bmi_burden(bmi_run)
    audit_path = audit.directory / "matched_bmi_burden_comparison.csv"
    burden.to_csv(audit_path, index=False)
    audit.event("manuscript_bmi_sensitivity", "matched_burden_effects",
                path=str(audit_path), rows=len(burden))
    display_columns = ["stage", "metric", "n_matched_with_bmi"]
    for specification in ("matched_without_bmi", "matched_with_bmi"):
        display_columns.extend(f"{column}_{specification}" for column in ("effect_ratio", "q_global"))
    if not run_bmi_sensitivity:
        print(pd.read_csv(bmi_run / "bmi_category_counts.csv").to_string(index=False))
    print("Matched disease-burden estimates per SD of age acceleration, with and without BMI category")
    print(burden[display_columns].round(4).to_string(index=False))
    print(f"Matched estimates with 95% CIs and raw p values: {audit_path}")


with audit.stage("manuscript_bmi_sensitivity", detail="refit" if run_bmi_sensitivity else "verify saved models"):
    build_bmi_sensitivity_statistics()

# COMMAND ----------
# MAGIC %md
# MAGIC ## Audit all canonical figure inputs

# COMMAND ----------

renderer_path = renderer_root / "clsa_figure_renderer.py"
with audit.stage("figure_input_audit", detail=str(statistics_root)):
    requirements = pipeline.discover_renderer_statistics(renderer_path)
    statistics_audit = pipeline.audit_required_statistics(statistics_root, requirements)
    statistics_audit.to_csv(run_root / "canonical_statistics_input_audit.csv", index=False)
    statistics_audit.to_csv(audit.directory / "canonical_statistics_input_audit.csv", index=False)
    missing_statistics = statistics_audit.loc[~statistics_audit["exists"], "file"].tolist()
    audit.event("figure_input_audit", "required_files_checked",
                required=len(statistics_audit), missing=missing_statistics)
    pipeline.require_complete_statistics(statistics_audit)

try:
    display(statistics_audit)  # noqa: F821
except NameError:
    print(statistics_audit.to_string(index=False))

# COMMAND ----------
# MAGIC %md
# MAGIC ## Render and validate every manuscript figure
# MAGIC
# MAGIC The canonical renderer creates publication PDF/TIFF files, screen-preview PNG files,
# MAGIC panel-level exports, a contact sheet, and a provenance manifest. It re-reads the source
# MAGIC tables and checks that manifest-bound numbers match persisted statistics.

# COMMAND ----------

if render_canonical_figures:
    with audit.stage("render_canonical_figures", detail=str(figure_root)):
        os.environ["CLSA_STATISTICS_ROOT"] = str(statistics_root)
        import clsa_figure_renderer

        clsa_figure_renderer = importlib.reload(clsa_figure_renderer)
        render_report = clsa_figure_renderer.render_all(
            figure_root,
            on_render=lambda figure, profile: audit.event(
                "render_canonical_figures", "render_figure", figure=figure, profile=profile,
            ),
        )
        render_report.to_csv(run_root / "canonical_figure_render_report.csv", index=False)
else:
    audit.skip("render_canonical_figures", "render_canonical_figures=false. Checking saved renders.")

with audit.stage("figure_output_validation"):
    figure_manifest_path = figure_root / "figure_manifest.json"
    audit.event("figure_output_validation", "validate_manifest", path=str(figure_manifest_path))
    figure_validation = pipeline.validate_figure_manifest(figure_manifest_path)
    figure_validation.to_csv(run_root / "canonical_figure_output_audit.csv", index=False)
    figure_validation.to_csv(audit.directory / "canonical_figure_output_audit.csv", index=False)
    figure_catalog = pipeline.flatten_figure_manifest(figure_manifest_path)
    figure_catalog.to_csv(run_root / "canonical_figure_catalog.csv", index=False)

# COMMAND ----------
# MAGIC %md
# MAGIC ## Catalog statistics, display all figures, and build the governed bundle

# COMMAND ----------

with audit.stage("catalog_and_run_reports"):
    import clsa_figure_renderer

    main_figure_pdf = clsa_figure_renderer.build_contact_sheet(
        figure_root, pipeline.MAIN_FIGURE_IDS, "main_manuscript_figures.pdf",
    )
    statistics_catalog = pipeline.catalog_files(
        [
            ("main_statistics", statistics_root),
            ("symmetric_calibration_statistics", symmetric_root / "02_statistics"),
        ],
        suffixes=(".csv", ".json", ".md", ".txt", ".parquet"),
    )
    statistics_catalog.to_csv(run_root / "complete_statistics_catalog.csv", index=False)

    figure_file_catalog = pipeline.catalog_files(
        [
            ("canonical_and_companion_figures", figure_root),
            ("symmetric_calibration_figures", symmetric_root / "03_figures"),
        ],
        suffixes=(".png", ".pdf", ".tif", ".tiff", ".json"),
    )
    figure_file_catalog.to_csv(run_root / "complete_figure_file_catalog.csv", index=False)

    manuscript_figure_order = pd.DataFrame([
        {"section": section, "manuscript_label": pipeline.MANUSCRIPT_FIGURE_LABELS[fid],
         "figure_id": fid, "publication_file": f"publication/figure_{fid}.pdf"}
        for section, ids in (("Main", pipeline.MAIN_FIGURE_IDS),
                             ("Supplement", pipeline.SUPPLEMENT_FIGURE_IDS))
        for fid in ids
    ])
    manuscript_figure_order_path = run_root / "manuscript_figure_order.csv"
    manuscript_figure_order.to_csv(manuscript_figure_order_path, index=False)
    run_log_path = audit.stage_path

    report_lines = [
        "# Complete manuscript pipeline run",
        "",
        f"- Canonical figures: {len(pipeline.CANONICAL_FIGURE_IDS)}",
        f"- Canonical renderer statistics inputs: {len(requirements)}",
        f"- Statistics files cataloged: {len(statistics_catalog)}",
        f"- Figure files cataloged: {len(figure_file_catalog)}",
        "- Publication profiles: PDF and 600-dpi LZW TIFF",
        "- Screen profile: PNG",
        "- Private participant tables: excluded from the governed results bundle",
        "",
        "## Stages",
        "",
    ]
    for record in stage_records:
        report_lines.append(
            f"- {record.stage}: {record.status} ({record.elapsed_seconds:.1f} seconds)"
        )
    run_report_path = run_root / "complete_manuscript_run_report.md"
    run_report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    bundle_path = (
        run_root / "CLSA_retinal_aging_manuscript_figures_and_statistics_internal.zip"
        if build_results_bundle
        else None
    )
    manifest_path = run_root / "complete_manuscript_pipeline_manifest.json"
    pipeline.write_run_manifest(
        manifest_path,
        configuration=configuration,
        stages=stage_records,
        required_statistics_count=len(requirements),
        figure_count=len(pipeline.CANONICAL_FIGURE_IDS),
        bundle_path=bundle_path,
    )

if build_results_bundle:
    with audit.stage("governed_results_bundle", detail=str(bundle_path)):
        figure_files = [
            (Path(value), str(Path(value).relative_to(figure_root)))
            for paths in [*figure_validation.paths, *figure_catalog.output_paths]
            for value in paths.split("|")
            if value
        ]
        figure_files.extend(
            (figure_root / name, name)
            for name in (
                "figure_manifest.json",
                "contact_sheet.pdf",
                main_figure_pdf.name,
                "table_S2_pairwise_concordance.pdf",
                "table_S2_pairwise_concordance.png",
            )
            if (figure_root / name).is_file()
        )
        figure_files.extend(
            (path, f"symmetric_calibration/{path.name}")
            for path in sorted((symmetric_root / "03_figures").glob("figure_three_clock_symmetric_calibration_*"))
            if path.suffix in {".png", ".pdf"}
        )
        bundle_inventory = pipeline.build_governed_bundle(
            bundle_path,
            figure_root=figure_root,
            figure_files=figure_files,
            statistics_roots=[
                ("main", statistics_root),
                ("symmetric_calibration", symmetric_root / "02_statistics"),
            ],
            extra_files=[
                run_log_path,
                manuscript_figure_order_path,
                run_report_path,
                manifest_path,
                run_root / "canonical_statistics_input_audit.csv",
                run_root / "canonical_figure_output_audit.csv",
                run_root / "canonical_figure_catalog.csv",
                run_root / "complete_statistics_catalog.csv",
                run_root / "complete_figure_file_catalog.csv",
            ],
        )
        bundle_inventory.to_csv(run_root / "governed_bundle_inventory.csv", index=False)
        print("Governed internal results bundle:", bundle_path)
else:
    audit.skip("governed_results_bundle", "build_results_bundle=false.")


with audit.stage("notebook_previews"):
    try:
        display(figure_validation)  # noqa: F821
        display(statistics_catalog)  # noqa: F821
    except NameError:
        print(figure_validation.to_string(index=False))
        print(statistics_catalog.to_string(index=False))

    if show_figures_inline:
        from IPython.display import Image, Markdown, display as ipython_display

        order = (*pipeline.MAIN_FIGURE_IDS, *pipeline.SUPPLEMENT_FIGURE_IDS)
        for path in pipeline.canonical_slide_previews(figure_root, order):
            figure_id = path.stem.replace("figure_", "")
            if figure_id == order[0]:
                ipython_display(Markdown("# Main manuscript figures"))
            if figure_id == pipeline.SUPPLEMENT_FIGURE_IDS[0]:
                ipython_display(Markdown("# Supplementary figures"))
            ipython_display(Markdown(f"## {pipeline.MANUSCRIPT_FIGURE_LABELS[figure_id]}"))
            ipython_display(Image(data=path.read_bytes(), width=1100))
            associated = figure_catalog.loc[
                figure_catalog["figure_id"].astype(str).eq(figure_id),
                ["panel", "n", "source_files", "source_cells"],
            ].drop_duplicates()
            if not associated.empty:
                ipython_display(Markdown("### Figure statistics and provenance"))
                ipython_display(associated)
            if show_statistics_previews and not associated.empty:
                source_names = sorted(
                    {
                        source_name
                        for value in associated["source_files"].dropna().astype(str)
                        for source_name in value.split("|")
                        if source_name
                    }
                )
                for source_name in source_names:
                    source_path = statistics_root / source_name
                    if source_path.suffix.lower() == ".csv":
                        preview = pd.read_csv(source_path, nrows=statistics_preview_rows)
                    else:
                        continue
                    ipython_display(
                        Markdown(
                            f"#### `{source_name}` — first {min(len(preview), statistics_preview_rows)} rows"
                        )
                    )
                    ipython_display(preview)

        companion_previews = [
            figure_root / "table_S2_pairwise_concordance.png",
            symmetric_root / "03_figures" / "figure_three_clock_symmetric_calibration_scatter.png",
            symmetric_root / "03_figures" / "figure_three_clock_symmetric_calibration_summary.png",
        ]
        existing_companions = [path for path in companion_previews if path.is_file()]
        if existing_companions:
            ipython_display(Markdown("# Companion and reviewer-requested analyses"))
        for path in existing_companions:
            ipython_display(Markdown(f"## {path.stem.replace('_', ' ')}"))
            ipython_display(Image(data=path.read_bytes(), width=1100))
        for path in (
            statistics_root / "table_S2_retinal_individual_clock_association.csv",
            statistics_root / "table_S4_bmi_sensitivity.csv",
            disease_prediction_root / METRICS_FILE,
            symmetric_root / "02_statistics" / "three_clock_calibration_metrics.csv",
            symmetric_root / "02_statistics" / "three_clock_paired_performance_comparisons.csv",
        ):
            if path.is_file():
                ipython_display(Markdown(f"## {path.stem.replace('_', ' ')}"))
                ipython_display(pd.read_csv(path))

audit.finish()
print(run_report_path.read_text(encoding="utf-8"))
print("Main manuscript figures:", main_figure_pdf)
print("Canonical contact sheet:", figure_root / "contact_sheet.pdf")
print("Pipeline manifest:", manifest_path)
failed_stages = [record.stage for record in stage_records if record.status == "failed"]
if failed_stages:
    raise RuntimeError(
        "Available outputs were exported. Failed analysis stages: " + ", ".join(failed_stages)
        + f". See {audit.failure_path}."
    )
print("All requested analysis and export stages completed.")
print("Run audit:", audit.directory)
