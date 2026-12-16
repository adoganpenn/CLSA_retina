# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Exploratory retinal age bias and the combined three-clock models
# MAGIC
# MAGIC Run after the main epigenetics notebook has produced the locked baseline
# MAGIC predictions, phenotype frame, questionnaire audit, and longitudinal frame.
# MAGIC This independent run writes aggregate results to a timestamped folder under
# MAGIC `results/age_bias` on the revisions volume.

# COMMAND ----------

# MAGIC %pip install statsmodels
# MAGIC
# MAGIC from datetime import datetime, timezone
# MAGIC from pathlib import Path
# MAGIC import sys
# MAGIC
# MAGIC REPO_ROOT = Path("/Workspace/Users/ad0038@pennmedicine.upenn.edu/CLSA/CLSA_retina")
# MAGIC REVISION_ROOT = Path("/Volumes/ophthalmology_analytics/dev_optic/clsa_dataset/revisions_11_24_26")
# MAGIC
# MAGIC
# MAGIC def make_summary(validation, sensitivity, nuisance, prediction, comparisons, n_discovery, n_locked):
# MAGIC     raw = validation.set_index("method").loc["raw"]
# MAGIC     text = [
# MAGIC         "# Exploratory retinal age bias and three-clock prediction",
# MAGIC         "",
# MAGIC         f"The locked retinal analysis used {n_discovery:,} discovery and {n_locked:,} validation participants.",
# MAGIC         f"The raw validation MAE was {raw.mae:.3f} years and the calibration slope was {raw.calibration_slope:.3f}.",
# MAGIC         "Raw means the model output before both the age-head calibration and the later spline transfer.",
# MAGIC         "The two gap corrections use observed chronological age. Their MAE and R² are descriptive bias diagnostics.",
# MAGIC         "",
# MAGIC         "## Locked validation bias",
# MAGIC         "",
# MAGIC         "| Method | Slope | MAE | Younger tail | Central ages | Older tail |",
# MAGIC         "|---|---:|---:|---:|---:|---:|",
# MAGIC     ]
# MAGIC     for row in validation.itertuples():
# MAGIC         text.append(
# MAGIC             f"| {row.method} | {row.calibration_slope:.3f} | {row.mae:.3f} | "
# MAGIC             f"{row.lower10_mean_error:.3f} | {row.central80_mean_error:.3f} | {row.upper10_mean_error:.3f} |"
# MAGIC         )
# MAGIC     text.extend([
# MAGIC         "",
# MAGIC         "The age strata use discovery decile cutoffs. Errors and MAE are in years.",
# MAGIC         "",
# MAGIC         "## Downstream sensitivity",
# MAGIC         "",
# MAGIC         "The linear invariance checks passed for the matched discovery-fitted linear residuals.",
# MAGIC         "The saved cross-fitted spline acceleration is a separate reference. Downstream associations use the existing "
# MAGIC         "analysis cohorts and fit outcome models on those cohorts.",
# MAGIC     ])
# MAGIC     for name, values in nuisance.items():
# MAGIC         diagnostics = values["invariance"]
# MAGIC         text.append(
# MAGIC             f"- {name.capitalize()} maximum absolute residual differences were "
# MAGIC             f"{diagnostics['linear_gap_max_abs_residual_difference']:.2g} years for the linear gap correction and "
# MAGIC             f"{diagnostics['inversion_max_abs_scaled_residual_difference']:.2g} years for slope inversion after rescaling."
# MAGIC         )
# MAGIC     successful = sensitivity.loc[sensitivity.status.eq("ok")].copy()
# MAGIC     if not successful.empty:
# MAGIC         successful["direction"] = successful.estimate - successful.estimand.eq("count ratio per SD").astype(int)
# MAGIC         for method in ["raw", "inversion", "linear_gap", "quadratic_gap"]:
# MAGIC             reference = successful.loc[successful.method.eq("primary_spline")]
# MAGIC             compare = successful.loc[successful.method.eq(method)].merge(
# MAGIC                 reference, on=["analysis", "outcome", "estimand", "n"], suffixes=("", "_reference"),
# MAGIC             )
# MAGIC             directional = compare.loc[~compare.estimand.eq("omnibus incremental R2")]
# MAGIC             reversed_sign = int((directional.direction * directional.direction_reference < 0).sum())
# MAGIC             changed = int((compare.q.lt(0.05) != compare.q_reference.lt(0.05)).sum())
# MAGIC             text.append(f"- {method} versus the saved spline reference had {reversed_sign} sign reversals and "
# MAGIC                         f"{changed} changes in FDR status across {len(compare)} comparable estimates. "
# MAGIC                         "See the sensitivity table for the individual effects and intervals.")
# MAGIC     unavailable = int(sensitivity.status.ne("ok").sum())
# MAGIC     text.append(f"Flagged or unestimable sensitivity rows: {unavailable}.")
# MAGIC     text.extend(["", "## All three clocks versus individual clocks", ""])
# MAGIC     for domain, table in comparisons.groupby("domain", sort=False):
# MAGIC         singles = table.loc[table.reference_model.isin(["retinal", "horvath", "hannum"])]
# MAGIC         singles = singles.assign(improved=singles.improvement_all_three.gt(0) & singles.q.lt(0.05))
# MAGIC         target_groups = singles.groupby(["outcome", "feature_set"]).improved.agg(["size", "sum"])
# MAGIC         beat_each = int((target_groups["size"].eq(3) & target_groups["sum"].eq(3)).sum())
# MAGIC         text.append(f"- {domain.replace('_', ' ').capitalize()} showed FDR-supported improvement in "
# MAGIC                     f"{int(singles.improved.sum())} of {len(singles)} individual-clock comparisons. "
# MAGIC                     f"The combined model exceeded all three single clocks in {beat_each} of "
# MAGIC                     f"{len(target_groups)} outcome and feature-set comparisons.")
# MAGIC     age_rows = prediction.loc[prediction.domain.eq("age"), ["model", "score", "n"]]
# MAGIC     text.append("")
# MAGIC     text.extend(f"- Locked age MAE for {row.model} was {row.score:.3f} years (n = {int(row.n):,})."
# MAGIC                 for row in age_rows.itertuples())
# MAGIC     text.append("")
# MAGIC     text.append("Questionnaire and disease burden estimates are internal out-of-fold comparisons of baseline outcomes. "
# MAGIC                 "Intervals are paired participant-bootstrap intervals conditional on the fixed held-out predictions.")
# MAGIC     return "\n".join(text) + "\n"
# MAGIC
# MAGIC
# MAGIC def main(repo_root=REPO_ROOT, revision_root=REVISION_ROOT, *, repetitions=1000, seed=20261214):
# MAGIC     source_root = Path(repo_root) / "src"
# MAGIC     if not (source_root / "age_bias_exploratory.py").is_file():
# MAGIC         raise FileNotFoundError(f"Sync the exploratory analysis files under {source_root}.")
# MAGIC     sys.path.insert(0, str(source_root))
# MAGIC
# MAGIC     import pandas as pd
# MAGIC     from pyarrow.parquet import ParquetFile
# MAGIC
# MAGIC     from age_bias_exploratory import (
# MAGIC         DISCOVERY, LOCKED_FILE, LONGITUDINAL_FILE, QUESTION_FILE, VALIDATION,
# MAGIC         load_locked_predictions, locked_validation, participant_table, render_tail_plot, run_downstream,
# MAGIC     )
# MAGIC     from manuscript_clinical import DISEASES, publish_bytes, write_csv, write_json
# MAGIC     from manuscript_phenotypes import DOMAINS
# MAGIC     from manuscript_pipeline import PipelineAudit, sha256_file
# MAGIC     from three_clock_exploratory_prediction import CLOCK_COLUMNS, compare_three_clocks
# MAGIC
# MAGIC     revision_root = Path(revision_root)
# MAGIC     private = revision_root / "01_private"
# MAGIC     stats = revision_root / "03_statistics"
# MAGIC     phenotype_path = private / "patient_three_clock_phenotypes_private.parquet"
# MAGIC     questionnaire_path = private / QUESTION_FILE
# MAGIC     audit_path = stats / "questionnaire_variable_audit.csv"
# MAGIC     paths = [private / LOCKED_FILE, private / LONGITUDINAL_FILE, phenotype_path,
# MAGIC              questionnaire_path, audit_path]
# MAGIC     missing = [str(path) for path in paths if not path.is_file()]
# MAGIC     if missing:
# MAGIC         raise FileNotFoundError("Missing existing epigenetics exports:\n" + "\n".join(missing))
# MAGIC
# MAGIC     stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
# MAGIC     root = revision_root / "results" / "age_bias" / stamp
# MAGIC     root.mkdir(parents=True, exist_ok=False)
# MAGIC     audit = PipelineAudit(root)
# MAGIC     print(f"Exploratory outputs: {root}", flush=True)
# MAGIC
# MAGIC     with audit.stage("read_inputs"):
# MAGIC         hashes = {str(path): sha256_file(path) for path in paths}
# MAGIC         locked = load_locked_predictions(private)
# MAGIC         discovery_ids = set(locked.loc[locked.analysis_phase.eq(DISCOVERY), "participant_id"])
# MAGIC         n_locked = locked.analysis_phase.eq(VALIDATION).sum()
# MAGIC         constructs = {var: label for group in DOMAINS.values() for var, label in group.items()}
# MAGIC         question_audit = pd.read_csv(audit_path, usecols=["variable", "analysis_type"])
# MAGIC         question_types = question_audit.loc[
# MAGIC             question_audit.analysis_type.isin(["numeric", "categorical"])
# MAGIC         ].set_index("variable").analysis_type.to_dict()
# MAGIC         columns = set(ParquetFile(questionnaire_path).schema_arrow.names)
# MAGIC         questionnaire = participant_table(
# MAGIC             questionnaire_path, ["participant_id", *[v for v in constructs if v in columns]],
# MAGIC         )
# MAGIC         available = set(ParquetFile(phenotype_path).schema_arrow.names)
# MAGIC         diseases = [d + "_binary" if d + "_binary" in available else d for d in DISEASES]
# MAGIC         baseline = participant_table(
# MAGIC             phenotype_path, ["participant_id", "chronological_age", *CLOCK_COLUMNS, *diseases],
# MAGIC         )
# MAGIC         audit.event("read_inputs", "cohort_counts", discovery=len(discovery_ids),
# MAGIC                     validation=int(n_locked), three_clock=len(baseline), questionnaire=len(questionnaire))
# MAGIC
# MAGIC     with audit.stage("locked_age_bias"):
# MAGIC         validation, strata, parameters = locked_validation(locked)
# MAGIC         write_csv(validation, root / "validation_metrics_by_correction.csv")
# MAGIC         write_csv(strata, root / "validation_age_strata_errors.csv")
# MAGIC         write_json({"locked_age": parameters}, root / "frozen_params.json")
# MAGIC         render_tail_plot(validation, root)
# MAGIC
# MAGIC     with audit.stage("downstream_sensitivity"):
# MAGIC         sensitivity, nuisance = run_downstream(private, root, discovery_ids, questionnaire, question_types)
# MAGIC         write_csv(sensitivity, root / "downstream_sensitivity.csv")
# MAGIC         write_json({"locked_age": parameters, "downstream": nuisance}, root / "frozen_params.json")
# MAGIC
# MAGIC     with audit.stage("three_clock_prediction"):
# MAGIC         prediction, comparisons = compare_three_clocks(
# MAGIC             locked, baseline, questionnaire, question_types, constructs, seed, repetitions,
# MAGIC         )
# MAGIC         for table in (prediction, comparisons):
# MAGIC             table["outcome_label"] = table.outcome.map(constructs).fillna(table.outcome)
# MAGIC         write_csv(prediction, root / "three_clock_prediction_metrics.csv")
# MAGIC         write_csv(comparisons, root / "all_three_vs_single_clock.csv")
# MAGIC
# MAGIC     with audit.stage("publish_report"):
# MAGIC         if hashes != {str(path): sha256_file(path) for path in paths}:
# MAGIC             raise RuntimeError("An exploratory input changed during the run. Rerun on a fixed set of outputs.")
# MAGIC         summary = make_summary(validation, sensitivity, nuisance, prediction, comparisons,
# MAGIC                                 len(discovery_ids), n_locked)
# MAGIC         publish_bytes(summary.encode(), root / "exploratory_summary.md")
# MAGIC         write_json({
# MAGIC             "discovery_n": len(discovery_ids), "locked_n": int(n_locked), "seed": seed,
# MAGIC             "bootstrap_repetitions": repetitions, "inputs": hashes,
# MAGIC             "locked_raw_columns": {"discovery": "retinal_age_raw_oof", "validation": "retinal_age_raw"},
# MAGIC             "existing_calibration": "Discovery OOF pre-transfer age estimate predicts true age via 5-knot cubic spline and ridge alpha 1.",
# MAGIC             "downstream_reference": "Saved main-pipeline cross-fitted spline acceleration. Sensitivity uses matched discovery-fitted linear residuals of the manuscript age score.",
# MAGIC             "prediction_fdr": "BH over paired comparisons within each prediction domain.",
# MAGIC             "sensitivity_fdr": "BH within each downstream outcome family and correction method.",
# MAGIC         }, root / "analysis_manifest.json")
# MAGIC     audit.finish()
# MAGIC     print(summary)
# MAGIC     return root
# MAGIC

# COMMAND ----------

if __name__ == "__main__":
    try:
        widgets = dbutils.widgets  # noqa: F821
    except NameError:
        import argparse

        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
        parser.add_argument("--revision-root", type=Path, default=REVISION_ROOT)
        parser.add_argument("--bootstrap-repetitions", type=int, default=1000)
        parser.add_argument("--seed", type=int, default=20261214)
        args = parser.parse_args()
        main(args.repo_root, args.revision_root, repetitions=args.bootstrap_repetitions, seed=args.seed)
    else:
        widgets.text("repo_root", str(REPO_ROOT), "Repository root")
        widgets.text("revision_root", str(REVISION_ROOT), "Saved CLSA revision root")
        widgets.text("bootstrap_repetitions", "1000", "Paired bootstrap repetitions")
        widgets.text("seed", "20261214", "Random seed")
        main(widgets.get("repo_root").strip(), widgets.get("revision_root").strip(),
             repetitions=int(widgets.get("bootstrap_repetitions")), seed=int(widgets.get("seed")))

