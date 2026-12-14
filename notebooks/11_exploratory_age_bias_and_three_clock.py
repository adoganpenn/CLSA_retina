# Databricks notebook source
# MAGIC %md
# MAGIC # Exploratory retinal age bias and the combined three-clock models
# MAGIC
# MAGIC Run after the main epigenetics notebook has produced the locked baseline
# MAGIC predictions, phenotype frame, questionnaire audit, and longitudinal frame.
# MAGIC This independent run writes aggregate results to a timestamped folder under
# MAGIC `results/age_bias` on the revisions volume.

# COMMAND ----------

from datetime import datetime, timezone
from pathlib import Path
import sys

REPO_ROOT = Path("/Workspace/Users/ad0038@pennmedicine.upenn.edu/CLSA/CLSA_retina")
REVISION_ROOT = Path("/Volumes/ophthalmology_analytics/dev_optic/clsa_dataset/revisions_11_24_26")


def make_summary(validation, sensitivity, nuisance, prediction, comparisons, n_discovery, n_locked):
    raw = validation.set_index("method").loc["raw"]
    text = [
        "# Exploratory retinal age bias and three-clock prediction",
        "",
        f"The locked retinal analysis used {n_discovery:,} discovery and {n_locked:,} validation participants.",
        f"The raw validation MAE was {raw.mae:.3f} years and the calibration slope was {raw.calibration_slope:.3f}.",
        "Raw means the model output before both the age-head calibration and the later spline transfer.",
        "The two gap corrections use observed chronological age. Their MAE and R² are descriptive bias diagnostics.",
        "",
        "## Locked validation bias",
        "",
        "| Method | Slope | MAE | Younger tail | Central ages | Older tail |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in validation.itertuples():
        text.append(
            f"| {row.method} | {row.calibration_slope:.3f} | {row.mae:.3f} | "
            f"{row.lower10_mean_error:.3f} | {row.central80_mean_error:.3f} | {row.upper10_mean_error:.3f} |"
        )
    text.extend([
        "",
        "The age strata use discovery decile cutoffs. Errors and MAE are in years.",
        "",
        "## Downstream sensitivity",
        "",
        "The linear invariance checks passed for the matched discovery-fitted linear residuals.",
        "The saved cross-fitted spline acceleration is a separate reference. Downstream associations use the existing "
        "analysis cohorts and fit outcome models on those cohorts.",
    ])
    for name, values in nuisance.items():
        diagnostics = values["invariance"]
        text.append(
            f"- {name.capitalize()} maximum absolute residual differences were "
            f"{diagnostics['linear_gap_max_abs_residual_difference']:.2g} years for the linear gap correction and "
            f"{diagnostics['inversion_max_abs_scaled_residual_difference']:.2g} years for slope inversion after rescaling."
        )
    successful = sensitivity.loc[sensitivity.status.eq("ok")].copy()
    if not successful.empty:
        successful["direction"] = successful.estimate - successful.estimand.eq("count ratio per SD").astype(int)
        for method in ["raw", "inversion", "linear_gap", "quadratic_gap"]:
            reference = successful.loc[successful.method.eq("primary_spline")]
            compare = successful.loc[successful.method.eq(method)].merge(
                reference, on=["analysis", "outcome", "estimand", "n"], suffixes=("", "_reference"),
            )
            directional = compare.loc[~compare.estimand.eq("omnibus incremental R2")]
            reversed_sign = int((directional.direction * directional.direction_reference < 0).sum())
            changed = int((compare.q.lt(0.05) != compare.q_reference.lt(0.05)).sum())
            text.append(f"- {method} versus the saved spline reference had {reversed_sign} sign reversals and "
                        f"{changed} changes in FDR status across {len(compare)} comparable estimates. "
                        "See the sensitivity table for the individual effects and intervals.")
    unavailable = int(sensitivity.status.ne("ok").sum())
    text.append(f"Flagged or unestimable sensitivity rows: {unavailable}.")
    text.extend(["", "## All three clocks versus individual clocks", ""])
    for domain, table in comparisons.groupby("domain", sort=False):
        singles = table.loc[table.reference_model.isin(["retinal", "horvath", "hannum"])]
        singles = singles.assign(improved=singles.improvement_all_three.gt(0) & singles.q.lt(0.05))
        target_groups = singles.groupby(["outcome", "feature_set"]).improved.agg(["size", "sum"])
        beat_each = int((target_groups["size"].eq(3) & target_groups["sum"].eq(3)).sum())
        text.append(f"- {domain.replace('_', ' ').capitalize()} showed FDR-supported improvement in "
                    f"{int(singles.improved.sum())} of {len(singles)} individual-clock comparisons. "
                    f"The combined model exceeded all three single clocks in {beat_each} of "
                    f"{len(target_groups)} outcome and feature-set comparisons.")
    age_rows = prediction.loc[prediction.domain.eq("age"), ["model", "score", "n"]]
    text.append("")
    text.extend(f"- Locked age MAE for {row.model} was {row.score:.3f} years (n = {int(row.n):,})."
                for row in age_rows.itertuples())
    text.append("")
    text.append("Questionnaire and disease burden estimates are internal out-of-fold comparisons of baseline outcomes. "
                "Intervals are paired participant-bootstrap intervals conditional on the fixed held-out predictions.")
    return "\n".join(text) + "\n"


def main(repo_root=REPO_ROOT, revision_root=REVISION_ROOT, *, repetitions=1000, seed=20261214):
    source_root = Path(repo_root) / "src"
    if not (source_root / "age_bias_exploratory.py").is_file():
        raise FileNotFoundError(f"Sync the exploratory analysis files under {source_root}.")
    sys.path.insert(0, str(source_root))

    import pandas as pd
    from pyarrow.parquet import ParquetFile

    from age_bias_exploratory import (
        DISCOVERY, LOCKED_FILE, LONGITUDINAL_FILE, QUESTION_FILE, VALIDATION,
        load_locked_predictions, locked_validation, participant_table, render_tail_plot, run_downstream,
    )
    from manuscript_clinical import DISEASES, publish_bytes, write_csv, write_json
    from manuscript_phenotypes import DOMAINS
    from manuscript_pipeline import PipelineAudit, sha256_file
    from three_clock_exploratory_prediction import CLOCK_COLUMNS, compare_three_clocks

    revision_root = Path(revision_root)
    private = revision_root / "01_private"
    stats = revision_root / "03_statistics"
    phenotype_path = private / "patient_three_clock_phenotypes_private.parquet"
    questionnaire_path = private / QUESTION_FILE
    audit_path = stats / "questionnaire_variable_audit.csv"
    paths = [private / LOCKED_FILE, private / LONGITUDINAL_FILE, phenotype_path,
             questionnaire_path, audit_path]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing existing epigenetics exports:\n" + "\n".join(missing))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    root = revision_root / "results" / "age_bias" / stamp
    root.mkdir(parents=True, exist_ok=False)
    audit = PipelineAudit(root)
    print(f"Exploratory outputs: {root}", flush=True)

    with audit.stage("read_inputs"):
        hashes = {str(path): sha256_file(path) for path in paths}
        locked = load_locked_predictions(private)
        discovery_ids = set(locked.loc[locked.analysis_phase.eq(DISCOVERY), "participant_id"])
        n_locked = locked.analysis_phase.eq(VALIDATION).sum()
        constructs = {var: label for group in DOMAINS.values() for var, label in group.items()}
        question_audit = pd.read_csv(audit_path, usecols=["variable", "analysis_type"])
        question_types = question_audit.loc[
            question_audit.analysis_type.isin(["numeric", "categorical"])
        ].set_index("variable").analysis_type.to_dict()
        columns = set(ParquetFile(questionnaire_path).schema_arrow.names)
        questionnaire = participant_table(
            questionnaire_path, ["participant_id", *[v for v in constructs if v in columns]],
        )
        available = set(ParquetFile(phenotype_path).schema_arrow.names)
        diseases = [d + "_binary" if d + "_binary" in available else d for d in DISEASES]
        baseline = participant_table(
            phenotype_path, ["participant_id", "chronological_age", *CLOCK_COLUMNS, *diseases],
        )
        audit.event("read_inputs", "cohort_counts", discovery=len(discovery_ids),
                    validation=int(n_locked), three_clock=len(baseline), questionnaire=len(questionnaire))

    with audit.stage("locked_age_bias"):
        validation, strata, parameters = locked_validation(locked)
        write_csv(validation, root / "validation_metrics_by_correction.csv")
        write_csv(strata, root / "validation_age_strata_errors.csv")
        write_json({"locked_age": parameters}, root / "frozen_params.json")
        render_tail_plot(validation, root)

    with audit.stage("downstream_sensitivity"):
        sensitivity, nuisance = run_downstream(private, root, discovery_ids, questionnaire, question_types)
        write_csv(sensitivity, root / "downstream_sensitivity.csv")
        write_json({"locked_age": parameters, "downstream": nuisance}, root / "frozen_params.json")

    with audit.stage("three_clock_prediction"):
        prediction, comparisons = compare_three_clocks(
            locked, baseline, questionnaire, question_types, constructs, seed, repetitions,
        )
        for table in (prediction, comparisons):
            table["outcome_label"] = table.outcome.map(constructs).fillna(table.outcome)
        write_csv(prediction, root / "three_clock_prediction_metrics.csv")
        write_csv(comparisons, root / "all_three_vs_single_clock.csv")

    with audit.stage("publish_report"):
        if hashes != {str(path): sha256_file(path) for path in paths}:
            raise RuntimeError("An exploratory input changed during the run. Rerun on a fixed set of outputs.")
        summary = make_summary(validation, sensitivity, nuisance, prediction, comparisons,
                                len(discovery_ids), n_locked)
        publish_bytes(summary.encode(), root / "exploratory_summary.md")
        write_json({
            "discovery_n": len(discovery_ids), "locked_n": int(n_locked), "seed": seed,
            "bootstrap_repetitions": repetitions, "inputs": hashes,
            "locked_raw_columns": {"discovery": "retinal_age_raw_oof", "validation": "retinal_age_raw"},
            "existing_calibration": "Discovery OOF pre-transfer age estimate predicts true age via 5-knot cubic spline and ridge alpha 1.",
            "downstream_reference": "Saved main-pipeline cross-fitted spline acceleration. Sensitivity uses matched discovery-fitted linear residuals of the manuscript age score.",
            "prediction_fdr": "BH over paired comparisons within each prediction domain.",
            "sensitivity_fdr": "BH within each downstream outcome family and correction method.",
        }, root / "analysis_manifest.json")
    audit.finish()
    print(summary)
    return root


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
