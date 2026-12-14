# Databricks notebook source
# MAGIC %md
# MAGIC # Figure 5 BMI coverage and sensitivity
# MAGIC
# MAGIC Match baseline CLSA BMI (`HWT_DBMI_COM`) to the saved three-clock cohort.
# MAGIC Compare the existing Figure 5 disease models with and without baseline BMI
# MAGIC category on the same complete-BMI sample. The four BMI categories are
# MAGIC underweight (<18.5), healthy weight (18.5 to <25, reference), overweight
# MAGIC (25 to <30), and obesity (≥30). A full-sample run without BMI shows changes
# MAGIC due to restricting the sample alone. Set `run_models` to false for coverage
# MAGIC only. The script uses the repository's clinical model code and saves
# MAGIC statistics to a separate run directory under the revisions volume.

# COMMAND ----------

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys

import pandas as pd
from pyarrow.parquet import ParquetFile


REPO_ROOT = Path("/Workspace/Users/ad0038@pennmedicine.upenn.edu/CLSA/CLSA_retina")
REVISION_ROOT = Path(
    "/Volumes/ophthalmology_analytics/dev_optic/clsa_dataset/revisions_11_24_26"
)
PHENOTYPE_FILE = "patient_three_clock_phenotypes_private.parquet"
QUESTIONNAIRE_FILE = "all_baseline_questionnaire_answers_private.parquet"
BMI_FIELD = "HWT_DBMI_COM"
BMI_ALIASES = ("bmi", "body_mass_index")
BMI_LEVELS = ("Underweight", "Healthy weight", "Overweight", "Obesity")
BMI_CUTOFFS = (0, 18.5, 25, 30, float("inf"))
MODEL_SPECS = {
    "full_without_bmi": (False, False),
    "matched_without_bmi": (True, False),
    "matched_with_bmi": (True, True),
}


def baseline_bmi(private_root, clinical):
    cohort_path = private_root / PHENOTYPE_FILE
    bmi_path = private_root / QUESTIONNAIRE_FILE
    cohort_columns = ParquetFile(cohort_path).schema_arrow.names
    aliases = [column for column in BMI_ALIASES if column in cohort_columns]
    cohort = pd.read_parquet(cohort_path, columns=["participant_id", *aliases])
    cohort_ids = clinical.identifiers(cohort.participant_id)
    if cohort_ids.empty or cohort_ids.duplicated().any():
        raise ValueError("Expected a nonempty three-clock cohort with one row per participant.")

    if not bmi_path.is_file():
        raise FileNotFoundError(
            f"Missing {bmi_path}. Export baseline questionnaire answers from "
            "the epigenetics notebook before running this check."
        )
    if BMI_FIELD not in ParquetFile(bmi_path).schema_arrow.names:
        raise KeyError(f"{BMI_FIELD} is missing from {bmi_path}.")
    baseline = pd.read_parquet(bmi_path, columns=["participant_id", BMI_FIELD])
    baseline["participant_id"] = clinical.identifiers(baseline.participant_id)
    baseline = baseline.set_index("participant_id", verify_integrity=True)[BMI_FIELD]
    matched = baseline.reindex(cohort_ids)
    numeric_bmi = clinical.numeric(matched)
    bmi = numeric_bmi.where(numeric_bmi.gt(0)).astype(float).rename("baseline_bmi")

    matched_n = int(cohort_ids.isin(baseline.index).sum())
    observed_n = int(bmi.notna().sum())
    coverage = pd.DataFrame(
        [
            {
                "source": str(cohort_path),
                "field": column,
                "field_present": column in aliases,
                "cohort_n": len(cohort),
                "matched_n": len(cohort),
                "valid_bmi_n": int(clinical.numeric(cohort[column]).gt(0).sum())
                if column in aliases else 0,
            }
            for column in BMI_ALIASES
        ]
        + [
            {
                "source": str(bmi_path),
                "field": BMI_FIELD,
                "field_present": True,
                "cohort_n": len(cohort),
                "matched_n": matched_n,
                "valid_bmi_n": observed_n,
                "no_source_row_n": len(cohort) - matched_n,
                "missing_or_nonnumeric_n": matched_n - int(numeric_bmi.notna().sum()),
                "nonpositive_n": int(numeric_bmi.le(0).sum()),
            }
        ]
    )
    coverage["coverage_pct"] = coverage["valid_bmi_n"] / len(cohort) * 100
    return bmi, coverage, bmi_path


def categorize_bmi(bmi):
    """Assign four baseline BMI categories while preserving missing BMI."""
    return pd.cut(bmi.where(bmi.gt(0)), bins=BMI_CUTOFFS, labels=BMI_LEVELS, right=False)


def run_clinical_models(private_root, run_root, clinical, bmi_categories):
    from manuscript_pipeline import BMI_CATEGORY_COLUMN, BMI_CATEGORY_TERM

    class BmiSensitivityAnalysis(clinical.IndividualClockAnalysis):
        def __init__(self, output, match_on_bmi, adjust_for_bmi):
            super().__init__(private_root, output, include_bmi=False)
            self.match_on_bmi = match_on_bmi
            self.adjust_for_bmi = adjust_for_bmi

        def load(self):
            super().load()
            if self.match_on_bmi:
                self.baseline[BMI_CATEGORY_COLUMN] = self.baseline.participant_id.map(bmi_categories)
                self.common_columns.append(BMI_CATEGORY_COLUMN)
            if self.adjust_for_bmi:
                self.covariate_terms.append(BMI_CATEGORY_TERM)
                self.covariate_columns.append(BMI_CATEGORY_COLUMN)
            self.audit.append(
                {
                    "stage": "covariates",
                    "variable": BMI_FIELD,
                    "status": "included" if self.adjust_for_bmi else "omitted",
                    "restricted_to_observed_bmi": self.match_on_bmi,
                    "model_term": BMI_CATEGORY_TERM if self.adjust_for_bmi else None,
                }
            )
            metrics = [f"m_{metric}" for metric in self.metrics]
            self.tables["metric_correlations"] = (
                self.baseline.dropna(subset=self.common_columns)[metrics]
                .corr()
                .rename_axis("metric")
                .reset_index()
            )
            return self

    tables = {
        name: BmiSensitivityAnalysis(run_root / name, match, adjust).run()
        for name, (match, adjust) in MODEL_SPECS.items()
    }
    # The two matched runs use the same complete-case mask for every outcome,
    # including baseline disease-free and follow-up requirements.
    pd.testing.assert_frame_equal(
        tables["matched_without_bmi"]["cohort_flow"],
        tables["matched_with_bmi"]["cohort_flow"],
    )
    for table_name, key_tail in (
        ("separate_clock_associations", ["metric"]),
        ("mutually_adjusted_associations", ["framework", "metric"]),
        ("formal_clock_contrasts", ["framework", "first_metric", "second_metric"]),
    ):
        key = ["stage", "outcome", *key_tail]
        if table_name == "formal_clock_contrasts":
            effect = "coefficient_difference"
            fields = ["n", "status", effect, "ci_low", "ci_high", "p_value", "q_global"]
        else:
            effect = "coefficient"
            fields = ["n", "status", effect, "effect_ratio", "ci_low", "ci_high", "p_value", "q_global"]
        comparison = None
        for name, model_tables in tables.items():
            frame = model_tables[table_name]
            if frame.empty:
                frame = pd.DataFrame(columns=key + fields)
            frame = frame[[*key, *(field for field in fields if field in frame)]]
            frame = frame.rename(columns={field: f"{field}_{name}" for field in fields})
            comparison = frame if comparison is None else comparison.merge(
                frame, on=key, how="outer", validate="one_to_one"
            )
        comparison["change_after_bmi_on_matched_sample"] = (
            comparison.get(f"{effect}_matched_with_bmi", float("nan"))
            - comparison.get(f"{effect}_matched_without_bmi", float("nan"))
        )
        clinical.write_csv(comparison, run_root / f"compare_{table_name}.csv")
    return tables


def main(repo_root, revision_root, run_models=True):
    source = Path(repo_root) / "src"
    if not (source / "manuscript_clinical.py").is_file():
        raise FileNotFoundError(f"Missing manuscript_clinical.py in {source}. Set repo_root.")
    sys.path.insert(0, str(source))
    import manuscript_clinical as clinical
    from manuscript_pipeline import BMI_REFERENCE, BMI_SPECIFICATION

    revision_root = Path(revision_root)
    private_root = revision_root / "01_private"
    bmi, coverage, bmi_path = baseline_bmi(private_root, clinical)
    bmi_categories = categorize_bmi(bmi)
    category_counts = (
        bmi_categories.value_counts(sort=False, dropna=False)
        .rename_axis("bmi_category")
        .reset_index(name="participants")
        .astype({"bmi_category": "string"})
        .fillna({"bmi_category": "Missing BMI"})
    )
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_root = revision_root / "03_statistics" / "manuscript_figure5_bmi_sensitivity" / timestamp
    run_root.mkdir(parents=True, exist_ok=False)
    clinical.write_csv(coverage, run_root / "bmi_coverage.csv")
    clinical.write_csv(category_counts, run_root / "bmi_category_counts.csv")
    print(coverage.drop(columns="source").to_string(index=False))
    print(category_counts.to_string(index=False))
    print(f"Outputs: {run_root}", flush=True)
    if not run_models:
        return run_root
    if bmi_categories.notna().sum() < 100 or bmi_categories.nunique() != len(BMI_LEVELS):
        raise ValueError("Expected at least 100 observed BMI values and all four categories. "
                         "See bmi_category_counts.csv.")

    run_clinical_models(private_root, run_root, clinical, bmi_categories)
    with bmi_path.open("rb") as stream:
        bmi_source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    clinical.write_json(
        {
            "bmi_source": str(bmi_path),
            "bmi_source_sha256": bmi_source_hash,
            "bmi_field": BMI_FIELD,
            "cohort_n": len(bmi),
            "observed_bmi_n": int(bmi.notna().sum()),
            "bmi_specification": BMI_SPECIFICATION,
            "bmi_categories": {
                "Underweight": "0 < BMI < 18.5",
                "Healthy weight": "18.5 <= BMI < 25",
                "Overweight": "25 <= BMI < 30",
                "Obesity": "BMI >= 30",
            },
            "bmi_reference": BMI_REFERENCE,
            "model_sets": list(MODEL_SPECS),
            "comparison": "Compare matched models to show the change after adding BMI. "
            "Compare the full and matched models without BMI to assess the change due to sample restriction.",
            "notes": "The clinical module's legacy incident reproduction uses age alone by design. "
            "Compare the main separate-clock, joint and contrast tables for BMI sensitivity.",
        },
        run_root / "bmi_sensitivity_manifest.json",
    )
    print(f"Completed BMI sensitivity: {run_root}")
    return run_root


# COMMAND ----------

if __name__ == "__main__":
    try:
        dbutils.widgets.text("repo_root", str(REPO_ROOT), "Repository root")
        dbutils.widgets.dropdown("run_models", "true", ["true", "false"], "Run models")
    except NameError:
        main(REPO_ROOT, REVISION_ROOT)
    else:
        main(
            dbutils.widgets.get("repo_root").strip(),
            REVISION_ROOT,
            run_models=dbutils.widgets.get("run_models") == "true",
        )
