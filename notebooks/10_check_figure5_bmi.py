# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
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

# MAGIC %pip install statsmodels
# MAGIC from datetime import datetime, timezone
# MAGIC import hashlib
# MAGIC from pathlib import Path
# MAGIC import sys
# MAGIC
# MAGIC import pandas as pd
# MAGIC from pyarrow.parquet import ParquetFile
# MAGIC
# MAGIC
# MAGIC REPO_ROOT = Path("/Workspace/Users/ad0038@pennmedicine.upenn.edu/CLSA/CLSA_retina")
# MAGIC REVISION_ROOT = Path(
# MAGIC     "/Volumes/ophthalmology_analytics/dev_optic/clsa_dataset/revisions_11_24_26"
# MAGIC )
# MAGIC PHENOTYPE_FILE = "patient_three_clock_phenotypes_private.parquet"
# MAGIC QUESTIONNAIRE_FILE = "all_baseline_questionnaire_answers_private.parquet"
# MAGIC BMI_FIELD = "HWT_DBMI_COM"
# MAGIC BMI_ALIASES = ("bmi", "body_mass_index")
# MAGIC BMI_LEVELS = ("Underweight", "Healthy weight", "Overweight", "Obesity")
# MAGIC BMI_CUTOFFS = (0, 18.5, 25, 30, float("inf"))
# MAGIC MODEL_SPECS = {
# MAGIC     "full_without_bmi": (False, False),
# MAGIC     "matched_without_bmi": (True, False),
# MAGIC     "matched_with_bmi": (True, True),
# MAGIC }
# MAGIC
# MAGIC
# MAGIC def baseline_bmi(private_root, clinical):
# MAGIC     cohort_path = private_root / PHENOTYPE_FILE
# MAGIC     bmi_path = private_root / QUESTIONNAIRE_FILE
# MAGIC     cohort_columns = ParquetFile(cohort_path).schema_arrow.names
# MAGIC     aliases = [column for column in BMI_ALIASES if column in cohort_columns]
# MAGIC     cohort = pd.read_parquet(cohort_path, columns=["participant_id", *aliases])
# MAGIC     cohort_ids = clinical.identifiers(cohort.participant_id)
# MAGIC     if cohort_ids.empty or cohort_ids.duplicated().any():
# MAGIC         raise ValueError("Expected a nonempty three-clock cohort with one row per participant.")
# MAGIC
# MAGIC     if not bmi_path.is_file():
# MAGIC         raise FileNotFoundError(
# MAGIC             f"Missing {bmi_path}. Export baseline questionnaire answers from "
# MAGIC             "the epigenetics notebook before running this check."
# MAGIC         )
# MAGIC     if BMI_FIELD not in ParquetFile(bmi_path).schema_arrow.names:
# MAGIC         raise KeyError(f"{BMI_FIELD} is missing from {bmi_path}.")
# MAGIC     baseline = pd.read_parquet(bmi_path, columns=["participant_id", BMI_FIELD])
# MAGIC     baseline["participant_id"] = clinical.identifiers(baseline.participant_id)
# MAGIC     baseline = baseline.set_index("participant_id", verify_integrity=True)[BMI_FIELD]
# MAGIC     matched = baseline.reindex(cohort_ids)
# MAGIC     numeric_bmi = clinical.numeric(matched)
# MAGIC     bmi = numeric_bmi.where(numeric_bmi.gt(0)).astype(float).rename("baseline_bmi")
# MAGIC
# MAGIC     matched_n = int(cohort_ids.isin(baseline.index).sum())
# MAGIC     observed_n = int(bmi.notna().sum())
# MAGIC     coverage = pd.DataFrame(
# MAGIC         [
# MAGIC             {
# MAGIC                 "source": str(cohort_path),
# MAGIC                 "field": column,
# MAGIC                 "field_present": column in aliases,
# MAGIC                 "cohort_n": len(cohort),
# MAGIC                 "matched_n": len(cohort),
# MAGIC                 "valid_bmi_n": int(clinical.numeric(cohort[column]).gt(0).sum())
# MAGIC                 if column in aliases else 0,
# MAGIC             }
# MAGIC             for column in BMI_ALIASES
# MAGIC         ]
# MAGIC         + [
# MAGIC             {
# MAGIC                 "source": str(bmi_path),
# MAGIC                 "field": BMI_FIELD,
# MAGIC                 "field_present": True,
# MAGIC                 "cohort_n": len(cohort),
# MAGIC                 "matched_n": matched_n,
# MAGIC                 "valid_bmi_n": observed_n,
# MAGIC                 "no_source_row_n": len(cohort) - matched_n,
# MAGIC                 "missing_or_nonnumeric_n": matched_n - int(numeric_bmi.notna().sum()),
# MAGIC                 "nonpositive_n": int(numeric_bmi.le(0).sum()),
# MAGIC             }
# MAGIC         ]
# MAGIC     )
# MAGIC     coverage["coverage_pct"] = coverage["valid_bmi_n"] / len(cohort) * 100
# MAGIC     return bmi, coverage, bmi_path
# MAGIC
# MAGIC
# MAGIC def categorize_bmi(bmi):
# MAGIC     """Assign four baseline BMI categories while preserving missing BMI."""
# MAGIC     return pd.cut(bmi.where(bmi.gt(0)), bins=BMI_CUTOFFS, labels=BMI_LEVELS, right=False)
# MAGIC
# MAGIC
# MAGIC def run_clinical_models(private_root, run_root, clinical, bmi_categories):
# MAGIC     from manuscript_pipeline import BMI_CATEGORY_COLUMN, BMI_CATEGORY_TERM
# MAGIC
# MAGIC     class BmiSensitivityAnalysis(clinical.IndividualClockAnalysis):
# MAGIC         def __init__(self, output, match_on_bmi, adjust_for_bmi):
# MAGIC             super().__init__(private_root, output, include_bmi=False)
# MAGIC             self.match_on_bmi = match_on_bmi
# MAGIC             self.adjust_for_bmi = adjust_for_bmi
# MAGIC
# MAGIC         def load(self):
# MAGIC             super().load()
# MAGIC             if self.match_on_bmi:
# MAGIC                 self.baseline[BMI_CATEGORY_COLUMN] = self.baseline.participant_id.map(bmi_categories)
# MAGIC                 self.common_columns.append(BMI_CATEGORY_COLUMN)
# MAGIC             if self.adjust_for_bmi:
# MAGIC                 self.covariate_terms.append(BMI_CATEGORY_TERM)
# MAGIC                 self.covariate_columns.append(BMI_CATEGORY_COLUMN)
# MAGIC             self.audit.append(
# MAGIC                 {
# MAGIC                     "stage": "covariates",
# MAGIC                     "variable": BMI_FIELD,
# MAGIC                     "status": "included" if self.adjust_for_bmi else "omitted",
# MAGIC                     "restricted_to_observed_bmi": self.match_on_bmi,
# MAGIC                     "model_term": BMI_CATEGORY_TERM if self.adjust_for_bmi else None,
# MAGIC                 }
# MAGIC             )
# MAGIC             metrics = [f"m_{metric}" for metric in self.metrics]
# MAGIC             self.tables["metric_correlations"] = (
# MAGIC                 self.baseline.dropna(subset=self.common_columns)[metrics]
# MAGIC                 .corr()
# MAGIC                 .rename_axis("metric")
# MAGIC                 .reset_index()
# MAGIC             )
# MAGIC             return self
# MAGIC
# MAGIC     tables = {
# MAGIC         name: BmiSensitivityAnalysis(run_root / name, match, adjust).run()
# MAGIC         for name, (match, adjust) in MODEL_SPECS.items()
# MAGIC     }
# MAGIC     # The two matched runs use the same complete-case mask for every outcome,
# MAGIC     # including baseline disease-free and follow-up requirements.
# MAGIC     pd.testing.assert_frame_equal(
# MAGIC         tables["matched_without_bmi"]["cohort_flow"],
# MAGIC         tables["matched_with_bmi"]["cohort_flow"],
# MAGIC     )
# MAGIC     for table_name, key_tail in (
# MAGIC         ("separate_clock_associations", ["metric"]),
# MAGIC         ("mutually_adjusted_associations", ["framework", "metric"]),
# MAGIC         ("formal_clock_contrasts", ["framework", "first_metric", "second_metric"]),
# MAGIC     ):
# MAGIC         key = ["stage", "outcome", *key_tail]
# MAGIC         if table_name == "formal_clock_contrasts":
# MAGIC             effect = "coefficient_difference"
# MAGIC             fields = ["n", "status", effect, "ci_low", "ci_high", "p_value", "q_global"]
# MAGIC         else:
# MAGIC             effect = "coefficient"
# MAGIC             fields = ["n", "status", effect, "effect_ratio", "ci_low", "ci_high", "p_value", "q_global"]
# MAGIC         comparison = None
# MAGIC         for name, model_tables in tables.items():
# MAGIC             frame = model_tables[table_name]
# MAGIC             if frame.empty:
# MAGIC                 frame = pd.DataFrame(columns=key + fields)
# MAGIC             frame = frame[[*key, *(field for field in fields if field in frame)]]
# MAGIC             frame = frame.rename(columns={field: f"{field}_{name}" for field in fields})
# MAGIC             comparison = frame if comparison is None else comparison.merge(
# MAGIC                 frame, on=key, how="outer", validate="one_to_one"
# MAGIC             )
# MAGIC         comparison["change_after_bmi_on_matched_sample"] = (
# MAGIC             comparison.get(f"{effect}_matched_with_bmi", float("nan"))
# MAGIC             - comparison.get(f"{effect}_matched_without_bmi", float("nan"))
# MAGIC         )
# MAGIC         clinical.write_csv(comparison, run_root / f"compare_{table_name}.csv")
# MAGIC     return tables
# MAGIC
# MAGIC
# MAGIC def main(repo_root, revision_root, run_models=True):
# MAGIC     source = Path(repo_root) / "src"
# MAGIC     if not (source / "manuscript_clinical.py").is_file():
# MAGIC         raise FileNotFoundError(f"Missing manuscript_clinical.py in {source}. Set repo_root.")
# MAGIC     sys.path.insert(0, str(source))
# MAGIC     import manuscript_clinical as clinical
# MAGIC     from manuscript_pipeline import BMI_REFERENCE, BMI_SPECIFICATION
# MAGIC
# MAGIC     revision_root = Path(revision_root)
# MAGIC     private_root = revision_root / "01_private"
# MAGIC     bmi, coverage, bmi_path = baseline_bmi(private_root, clinical)
# MAGIC     bmi_categories = categorize_bmi(bmi)
# MAGIC     category_counts = (
# MAGIC         bmi_categories.value_counts(sort=False, dropna=False)
# MAGIC         .rename_axis("bmi_category")
# MAGIC         .reset_index(name="participants")
# MAGIC         .astype({"bmi_category": "string"})
# MAGIC         .fillna({"bmi_category": "Missing BMI"})
# MAGIC     )
# MAGIC     timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
# MAGIC     run_root = revision_root / "03_statistics" / "manuscript_figure5_bmi_sensitivity" / timestamp
# MAGIC     run_root.mkdir(parents=True, exist_ok=False)
# MAGIC     clinical.write_csv(coverage, run_root / "bmi_coverage.csv")
# MAGIC     clinical.write_csv(category_counts, run_root / "bmi_category_counts.csv")
# MAGIC     print(coverage.drop(columns="source").to_string(index=False))
# MAGIC     print(category_counts.to_string(index=False))
# MAGIC     print(f"Outputs: {run_root}", flush=True)
# MAGIC     if not run_models:
# MAGIC         return run_root
# MAGIC     if bmi_categories.notna().sum() < 100 or bmi_categories.nunique() != len(BMI_LEVELS):
# MAGIC         raise ValueError("Expected at least 100 observed BMI values and all four categories. "
# MAGIC                          "See bmi_category_counts.csv.")
# MAGIC
# MAGIC     run_clinical_models(private_root, run_root, clinical, bmi_categories)
# MAGIC     with bmi_path.open("rb") as stream:
# MAGIC         bmi_source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
# MAGIC     clinical.write_json(
# MAGIC         {
# MAGIC             "bmi_source": str(bmi_path),
# MAGIC             "bmi_source_sha256": bmi_source_hash,
# MAGIC             "bmi_field": BMI_FIELD,
# MAGIC             "cohort_n": len(bmi),
# MAGIC             "observed_bmi_n": int(bmi.notna().sum()),
# MAGIC             "bmi_specification": BMI_SPECIFICATION,
# MAGIC             "bmi_categories": {
# MAGIC                 "Underweight": "0 < BMI < 18.5",
# MAGIC                 "Healthy weight": "18.5 <= BMI < 25",
# MAGIC                 "Overweight": "25 <= BMI < 30",
# MAGIC                 "Obesity": "BMI >= 30",
# MAGIC             },
# MAGIC             "bmi_reference": BMI_REFERENCE,
# MAGIC             "model_sets": list(MODEL_SPECS),
# MAGIC             "comparison": "Compare matched models to show the change after adding BMI. "
# MAGIC             "Compare the full and matched models without BMI to assess the change due to sample restriction.",
# MAGIC             "notes": "The clinical module's legacy incident reproduction uses age alone by design. "
# MAGIC             "Compare the main separate-clock, joint and contrast tables for BMI sensitivity.",
# MAGIC         },
# MAGIC         run_root / "bmi_sensitivity_manifest.json",
# MAGIC     )
# MAGIC     print(f"Completed BMI sensitivity: {run_root}")
# MAGIC     return run_root
# MAGIC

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

