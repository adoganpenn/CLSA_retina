# Nested retinal + DNAm disease-prediction analysis

The Databricks source notebook is `notebooks/12_nested_retinal_horvath_prediction.py`.

## Scientific question

Using one DNAm clock selected before outcome analysis, compare four models on identical participants and held-out folds:

1. Clinical base model.
2. Base plus DNAm acceleration.
3. Base plus retinal acceleration.
4. Base plus both acceleration measures.

Horvath is the primary available DNAm comparator. Hannum is available only as a labeled sensitivity analysis through the `primary_dnam` widget. The notebook must not be run with both clocks and then selectively report the more favorable result.

## Required private inputs

The `private_source` widget must point to a directory or ZIP containing:

- `patient_three_clock_phenotypes_private.parquet`
- `participant_visit_covariates_private.parquet`

The completed local export contains aggregate statistics but not these private participant-level tables, so a valid local rerun is not possible from the publication CSVs alone.

## Databricks execution

Import the repository as a Databricks Repo or upload the Python source as a notebook. Set:

- `private_source`: governed directory or ZIP containing the private inputs.
- `output_root`: governed output directory.
- `primary_dnam`: leave as `horvath` for the primary analysis.
- `n_splits`: leave as `5` unless a prespecified computational reason requires otherwise.
- `bootstraps`: use `2000` for reporting; a smaller value may be used only for a smoke test.
- `include_bmi`: `auto` includes BMI only when a BMI column exists and has at least 80% coverage. The decision uses missingness, not the outcome.

Optional covariates can be supplied through the extra numeric and categorical widgets, but additions should be defined before examining results.

Use a Databricks ML Runtime or install `requirements-nested-prediction.txt` on the cluster before running the notebook.

## Outputs

- `nested_model_metrics.csv`: held-out AUC, average precision, Brier score and log loss for binary outcomes; R-squared, MAE, RMSE and Poisson deviance for burden.
- `nested_model_incremental_metrics.csv`: paired-bootstrap changes for all nested comparisons. Positive values always indicate improvement.
- `nested_model_calibration.csv`: calibration intercept, slope, observed mean and predicted mean.
- `nested_model_likelihood_ratio_tests.csv`: conventional full-sample nested GLM tests with stage-wide FDR correction.
- `nested_model_cohort_flow.csv`: starting and analyzed sample sizes and event counts.
- `nested_model_fold_audit.csv`: fold sizes and events without participant identifiers.
- `retinal_dnam_correlations.csv`: retinal–DNAm overlap in each matched analysis sample.
- `incremental_auc_primary_comparisons.png`: retinal beyond DNAm and DNAm beyond retinal.
- `analysis_manifest.json`: configuration, covariates, software and limitations.

## Interpretation

The primary comparisons are `retinal_beyond_dnam` and `dnam_beyond_retinal`. A confidence interval spanning zero is inconclusive. Likelihood-ratio significance is not evidence of held-out improvement. Results remain internal-validation estimates until reproduced in an external cohort.

This workflow follows the statistical-analysis and statsmodels procedural guidance used to define matched samples, nested comparisons, held-out validation, calibration, uncertainty, and multiplicity handling.

## Procedural reference

Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. arXiv:2609.00065. https://doi.org/10.48550/arXiv.2609.00065
