# Longitudinal and multimodal CLSA prediction workflow

The Databricks source notebook is
`notebooks/13_longitudinal_mortality_multimorbidity_prediction.py`.

## Confirmed mortality source

The CLSA project includes a governed all-cause mortality release:

- ZIP: `2209017_UOttawa_EFreeman_Mortality_DRU_Aug2025.zip`
- Member: `2209017_UOttawa_EFreeman_ParticipantStatus_CoP_v4_May2025.csv`
- Required outcome fields: participant ID, vital status, death date, last-known-status date, and baseline/F1 timing fields.

Living participants are censored at the last-known-status date. Deaths with a
valid death date are events. Raw dates are used to derive follow-up but are not
written to durable prediction outputs.

## Analyses

### 1. Unexpected retinal-aging trajectory and post-F1 mortality

The F1 visit is the landmark. An inner-fold ridge model predicts F1 retinal
acceleration from baseline acceleration, baseline age, elapsed time, sex, and
baseline/F1 image counts. The held-out residual is the unexpected retinal-aging
feature. Outer-fold Cox models compare:

1. Clinical base.
2. Base plus baseline retinal acceleration.
3. Base plus F1 retinal acceleration.
4. Base plus unexpected retinal aging.
5. Base plus baseline acceleration and unexpected retinal aging.

The key comparison is unexpected retinal aging beyond baseline retinal
acceleration. Participants who died before or on F1 are excluded by the
positive prospective follow-up requirement.

### 2. Nested retinal mortality score plus Horvath acceleration

RETFound vectors are used to train a ridge-Cox mortality score in the large
retinal cohort. Evaluation occurs in the retinal-Horvath overlap cohort. The
stack is fully nested:

- outer test IDs are removed from every retinal-stage fit;
- outer-training retinal scores are created with additional inner
  cross-fitting; and
- only the final outer-training retinal model predicts the outer test fold.

The common-subset models are:

1. Clinical base.
2. Base plus Horvath acceleration.
3. Base plus retinal mortality score.
4. Base plus both.

Horvath is fixed as the primary DNAm clock. Do not run several clocks and
select the most favorable result.

### 3. Incident multimorbidity and disease accumulation

The primary outcome is the number of newly reported conditions at F1 across
nine conditions observed at both visits. The secondary outcome is two or more
new conditions. Models use baseline-only health predictors plus elapsed time.
The full retinal cohort compares the clinical base with retinal acceleration.
The retinal-Horvath subset repeats the four-model comparison above.

Because exact disease-onset dates are unavailable, this is fixed-visit
prediction, not survival analysis.

## Required governed inputs

The default paths expect the completed epigenetics and SAP pipelines:

- `retinal_longitudinal_repeatability_private.parquet`
- `participant_visit_covariates_private.parquet`
- `patient_three_clock_phenotypes_private.parquet`
- `participant_visit_embeddings.parquet`
- `sap_questionnaire_visit` Delta table
- the mortality release ZIP listed above

Participant-level files must remain in the approved Unity Catalog Volume and
must not be committed to Git.

## Databricks execution

1. Pull or upload the repository to the configured Databricks Repo path.
2. Install `requirements-longitudinal-prediction.txt` on a fresh cluster and
   restart Python.
3. Import or open notebook 13.
4. Review the widgets before running. The reporting defaults are five outer
   folds, three inner folds, 2,000 paired bootstraps, 32 RETFound PCs, and a
   ridge-Cox penalty of 0.1.
5. Leave `primary_dnam=horvath` for the primary run.
6. Run all cells from the beginning.

## Main aggregate outputs

- `trajectory_mortality_metrics.csv`
- `trajectory_mortality_incremental_metrics.csv`
- `retinal_horvath_mortality_metrics.csv`
- `retinal_horvath_mortality_incremental_metrics.csv`
- `disease_accumulation_metrics.csv`
- `disease_accumulation_incremental_metrics.csv`
- cohort-flow, calibration, and fold-audit tables
- `longitudinal_prediction_incremental_summary.png`
- `analysis_manifest.json`

Participant-level out-of-fold predictions are written only under
`01_private/`.

## Interpretation safeguards

- Lead with held-out metric differences and confidence intervals, not fitted
  coefficients or isolated p-values.
- A confidence interval crossing zero is inconclusive.
- Bootstrap intervals condition on the fitted cross-validation predictions and
  do not include refitting uncertainty.
- The analyses are internally validated only; external validation remains
  necessary.
- A two-visit residual is a candidate longitudinal marker, not proof of an
  individual biological aging rate.

## Procedural reference

Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026).
*Scientific Agent Skills: A Library of Procedural Knowledge for Research
Agents*. arXiv:2609.00065. https://doi.org/10.48550/arXiv.2609.00065
