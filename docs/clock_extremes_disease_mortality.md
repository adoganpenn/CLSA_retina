# Clock-acceleration extremes, disease burden, and mortality

The Databricks source notebook is
`notebooks/14_clock_extremes_disease_mortality.py`.

## Question and exposure definitions

The notebook tests whether participants in the upper 5% of an age-adjusted
clock-acceleration score differ from those in the lower 5% in disease burden,
new-condition accumulation, or all-cause mortality. The persisted cross-fitted
retinal, Horvath, and Hannum acceleration z scores are analyzed separately.

The combined score is fixed before outcome analysis: the equal-weight mean of
the three persisted z scores among complete cases, standardized once before its
5th and 95th percentiles are calculated. It is not fitted to disease or death.
This makes the result interpretable as concordant acceleration across all three
measures, not as an optimized clinical risk score.

## Analyses

The primary contrast is rapid versus decelerated. Rapid versus middle and
decelerated versus middle are secondary contrasts that identify which tail
drives the result.

- Baseline burden is the complete count of diabetes, hypertension, heart
  disease, stroke, arthritis, osteoporosis, asthma/COPD, cancer, and low back
  pain. Negative-binomial models report adjusted count ratios.
- Disease-specific baseline prevalence is secondary and reports adjusted odds
  ratios.
- New-condition accumulation uses participants with all nine conditions
  observed at baseline and F1. The count model offsets by the number of
  conditions still at risk and adjusts for follow-up interval and baseline
  disease burden. Incident multimorbidity and individual incident conditions
  are secondary.
- Mortality begins at the released CLSA baseline date. Deaths use the released
  death date and other participants are censored at last known status. Cox
  models report adjusted hazard ratios. Combined-score Kaplan–Meier curves are
  descriptive and unadjusted.

Models adjust for chronological age and age squared, sex, smoking when
informative, and BMI when requested and sufficiently observed. Benjamini–
Hochberg correction is applied separately within each result stage across all
four scores and all three planned contrasts. Arthritis and low back pain remain
in the prespecified nine-condition family. The reporting Cox models are
unpenalized so changing the reference group does not change the estimand.
Failed planned fits remain in their correction family with `p=1`.

## Run in Databricks

1. Pull the repository revision containing notebook 14.
2. Open `notebooks/14_clock_extremes_disease_mortality.py` as a Databricks
   source notebook.
3. Leave the reporting defaults at `lower_quantile=0.05` and
   `upper_quantile=0.95` unless a separately labeled sensitivity analysis is
   planned.
4. Confirm that `private_source` contains
   `patient_three_clock_phenotypes_private.parquet` and
   `participant_visit_covariates_private.parquet`.
5. Confirm that the mortality ZIP widget points to the governed CLSA mortality
   release, then run all cells from the top.

Participant-level outputs stay under `01_private`. Aggregate tables are written
under `02_tables`, figures under `03_figures`, and the extracted restricted
mortality member under `04_restricted_extract`. Nonzero aggregate cells below
the default reporting threshold of 10 are suppressed.

## Main outputs

- `clock_extreme_thresholds.csv`
- `clock_extreme_overlap.csv` and `clock_extreme_group_patterns.csv`
- `clock_extreme_associations.csv`
- `clock_extreme_descriptive_summary.csv`
- `clock_extreme_analysis_audit.csv`
- `clock_extreme_disease_burden_forest.png`
- `clock_extreme_mortality_forest.png`
- `combined_clock_extremes_kaplan_meier.png`
- `analysis_manifest.json`

The 5% groups are exploratory operational categories, not validated clinical
thresholds. A tail-to-tail association does not by itself establish a graded
relationship, causality, or useful individual prediction.

## Procedural reference

Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026).
*Scientific Agent Skills: A Library of Procedural Knowledge for Research
Agents*. arXiv:2609.00065. https://doi.org/10.48550/arXiv.2609.00065
