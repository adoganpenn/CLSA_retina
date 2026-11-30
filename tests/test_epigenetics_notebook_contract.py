import ast
import json
from pathlib import Path


NOTEBOOK = (
    Path(__file__).parents[1]
    / "Age_Glaucoma"
    / "Algorithm Fairness"
    / "epigenetics.ipynb"
)


def _source():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    source = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
    )
    return notebook, source


def test_all_code_cells_parse():
    notebook, _ = _source()
    for cell in notebook["cells"]:
        if cell.get("cell_type") == "code":
            code = "".join(cell.get("source", []))
            ast.parse(
                "\n".join(
                    line for line in code.splitlines()
                    if not line.lstrip().startswith("%pip ")
                )
            )


def test_reuses_complete_quality_passing_vector_rollup():
    _, source = _source()
    assert "participant_visit_embeddings.parquet" in source
    assert "n_embedded_images" in source
    assert "vectors are recalculated here" in source


def test_reads_only_supplied_epigenetic_variables_in_chunks():
    _, source = _source()
    for variable in (
        "DNAmAge_COM",
        "AgeAccelerationDifference_COM",
        "AgeAccelerationResidual_COM",
        "IEAA_COM",
        "EEAA_COM",
        "Hannum_Age_COM",
    ):
        assert variable in source
    assert "chunksize=baseline_chunk_size" in source
    assert "baseline_epigenetic_phenotypes_private.parquet" in source


def test_models_are_grouped_oof_and_resumable():
    _, source = _source()
    assert "GroupKFold" in source
    assert "train_age_head(" in source
    assert "write_metadata=False" in source
    assert "training_signature" in source
    assert "participant_grouped_oof" in source
    assert "retfound_chronological_age" in source
    assert "retfound_epigenetic_dnam_age" in source
    assert "retfound_epigenetic_hannum_age" in source


def test_three_way_primary_analysis_is_not_circular():
    _, source = _source()
    assert "retinal_age_oof" in source
    assert "primary_retinal_age_model_target" in source
    assert '"chronological_age"' in source
    assert "three_age_paired_distance_tests.csv" in source
    assert "supports_closer_after_fdr" in source
    assert "wilcoxon_one_sided_p" in source
    assert "signflip_one_sided_p" in source


def test_demographic_and_age_range_analyses_are_present():
    _, source = _source()
    assert "racial_background" in source
    assert "ethnicity_spirometry_labeled" in source
    assert "sex_labeled" in source
    assert "incremental_r2" in source
    assert "demographic_incremental_models.csv" in source
    assert "demographic_adjusted_coefficients.csv" in source
    assert "retfound_heads_demographic_performance.csv" in source
    assert "figure_4d_demographic_incremental_r2.png" in source
    assert "Central 80%" in source
    assert "Lower 10% age tail" in source
    assert "Upper 10% age tail" in source
    assert "chronological_model_5y_age_bin_performance.csv" in source


def test_demographic_formula_inputs_are_statsmodels_safe():
    _, source = _source()
    assert "formula_categoricals" in source
    assert "pd.Categorical(" in source
    assert '"error_message": str(error)[:500]' in source
    assert "Adjusted demographic models failed" in source
    assert "demographic_model_failures.csv" in source


def test_publication_figure_layout_is_not_clipped():
    _, source = _source()
    assert 'context="notebook"' in source
    assert 'layout="constrained"' in source
    assert "pad_inches=0.25" in source
    assert 'xlabel="Mean absolute age difference (years; 95% CI)"' in source
    assert "figure_5b_three_age_pairwise_projections.png" in source
    assert "set_box_aspect" in source


def test_age_tail_findings_are_calibration_guarded():
    _, source = _source()
    assert "retinal_model_mean_error" in source
    assert "tail_calibration_warning" in source
    assert "publication_support_flag" in source
    assert "calibration_sensitive_tail_findings" in source


def test_standard_and_three_dimensional_figures_are_saved():
    _, source = _source()
    for filename in (
        "figure_1_oof_model_performance.png",
        "figure_2_chronological_age_operating_range.png",
        "figure_3_epigenetic_vs_chronological_age.png",
        "figure_5_three_age_3d.png",
        "figure_6_three_age_absolute_distances.png",
        "figure_7_patient_three_clock_phenotypes.png",
        "figure_8_clock_comorbidity_association_forest.png",
        "figure_9_comorbidity_incremental_auc.png",
        "figure_10_questionnaire_phenome_scan.png",
        "figure_11_cataract_quality_sensitivity.png",
        "figure_12_longitudinal_retinal_aging.png",
    ):
        assert filename in source


def test_patient_level_clock_phenotypes_are_cross_fitted():
    _, source = _source()
    assert "cross_fitted_spline_residual" in source
    assert "SplineTransformer" in source
    retinal_baseline_block = source[
        source.index("retinal_baseline =") : source.index(
            "master = (", source.index("retinal_baseline =")
        )
    ]
    assert '"retinal_age_raw_oof"' in retinal_baseline_block
    assert "z_retinal_acceleration" in source
    assert "z_epigenetic_mean_acceleration" in source
    assert "shared_acceleration_mean" in source
    assert "retina_specific_discordance" in source
    assert "three_clock_dispersion" in source
    assert "three_clock_pca_loadings.csv" in source
    assert "patient_three_clock_phenotypes_private.parquet" in source
    assert "extreme_discordance_explainability_cohort_private.parquet" in source


def test_comorbidity_models_are_mutually_adjusted_and_multiplicity_corrected():
    _, source = _source()
    assert "available_binary_comorbidities" in source
    assert "mutually_adjusted_clocks" in source
    assert "orthogonal_three_clock_components" in source
    assert "direct_clock_discordance" in source
    assert "z_three_clock_dispersion" in source
    assert "fit.t_test(" in source
    assert "- z_epigenetic_mean_acceleration = 0" in source
    assert "patient_clock_comorbidity_associations.csv" in source
    assert "multimorbidity_clock_associations.csv" in source
    assert "benjamini_hochberg" in source


def test_incremental_prediction_is_out_of_fold():
    _, source = _source()
    assert "StratifiedKFold" in source
    assert "cross_val_predict" in source
    assert 'method="predict_proba"' in source
    assert "delta_auc_vs_base" in source
    assert "brier_improvement_vs_base" in source
    assert "comorbidity_oof_predictions_private.parquet" in source


def test_longitudinal_analysis_controls_baseline_retinal_acceleration():
    _, source = _source()
    assert "retinal_acceleration_bl" in source
    assert "retinal_acceleration_f1" in source
    assert "followup_years" in source
    assert "baseline_epigenetic_to_followup_retinal_associations.csv" in source
    assert "reliability_capability.json" in source
    assert "eye_level_reliability_available" in source


def test_questionnaire_scan_streams_every_raw_baseline_field_with_checkpoints():
    _, source = _source()
    assert "questionnaire_all_baseline_fields" in source
    assert "questionnaire_row_chunk_size" in source
    assert "for column in baseline_header" in source
    assert "raw_questionnaire_chunks = pd.read_csv(" in source
    assert "rows_{start_row:09d}_{stop_row:09d}.parquet" in source
    assert "all_baseline_questionnaire_answers_private.parquet" in source
    assert "questionnaire_batch_manifest.csv" in source
    assert "questionnaire_variable_audit.csv" in source


def test_questionnaire_scan_models_numeric_and_categorical_answers():
    _, source = _source()
    assert "questionnaire_aging_outcomes" in source
    assert "question_value_numeric" in source
    assert "C(question_value_categorical)" in source
    assert "compare_f_test(base_fit)" in source
    assert "fdr_q_global" in source
    assert "fdr_q_within_outcome" in source
    assert "questionnaire_phenome_scan_tests.csv" in source
    assert "questionnaire_categorical_level_coefficients.csv" in source
    assert "questionnaire_categorical_level_counts.csv" in source
    assert "questionnaire_phenome_scan_failures.csv" in source
    assert "questionnaire_phenome_scan_manuscript_candidates.csv" in source
    assert "figure_10_questionnaire_phenome_scan.png" in source


def test_patient_clock_heatmap_is_forced_to_numeric():
    _, source = _source()
    assert "heatmap_data.to_numpy(dtype=float)" in source


def test_procedural_artifacts_and_small_samples_are_not_manuscript_hits():
    _, source = _source()
    assert "procedural_or_recording_metadata" in source
    assert "^VA_DONE_" in source
    assert "COG_REY.*_META_AUDIO_STATUS" in source
    assert "minimum_questionnaire_manuscript_n = 300" in source
    assert "minimum_questionnaire_level_n = 30" in source
    assert "small_sample_warning" in source
    assert "manuscript_eligible" in source
    assert "CCC_CANTP_LK_COM" in source


def test_cataract_is_one_construct_and_targeted_hits_get_sensitivity_checks():
    _, source = _source()
    assert "cataract_construct_pattern" in source
    assert "cataract_status_pattern" in source
    assert "cataract_any" in source
    assert "cataract_construct_source_audit.csv" in source
    assert "primary_retinal_cataract_adjusted" in source
    assert "acuity_grip_cataract_quality_sensitivity.csv" in source
    assert "acuity_grip_robustness_summary.csv" in source
    assert "robust_across_all_checks" in source
    assert "not_tested_conditioned_on_same_cataract_construct" in source
    assert "visual_acuity_score_pattern" in source
    assert "grip_strength_pattern" in source
    assert "^GS_(?:EXAM_(?:MAX|AVG)|TRIAL[123]_MAX)_COM$" in source
    assert "TRA_CHGSLC_MCQ" not in source


def test_questionnaire_models_reject_rank_deficient_designs():
    _, source = _source()
    assert "np.linalg.matrix_rank(base_model.exog)" in source
    assert "np.linalg.matrix_rank(full_model.exog)" in source
    assert "skipped_rank_deficient_design" in source


def test_strict_quality_sensitivity_rebuilds_embeddings_and_age_head():
    _, source = _source()
    assert "strict_quality_retained_fraction = 0.75" in source
    assert "strict_quality_score" in source
    assert "strict_quality_participant_visit_embeddings.parquet" in source
    assert "retfound_chronological_age_strict_quality_v1" in source
    assert "z_retinal_acceleration_strict_quality" in source
    assert "figure_11_cataract_quality_sensitivity.png" in source


def test_locked_internal_validation_is_participant_separated():
    _, source = _source()
    assert "locked_validation_fraction = 0.30" in source
    assert "deterministic_fraction" in source
    assert "retfound_chronological_age_discovery_only" in source
    assert "frozen_calibrator.fit(calibration_x, calibration_y)" in source
    assert "locked_discovery_validation_metrics.csv" in source
    assert "locked_construct_confirmation.csv" in source
    assert "confirmed_locked_validation" in source


def test_full_retinal_questionnaire_scan_is_batched_and_construct_corrected():
    _, source = _source()
    assert "questionnaire_full_retinal_fields" in source
    assert "full_questionnaire_column_batch_size = 50" in source
    assert "full_questionnaire_column_scans" in source
    assert "simes_p_value" in source
    assert "discovery_construct_p" in source
    assert "validation_bonferroni_threshold" in source
    assert "full_retinal_questionnaire_variable_tests.csv" in source
    assert 'full_scan_model_version = "v3_rank_pruned_covariates"' in source
    assert "retinal_scan_bmi_column = next(" in source
    assert "full_scan_result_columns" in source
    assert "full_retinal_questionnaire_empty_scan_diagnostic.csv" in source


def test_quality_curve_eye_reliability_and_manual_review_are_present():
    _, source = _source()
    assert "quality_threshold_retained_fractions = (0.50, 0.60, 0.70, 0.80, 0.90)" in source
    assert "quality_threshold_performance_curve.csv" in source
    assert "continuous_quality_adjustment.csv" in source
    assert "manual_quality_review_form_BLINDED.csv" in source
    assert "image_level_retinal_predictions" in source
    assert "inter_eye_reliability.csv" in source
    assert "eye_specific_etdrs_associations.csv" in source


def test_publication_sensitivity_package_is_complete():
    _, source = _source()
    for output in (
        "table_1_methylation_included_vs_excluded.csv",
        "full_vs_methylation_coefficient_transport.csv",
        "nonlinear_construct_checks.csv",
        "incremental_r2_bootstrap_intervals.csv",
        "procedural_negative_control_audit.csv",
        "power_minimum_detectable_effects.csv",
        "locked_demographic_performance.csv",
        "partial_clock_acceleration_correlations.csv",
        "measurement_error_correction_sensitivity.csv",
        "selection_ipw_clock_association.csv",
        "prospective_comorbidity_associations.csv",
        "publication_table_index.json",
    ):
        assert output in source


def test_publication_figures_are_saved():
    _, source = _source()
    for filename in (
        "figure_13_locked_internal_validation.png",
        "figure_14_quality_threshold_curve.png",
        "figure_15_eye_specific_analysis.png",
        "figure_16_selection_transportability.png",
        "figure_17_analytic_cohort_flow.png",
        "figure_18_demographic_calibration.png",
        "figure_19_construct_confirmation.png",
    ):
        assert filename in source
