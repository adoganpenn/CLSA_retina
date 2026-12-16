# ruff: noqa: F821 - this recovery cell intentionally reuses notebook globals
# Cancel the slow Analysis 3 cell without restarting Python, then paste this
# entire file into a new Databricks cell. Completed OOF predictions are reused.


def _recovery_weighted_auc_ap(outcome, prediction, weights):
    order = np.argsort(-prediction, kind="mergesort")
    sorted_prediction = prediction[order]
    sorted_outcome = outcome[order]
    sorted_weights = weights[:, order]
    starts = np.r_[
        0,
        np.flatnonzero(sorted_prediction[1:] != sorted_prediction[:-1]) + 1,
    ]
    positive = np.add.reduceat(
        sorted_weights * sorted_outcome[None, :], starts, axis=1
    )
    negative = np.add.reduceat(
        sorted_weights * (1.0 - sorted_outcome)[None, :], starts, axis=1
    )
    cumulative_positive = np.cumsum(positive, axis=1)
    cumulative_negative = np.cumsum(negative, axis=1)
    total_positive = cumulative_positive[:, -1]
    total_negative = cumulative_negative[:, -1]

    auc_denominator = total_positive * total_negative
    lower_score_negative = total_negative[:, None] - cumulative_negative
    auc = np.divide(
        np.sum(positive * (lower_score_negative + 0.5 * negative), axis=1),
        auc_denominator,
        out=np.full(len(weights), np.nan),
        where=auc_denominator > 0,
    )
    cumulative_total = cumulative_positive + cumulative_negative
    precision = np.divide(
        cumulative_positive,
        cumulative_total,
        out=np.zeros_like(cumulative_positive, dtype=float),
        where=cumulative_total > 0,
    )
    average_precision = np.divide(
        np.sum(positive * precision, axis=1),
        total_positive,
        out=np.full(len(weights), np.nan),
        where=(total_positive > 0) & (total_negative > 0),
    )
    return auc, average_precision


def _recovery_count_metric_values(frame, weights):
    observed = frame["new_disease_count"].to_numpy(float)
    predicted = np.clip(
        frame["predicted_count"].to_numpy(float), 1e-8, None
    )
    sample_size = weights.sum(axis=1).astype(float)
    weighted_observed = weights @ observed
    squared_error = (observed - predicted) ** 2
    sse = weights @ squared_error
    sst = weights @ (observed**2) - weighted_observed**2 / sample_size
    r2 = 1.0 - np.divide(
        sse,
        sst,
        out=np.full(len(weights), np.nan),
        where=sst > 0,
    )
    poisson_log_term = np.zeros_like(observed)
    positive_count = observed > 0
    poisson_log_term[positive_count] = observed[positive_count] * np.log(
        observed[positive_count] / predicted[positive_count]
    )
    poisson_terms = 2.0 * (poisson_log_term - observed + predicted)
    values = {
        "r2": r2,
        "mae": (weights @ np.abs(observed - predicted)) / sample_size,
        "rmse": np.sqrt(sse / sample_size),
        "poisson_deviance": (weights @ poisson_terms) / sample_size,
    }

    binary_prediction = frame["predicted_multimorbidity"].to_numpy(float)
    valid = np.isfinite(binary_prediction)
    if not valid.any():
        for metric in (
            "multimorbidity_auc",
            "multimorbidity_average_precision",
            "multimorbidity_brier",
            "multimorbidity_log_loss",
        ):
            values[metric] = np.full(len(weights), np.nan)
        return values

    binary_outcome = frame.loc[valid, "incident_multimorbidity"].to_numpy(int)
    binary_prediction = np.clip(binary_prediction[valid], 1e-8, 1 - 1e-8)
    binary_weights = weights[:, valid]
    binary_size = binary_weights.sum(axis=1).astype(float)
    binary_positive = binary_weights @ binary_outcome
    binary_has_two_classes = (
        (binary_positive > 0) & (binary_positive < binary_size)
    )
    auc, average_precision = _recovery_weighted_auc_ap(
        binary_outcome,
        binary_prediction,
        binary_weights,
    )
    brier_terms = (binary_outcome - binary_prediction) ** 2
    log_loss_terms = -(
        binary_outcome * np.log(binary_prediction)
        + (1 - binary_outcome) * np.log1p(-binary_prediction)
    )
    values.update(
        {
            "multimorbidity_auc": auc,
            "multimorbidity_average_precision": average_precision,
            "multimorbidity_brier": np.divide(
                binary_weights @ brier_terms,
                binary_size,
                out=np.full(len(weights), np.nan),
                where=binary_has_two_classes,
            ),
            "multimorbidity_log_loss": np.divide(
                binary_weights @ log_loss_terms,
                binary_size,
                out=np.full(len(weights), np.nan),
                where=binary_has_two_classes,
            ),
        }
    )
    return values


def fast_paired_count_bootstrap(predictions, comparisons, repetitions, seed):
    if repetitions < 1:
        raise ValueError("Bootstrap repetitions must be positive.")
    model_frames = {
        model: group.sort_values(["fold", "participant_id"]).reset_index(drop=True)
        for model, group in predictions.groupby("model")
    }
    reference_columns = [
        "participant_id",
        "fold",
        "new_disease_count",
        "incident_multimorbidity",
    ]
    reference = next(iter(model_frames.values()))[reference_columns]
    for model, frame in model_frames.items():
        if not frame[reference_columns].equals(reference):
            raise ValueError(f"Disease prediction rows differ for model {model}.")
    for comparison, (reduced_name, full_name) in comparisons.items():
        missing = {reduced_name, full_name} - set(model_frames)
        if missing:
            raise ValueError(
                f"Comparison {comparison} references missing models: {missing}"
            )

    metrics = (
        "r2",
        "mae",
        "rmse",
        "poisson_deviance",
        "multimorbidity_auc",
        "multimorbidity_average_precision",
        "multimorbidity_brier",
        "multimorbidity_log_loss",
    )
    participant_count = len(reference)
    point_weights = np.ones((1, participant_count), dtype=np.int32)
    point_values = {
        model: {
            metric: float(value[0])
            for metric, value in _recovery_count_metric_values(
                frame, point_weights
            ).items()
        }
        for model, frame in model_frames.items()
    }
    bootstrap_values = {
        model: {
            metric: np.full(repetitions, np.nan)
            for metric in metrics
        }
        for model in model_frames
    }
    rng = np.random.default_rng(seed)
    batch_size = min(25, repetitions)
    progress_step = max(1, repetitions // 10)
    next_progress = progress_step
    for start in range(0, repetitions, batch_size):
        stop = min(start + batch_size, repetitions)
        weights = np.vstack(
            [
                np.bincount(
                    rng.integers(0, participant_count, participant_count),
                    minlength=participant_count,
                )
                for _ in range(stop - start)
            ]
        ).astype(np.int32, copy=False)
        for model, frame in model_frames.items():
            batch_values = _recovery_count_metric_values(frame, weights)
            for metric in metrics:
                bootstrap_values[model][metric][start:stop] = batch_values[metric]
        if stop >= next_progress or stop == repetitions:
            print(f"Fast disease bootstrap {stop:,}/{repetitions:,} complete.")
            while next_progress <= stop:
                next_progress += progress_step

    rows = []
    higher_is_better = {
        "r2",
        "multimorbidity_auc",
        "multimorbidity_average_precision",
    }
    for comparison, (reduced_name, full_name) in comparisons.items():
        for metric in metrics:
            reduced_value = point_values[reduced_name][metric]
            full_value = point_values[full_name][metric]
            if metric in higher_is_better:
                point = full_value - reduced_value
                values = (
                    bootstrap_values[full_name][metric]
                    - bootstrap_values[reduced_name][metric]
                )
            else:
                point = reduced_value - full_value
                values = (
                    bootstrap_values[reduced_name][metric]
                    - bootstrap_values[full_name][metric]
                )
            rows.append(
                {
                    "comparison": comparison,
                    "reduced_model": reduced_name,
                    "full_model": full_name,
                    "metric": metric,
                    "reduced_value": reduced_value,
                    "full_value": full_value,
                    "improvement": point,
                    "ci_low": float(np.nanquantile(values, 0.025)),
                    "ci_high": float(np.nanquantile(values, 0.975)),
                }
            )
    return pd.DataFrame(rows)


for required_name in (
    "disease_prediction",
    "disease_oof_predictions",
    "count_metrics",
    "three_clock",
    "sap_wide",
    "baseline_retinal_features",
    "write_private",
    "write_aggregate",
):
    if required_name not in globals():
        raise RuntimeError(
            f"{required_name} is unavailable. Cancel the original cell without "
            "restarting Python, then run this recovery cell."
        )

recovery_bootstraps = int(globals().get("bootstraps", 2000))
recovery_seed = int(globals().get("random_seed", 20261215))

full_disease_models = {
    "clinical_base": [],
    "base_plus_retinal": ["retinal_acceleration_bl"],
}
if "full_disease_oof" not in globals():
    full_disease_oof = disease_oof_predictions(
        disease_prediction,
        full_disease_models,
        recovery_seed + 500,
    )
full_disease_metrics = count_metrics(full_disease_oof)
full_disease_increments = fast_paired_count_bootstrap(
    full_disease_oof,
    {"retinal_vs_base": ("clinical_base", "base_plus_retinal")},
    recovery_bootstraps,
    recovery_seed + 600,
)
full_disease_metrics["cohort"] = "full longitudinal retinal cohort"
full_disease_increments["cohort"] = "full longitudinal retinal cohort"

dnam_disease_prediction = disease_prediction.merge(
    three_clock[["participant_id", "z_horvath_acceleration"]],
    on="participant_id",
    how="inner",
    validate="one_to_one",
).dropna(subset=["z_horvath_acceleration"])
dnam_disease_models = {
    "clinical_base": [],
    "base_plus_dnam": ["z_horvath_acceleration"],
    "base_plus_retinal": ["retinal_acceleration_bl"],
    "base_plus_both": ["z_horvath_acceleration", "retinal_acceleration_bl"],
}
if "dnam_disease_oof" not in globals():
    dnam_disease_oof = disease_oof_predictions(
        dnam_disease_prediction,
        dnam_disease_models,
        recovery_seed + 700,
    )
dnam_disease_metrics = count_metrics(dnam_disease_oof)
dnam_disease_increments = fast_paired_count_bootstrap(
    dnam_disease_oof,
    {
        "dnam_vs_base": ("clinical_base", "base_plus_dnam"),
        "retinal_vs_base": ("clinical_base", "base_plus_retinal"),
        "both_vs_base": ("clinical_base", "base_plus_both"),
        "retinal_beyond_dnam": ("base_plus_dnam", "base_plus_both"),
        "dnam_beyond_retinal": ("base_plus_retinal", "base_plus_both"),
    },
    recovery_bootstraps,
    recovery_seed + 800,
)
dnam_disease_metrics["cohort"] = "retinal-Horvath subset"
dnam_disease_increments["cohort"] = "retinal-Horvath subset"

multimorbidity_metrics = pd.concat(
    [full_disease_metrics, dnam_disease_metrics], ignore_index=True
)
multimorbidity_increments = pd.concat(
    [full_disease_increments, dnam_disease_increments], ignore_index=True
)
multimorbidity_flow = pd.DataFrame(
    [
        {
            "cohort": "paired BL/F1 questionnaire rows with retinal prediction",
            "participants": len(
                sap_wide.merge(
                    baseline_retinal_features,
                    on="participant_id",
                    how="inner",
                )
            ),
            "multimorbidity_events": np.nan,
        },
        {
            "cohort": "complete nine-disease retinal cohort",
            "participants": len(disease_prediction),
            "multimorbidity_events": int(
                disease_prediction["incident_multimorbidity"].sum()
            ),
        },
        {
            "cohort": "complete nine-disease retinal-Horvath subset",
            "participants": len(dnam_disease_prediction),
            "multimorbidity_events": int(
                dnam_disease_prediction["incident_multimorbidity"].sum()
            ),
        },
    ]
)

paired_count_bootstrap = fast_paired_count_bootstrap
write_private(full_disease_oof, "full_retinal_disease_accumulation_oof_private")
write_private(
    dnam_disease_oof,
    "retinal_horvath_disease_accumulation_oof_private",
)
write_aggregate(multimorbidity_flow, "disease_accumulation_cohort_flow")
write_aggregate(multimorbidity_metrics, "disease_accumulation_metrics")
write_aggregate(
    multimorbidity_increments,
    "disease_accumulation_incremental_metrics",
)

display(multimorbidity_flow)
display(multimorbidity_increments)
print("Analysis 3 recovery and output writes complete.")
