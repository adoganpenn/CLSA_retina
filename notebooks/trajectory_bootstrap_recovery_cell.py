# ruff: noqa: F821 - this recovery cell intentionally reuses notebook globals
# Paste this entire block into a new Databricks cell after cancelling the slow
# trajectory bootstrap. It reuses trajectory_oof and does not refit any model.

def _recovery_admissible_pair_count(time, event):
    order = np.argsort(time, kind="mergesort")
    sorted_time = time[order]
    sorted_event = event[order]
    _, starts, counts = np.unique(
        sorted_time,
        return_index=True,
        return_counts=True,
    )
    participants_later = len(time)
    admissible_pairs = 0
    for start, count in zip(starts, counts):
        stop = start + count
        events_at_time = int(sorted_event[start:stop].sum())
        censored_at_time = int(count - events_at_time)
        participants_later -= int(count)
        admissible_pairs += (
            events_at_time * participants_later
            + events_at_time * censored_at_time
        )
    return int(admissible_pairs)


def fast_paired_survival_bootstrap(
    predictions,
    comparisons,
    repetitions,
    seed,
):
    from lifelines.utils import concordance_index

    if repetitions < 1:
        raise ValueError("Bootstrap repetitions must be positive.")
    keys = ["participant_id", "fold", "followup_years", "event"]
    required = [*keys, "model", "log_risk"]
    missing = sorted(set(required) - set(predictions.columns))
    if missing:
        raise ValueError(f"trajectory_oof is missing columns: {missing}")
    if predictions.duplicated([*keys, "model"]).any():
        raise ValueError("Duplicate participant-fold-model survival predictions.")

    wide = (
        predictions.pivot(index=keys, columns="model", values="log_risk")
        .reset_index()
        .sort_values(["fold", "participant_id"])
        .reset_index(drop=True)
    )
    model_names = sorted(predictions["model"].unique().tolist())
    if wide[model_names].isna().any().any():
        raise ValueError("Prediction rows differ across trajectory models.")
    model_position = {model: index for index, model in enumerate(model_names)}
    for label, (reduced_name, full_name) in comparisons.items():
        missing_models = {reduced_name, full_name} - set(model_names)
        if missing_models:
            raise ValueError(
                f"Comparison {label} references missing models: {missing_models}"
            )

    fold_arrays = []
    for fold, group in wide.groupby("fold", sort=True):
        time = group["followup_years"].to_numpy(float)
        event = group["event"].to_numpy(int)
        risk = group[model_names].to_numpy(float)
        if not (
            np.isfinite(time).all()
            and np.isfinite(event).all()
            and np.isfinite(risk).all()
            and np.isin(event, [0, 1]).all()
        ):
            raise ValueError(f"Fold {fold} contains invalid values.")
        fold_arrays.append((int(fold), time, event, risk))

    def evaluate(sampled_folds):
        numerators = np.zeros(len(model_names), dtype=float)
        total_pairs = 0
        for _, time, event, risk in sampled_folds:
            pairs = _recovery_admissible_pair_count(time, event)
            if pairs == 0:
                continue
            total_pairs += pairs
            for model_index in range(len(model_names)):
                fold_c = float(
                    concordance_index(time, -risk[:, model_index], event)
                )
                numerators[model_index] += fold_c * pairs
        if total_pairs == 0:
            return np.full(len(model_names), np.nan)
        return numerators / total_pairs

    point_values = evaluate(fold_arrays)
    rng = np.random.default_rng(seed)
    bootstrap_values = np.full(
        (repetitions, len(model_names)),
        np.nan,
        dtype=float,
    )
    progress_interval = max(1, repetitions // 10)
    for repetition in range(repetitions):
        sampled_folds = []
        for fold, time, event, risk in fold_arrays:
            indices = rng.integers(0, len(time), len(time))
            sampled_folds.append(
                (fold, time[indices], event[indices], risk[indices, :])
            )
        bootstrap_values[repetition, :] = evaluate(sampled_folds)
        if (repetition + 1) % progress_interval == 0 or repetition == 0:
            print(
                f"Fast survival bootstrap {repetition + 1:,}/"
                f"{repetitions:,} complete."
            )

    metrics = []
    for model in model_names:
        model_index = model_position[model]
        metrics.append(
            {
                "model": model,
                "participants": int(len(wide)),
                "deaths": int(wide["event"].sum()),
                "within_fold_c_index": float(point_values[model_index]),
                "ci_low": float(
                    np.nanquantile(bootstrap_values[:, model_index], 0.025)
                ),
                "ci_high": float(
                    np.nanquantile(bootstrap_values[:, model_index], 0.975)
                ),
            }
        )

    increments = []
    for label, (reduced_name, full_name) in comparisons.items():
        reduced_index = model_position[reduced_name]
        full_index = model_position[full_name]
        differences = (
            bootstrap_values[:, full_index]
            - bootstrap_values[:, reduced_index]
        )
        increments.append(
            {
                "comparison": label,
                "reduced_model": reduced_name,
                "full_model": full_name,
                "delta_c_index": float(
                    point_values[full_index] - point_values[reduced_index]
                ),
                "ci_low": float(np.nanquantile(differences, 0.025)),
                "ci_high": float(np.nanquantile(differences, 0.975)),
            }
        )
    return pd.DataFrame(metrics), pd.DataFrame(increments)


for required_name in (
    "trajectory_oof",
    "trajectory_features_private",
    "trajectory_comparisons",
    "trajectory_flow",
    "calibration_table",
    "write_private",
    "write_aggregate",
):
    if required_name not in globals():
        raise RuntimeError(
            f"{required_name} is unavailable. Cancel the original cell without "
            "restarting Python, then run this recovery cell."
        )

recovery_bootstraps = int(globals().get("bootstraps", 2000))
recovery_seed = int(globals().get("random_seed", 20261215)) + 200
trajectory_metrics, trajectory_increments = fast_paired_survival_bootstrap(
    trajectory_oof,
    trajectory_comparisons,
    recovery_bootstraps,
    recovery_seed,
)
trajectory_calibration = calibration_table(trajectory_oof)
trajectory_metrics["analysis"] = (
    "unexpected_retinal_aging_post_f1_mortality"
)
trajectory_increments["analysis"] = (
    "unexpected_retinal_aging_post_f1_mortality"
)
trajectory_calibration["analysis"] = (
    "unexpected_retinal_aging_post_f1_mortality"
)

write_private(
    trajectory_oof,
    "trajectory_mortality_oof_predictions_private",
)
write_private(
    trajectory_features_private,
    "trajectory_cross_fitted_features_private",
)
write_aggregate(trajectory_flow, "trajectory_mortality_cohort_flow")
write_aggregate(trajectory_metrics, "trajectory_mortality_metrics")
write_aggregate(
    trajectory_increments,
    "trajectory_mortality_incremental_metrics",
)
write_aggregate(
    trajectory_calibration,
    "trajectory_mortality_calibration",
)

display(trajectory_metrics)
display(trajectory_increments)
print("Trajectory bootstrap recovery and output writes complete.")
