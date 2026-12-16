# ruff: noqa: F821 - this recovery cell intentionally reuses notebook globals
# Cancel the slow Analysis 3 cell without restarting Python, then paste this
# entire file into a new Databricks cell. Completed OOF predictions are reused.


for upstream_name in (
    "sap_spark",
    "DISEASES",
    "longitudinal_full",
    "three_clock",
    "outer_folds",
    "minimum_events",
    "normalize_identifier",
    "normalize_sex",
    "coerce_binary",
    "write_private",
    "write_aggregate",
):
    if upstream_name not in globals():
        raise RuntimeError(
            f"Upstream object {upstream_name} is unavailable. Rerun the "
            "notebook only through Analysis 2, then run this recovery cell."
        )


# Reconstruct the canceled Analysis 3 cohort from the preserved upstream state.
print("Recovery stage 1/6: validating questionnaire columns.", flush=True)
sap_available = set(sap_spark.columns)
missing_diseases = sorted(set(DISEASES) - sap_available)
if missing_diseases:
    raise ValueError(
        "SAP participant-visit table is missing prespecified diseases: "
        + str(missing_diseases)
    )

sap_prediction_columns = [
    "participant_id",
    "visit",
    "age_at_fundus_years",
    "sex_at_birth",
    *DISEASES,
]
if "smoking_status" in sap_available:
    sap_prediction_columns.append("smoking_status")
print(
    "Recovery stage 2/6: consolidating BL/F1 rows in Spark before transfer.",
    flush=True,
)
from pyspark.sql import functions as spark_functions

sap_prediction_spark = (
    sap_spark.filter("upper(visit) in ('BL', 'F1', 'FUP1')")
    .select(*sap_prediction_columns)
    .withColumn(
        "visit",
        spark_functions.when(
            spark_functions.upper(spark_functions.col("visit")) == "FUP1",
            spark_functions.lit("F1"),
        ).otherwise(spark_functions.upper(spark_functions.col("visit"))),
    )
)
sap_value_columns = [
    column
    for column in sap_prediction_columns
    if column not in {"participant_id", "visit"}
]
sap_prediction = (
    sap_prediction_spark.groupBy("participant_id", "visit")
    .agg(
        *[
            spark_functions.first(column, ignorenulls=True).alias(column)
            for column in sap_value_columns
        ]
    )
    .toPandas()
)
print(
    "Recovery: transferred "
    f"{len(sap_prediction):,} consolidated participant-visit rows.",
    flush=True,
)
sap_prediction["participant_id"] = normalize_identifier(
    sap_prediction["participant_id"]
)
sap_prediction["visit"] = sap_prediction["visit"].astype("string")
print("Recovery stage 3/6: constructing the paired-visit cohort.", flush=True)
sap_bl = sap_prediction.loc[sap_prediction["visit"].eq("BL")].drop(
    columns="visit"
)
sap_f1 = sap_prediction.loc[sap_prediction["visit"].eq("F1")].drop(
    columns="visit"
)
sap_wide = sap_bl.merge(
    sap_f1,
    on="participant_id",
    how="inner",
    validate="one_to_one",
    suffixes=("_bl", "_f1"),
)
sap_wide["chronological_age_bl"] = pd.to_numeric(
    sap_wide["age_at_fundus_years_bl"], errors="coerce"
)
sap_wide["chronological_age_f1"] = pd.to_numeric(
    sap_wide["age_at_fundus_years_f1"], errors="coerce"
)
sap_wide["followup_interval_years"] = (
    sap_wide["chronological_age_f1"] - sap_wide["chronological_age_bl"]
)
sap_wide["sex_female"] = normalize_sex(sap_wide["sex_at_birth_bl"])
if "smoking_status_bl" not in sap_wide.columns:
    sap_wide["smoking_status_bl"] = "Unavailable"

complete_status_columns = []
new_disease_columns = []
for disease in DISEASES:
    baseline_column = f"{disease}_bl_binary"
    followup_column = f"{disease}_f1_binary"
    new_column = f"incident_{disease}"
    sap_wide[baseline_column] = coerce_binary(sap_wide[f"{disease}_bl"])
    sap_wide[followup_column] = coerce_binary(sap_wide[f"{disease}_f1"])
    sap_wide[new_column] = np.where(
        sap_wide[baseline_column].notna()
        & sap_wide[followup_column].notna(),
        (
            (sap_wide[baseline_column] == 0)
            & (sap_wide[followup_column] == 1)
        ).astype(float),
        np.nan,
    )
    complete_status_columns.extend([baseline_column, followup_column])
    new_disease_columns.append(new_column)

sap_wide["complete_disease_pairs"] = (
    sap_wide[complete_status_columns].notna().sum(axis=1) // 2
)
sap_wide["baseline_disease_burden"] = sap_wide[
    [f"{disease}_bl_binary" for disease in DISEASES]
].sum(axis=1, min_count=len(DISEASES))
sap_wide["at_risk_disease_count"] = (
    len(DISEASES) - sap_wide["baseline_disease_burden"]
)
sap_wide["new_disease_count"] = sap_wide[new_disease_columns].sum(
    axis=1, min_count=len(DISEASES)
)
sap_wide["incident_multimorbidity"] = np.where(
    sap_wide["new_disease_count"].notna(),
    (sap_wide["new_disease_count"] >= 2).astype(float),
    np.nan,
)

baseline_retinal_features = longitudinal_full[
    ["participant_id", "retinal_acceleration_bl"]
].drop_duplicates("participant_id")
disease_prediction = sap_wide.merge(
    baseline_retinal_features,
    on="participant_id",
    how="inner",
    validate="one_to_one",
)
disease_prediction = disease_prediction.loc[
    disease_prediction["complete_disease_pairs"].eq(len(DISEASES))
    & disease_prediction["followup_interval_years"].between(0.25, 15)
].dropna(
    subset=[
        "new_disease_count",
        "baseline_disease_burden",
        "chronological_age_bl",
        "sex_female",
        "retinal_acceleration_bl",
    ]
).reset_index(drop=True)
print(
    "Recovery stage 4/6: constructed full longitudinal cohort with "
    f"{len(disease_prediction):,} participants.",
    flush=True,
)


def count_preprocessor(numeric_columns, categorical_columns):
    return ColumnTransformer(
        [
            (
                "numeric",
                make_pipeline(
                    SimpleImputer(strategy="median"),
                    StandardScaler(),
                ),
                numeric_columns,
            ),
            (
                "categorical",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(
                        handle_unknown="ignore",
                        drop="first",
                        sparse_output=False,
                    ),
                ),
                categorical_columns,
            ),
        ],
        sparse_threshold=0.0,
    )


def disease_oof_predictions(frame, models, seed):
    base_numeric = [
        "chronological_age_bl",
        "followup_interval_years",
        "baseline_disease_burden",
        "at_risk_disease_count",
        "sex_female",
    ]
    categorical = ["smoking_status_bl"]
    splitter = KFold(
        n_splits=min(outer_folds, len(frame)),
        shuffle=True,
        random_state=seed,
    )
    rows = []
    for fold, (train_index, test_index) in enumerate(
        splitter.split(frame), start=1
    ):
        print(
            f"Disease prediction outer fold {fold}/{splitter.n_splits} starting.",
            flush=True,
        )
        train = frame.iloc[train_index].copy()
        test = frame.iloc[test_index].copy()
        for model_name, extra_numeric in models.items():
            numeric = [*base_numeric, *extra_numeric]
            poisson = make_pipeline(
                count_preprocessor(numeric, categorical),
                PoissonRegressor(alpha=0.1, max_iter=2000),
            )
            poisson.fit(
                train[numeric + categorical], train["new_disease_count"]
            )
            predicted_count = np.clip(
                poisson.predict(test[numeric + categorical]), 1e-8, None
            )
            output = test[
                [
                    "participant_id",
                    "new_disease_count",
                    "incident_multimorbidity",
                ]
            ].copy()
            output["predicted_count"] = predicted_count
            output["model"] = model_name
            output["fold"] = fold

            if (
                train["incident_multimorbidity"].sum() >= minimum_events
                and train["incident_multimorbidity"].nunique() == 2
            ):
                classifier = make_pipeline(
                    count_preprocessor(numeric, categorical),
                    LogisticRegression(C=1.0, penalty="l2", max_iter=2000),
                )
                classifier.fit(
                    train[numeric + categorical],
                    train["incident_multimorbidity"].astype(int),
                )
                output["predicted_multimorbidity"] = (
                    classifier.predict_proba(test[numeric + categorical])[:, 1]
                )
            else:
                output["predicted_multimorbidity"] = np.nan
            rows.append(output)
        print(
            f"Disease prediction outer fold {fold}/{splitter.n_splits} complete.",
            flush=True,
        )
    return pd.concat(rows, ignore_index=True)


def count_metrics(predictions):
    rows = []
    for model, group in predictions.groupby("model"):
        observed = group["new_disease_count"].to_numpy(float)
        predicted = np.clip(
            group["predicted_count"].to_numpy(float), 1e-8, None
        )
        rows.extend(
            [
                {
                    "model": model,
                    "metric": "r2",
                    "value": r2_score(observed, predicted),
                },
                {
                    "model": model,
                    "metric": "mae",
                    "value": mean_absolute_error(observed, predicted),
                },
                {
                    "model": model,
                    "metric": "rmse",
                    "value": math.sqrt(mean_squared_error(observed, predicted)),
                },
                {
                    "model": model,
                    "metric": "poisson_deviance",
                    "value": mean_poisson_deviance(observed, predicted),
                },
            ]
        )
        binary = group.dropna(subset=["predicted_multimorbidity"])
        if binary["incident_multimorbidity"].nunique() == 2:
            y = binary["incident_multimorbidity"].astype(int).to_numpy()
            p = np.clip(
                binary["predicted_multimorbidity"].to_numpy(float),
                1e-8,
                1 - 1e-8,
            )
            rows.extend(
                [
                    {
                        "model": model,
                        "metric": "multimorbidity_auc",
                        "value": roc_auc_score(y, p),
                    },
                    {
                        "model": model,
                        "metric": "multimorbidity_average_precision",
                        "value": average_precision_score(y, p),
                    },
                    {
                        "model": model,
                        "metric": "multimorbidity_brier",
                        "value": brier_score_loss(y, p),
                    },
                    {
                        "model": model,
                        "metric": "multimorbidity_log_loss",
                        "value": log_loss(y, p),
                    },
                ]
            )
    metrics = pd.DataFrame(rows)
    counts = predictions.groupby("model").size()
    metrics["participants"] = metrics["model"].map(counts)
    metrics["multimorbidity_events"] = metrics["model"].map(
        predictions.groupby("model")["incident_multimorbidity"]
        .sum()
        .astype(int)
    )
    return metrics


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
print("Recovery stage 5/6: fitting full-cohort models.", flush=True)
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
print(
    "Recovery stage 6/6: fitting DNAm-subset models and writing outputs.",
    flush=True,
)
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
