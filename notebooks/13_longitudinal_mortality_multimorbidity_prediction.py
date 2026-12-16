# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # ruff: noqa: F821 - spark, dbutils, and display are Databricks notebook globals
# MAGIC %md
# MAGIC # 13 - Longitudinal retinal aging, multimodal mortality, and disease accumulation
# MAGIC
# MAGIC This notebook implements three prespecified prediction analyses:
# MAGIC
# MAGIC 1. **Unexpected retinal-aging trajectory -> post-F1 mortality.** The F1
# MAGIC    visit is the landmark. A trajectory model predicts F1 retinal
# MAGIC    acceleration from baseline information; its cross-fitted residual is
# MAGIC    the unexpected retinal-aging feature.
# MAGIC 2. **Full-cohort retinal mortality score -> incremental DNAm value.** A
# MAGIC    RETFound mortality score is trained in the large retinal cohort. A
# MAGIC    nested stacking design then compares clinical, Horvath, retinal-score,
# MAGIC    and combined models in the common retinal-DNAm subset.
# MAGIC 3. **Incident multimorbidity / disease accumulation.** Baseline-only
# MAGIC    models predict the number of new conditions at F1 and, secondarily,
# MAGIC    two or more new conditions.
# MAGIC
# MAGIC All preprocessing and learned feature construction occur inside the
# MAGIC applicable training fold. Participant-level predictions are written only
# MAGIC to the governed private output directory. Aggregate results are written
# MAGIC separately. These are internally validated prognostic analyses, not
# MAGIC causal or clinical-deployment models.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Environment
# MAGIC
# MAGIC On a fresh Databricks cluster run once, then restart Python:
# MAGIC
# MAGIC ```python
# MAGIC %pip install -r /Workspace/Users/ad0038@pennmedicine.upenn.edu/CLSA/CLSA_retina/requirements-longitudinal-prediction.txt
# MAGIC dbutils.library.restartPython()
# MAGIC ```

# COMMAND ----------

# MAGIC %pip install -r /Workspace/Users/ad0038@pennmedicine.upenn.edu/CLSA/CLSA_retina/requirements-longitudinal-prediction.txt
# MAGIC dbutils.library.restartPython()
# MAGIC from __future__ import annotations
# MAGIC
# MAGIC import json
# MAGIC import math
# MAGIC from pathlib import Path, PurePosixPath
# MAGIC import platform
# MAGIC import warnings
# MAGIC import zipfile
# MAGIC
# MAGIC from lifelines import CoxPHFitter, KaplanMeierFitter
# MAGIC import matplotlib.pyplot as plt
# MAGIC import numpy as np
# MAGIC import pandas as pd
# MAGIC from sklearn.compose import ColumnTransformer
# MAGIC from sklearn.decomposition import PCA
# MAGIC from sklearn.impute import SimpleImputer
# MAGIC from sklearn.linear_model import LogisticRegression, PoissonRegressor, Ridge
# MAGIC from sklearn.metrics import (
# MAGIC     average_precision_score,
# MAGIC     brier_score_loss,
# MAGIC     log_loss,
# MAGIC     mean_absolute_error,
# MAGIC     mean_poisson_deviance,
# MAGIC     mean_squared_error,
# MAGIC     r2_score,
# MAGIC     roc_auc_score,
# MAGIC )
# MAGIC from sklearn.model_selection import KFold, StratifiedKFold
# MAGIC from sklearn.pipeline import make_pipeline
# MAGIC from sklearn.preprocessing import OneHotEncoder, StandardScaler
# MAGIC

# COMMAND ----------

# Reproducible configuration. Defaults match the established CLSA volume layout.
from pathlib import Path, PurePosixPath

repo_root = Path("/Workspace/Users/ad0038@pennmedicine.upenn.edu/CLSA/CLSA_retina")
dataset_root = Path("/Volumes/ophthalmology_analytics/dev_optic/clsa_dataset")
derived_root = dataset_root / "derived" / "clsa_retinal_aging"
fairness_root = derived_root / "Age_Glaucoma" / "16_algorithm_fairness"
epigenetics_root = fairness_root / "08_epigenetics"
private_source_default = epigenetics_root / "01_private"

participant_embedding_path_default = (
    fairness_root / "01_private" / "participant_visit_embeddings.parquet"
)
participant_visit_path_default = (
    private_source_default / "participant_visit_covariates_private.parquet"
)
longitudinal_path_default = (
    private_source_default / "retinal_longitudinal_repeatability_private.parquet"
)
three_clock_path_default = (
    private_source_default / "patient_three_clock_phenotypes_private.parquet"
)
sap_path_default = derived_root / "sap_questionnaire_visit"
mortality_archive_default = dataset_root / "2209017_UOttawa_EFreeman_Mortality_DRU_Aug2025.zip"
mortality_member_default = (
    "2209017_UOttawa_EFreeman_Mortality_DRU_Aug2025/"
    "2209017_UOttawa_EFreeman_ParticipantStatus_CoP_v4_May2025.csv"
)
output_root_default = derived_root / "longitudinal_multimodal_prediction"


def widget(name: str, default: str, label: str) -> str:
    try:
        dbutils.widgets.text(name, default, label)
        return dbutils.widgets.get(name).strip()
    except Exception:
        return default


private_source = Path(widget("private_source", str(private_source_default), "Private epigenetics output directory"))
participant_embedding_path = Path(widget("participant_embedding_path", str(participant_embedding_path_default), "Participant-visit embedding parquet"))
sap_path = Path(widget("sap_path", str(sap_path_default), "SAP questionnaire Delta table"))
mortality_archive_path = Path(widget("mortality_archive_path", str(mortality_archive_default), "Mortality release ZIP"))
mortality_member_path = widget("mortality_member_path", mortality_member_default, "Mortality member path")
output_root = Path(widget("output_root", str(output_root_default), "Governed output directory"))

outer_folds = int(widget("outer_folds", "5", "Outer folds"))
inner_folds = int(widget("inner_folds", "3", "Inner folds"))
bootstraps = int(widget("bootstraps", "2000", "Paired bootstrap repetitions"))
random_seed = int(widget("random_seed", "20261215", "Random seed"))
stage1_pca_components = int(widget("stage1_pca_components", "32", "RETFound PCA components"))
stage1_ridge_penalizer = float(widget("stage1_ridge_penalizer", "0.1", "RETFound Cox ridge penalty"))
primary_dnam = widget("primary_dnam", "horvath", "Primary DNAm clock").lower()
minimum_events = int(widget("minimum_events", "30", "Minimum events"))

if primary_dnam != "horvath":
    raise ValueError(
        "The primary analysis is prespecified as Horvath. Do not choose a clock "
        "after viewing outcomes; create an explicitly labeled sensitivity run instead."
    )
if outer_folds < 3 or inner_folds < 2:
    raise ValueError("Use at least 3 outer folds and 2 inner folds.")
if bootstraps < 200:
    warnings.warn("Use at least 2,000 bootstrap repetitions for reporting.")
if minimum_events < 20:
    raise ValueError("minimum_events must be at least 20.")

participant_visit_path = private_source / participant_visit_path_default.name
longitudinal_path = private_source / longitudinal_path_default.name
three_clock_path = private_source / three_clock_path_default.name

private_output = output_root / "01_private"
table_output = output_root / "02_tables"
figure_output = output_root / "03_figures"
extract_output = output_root / "04_restricted_extract"
for directory in (private_output, table_output, figure_output, extract_output):
    directory.mkdir(parents=True, exist_ok=True)

EVALUATION_HORIZONS = (5.0, 10.0)
DISEASES = (
    "diabetes",
    "hypertension",
    "heart_disease",
    "stroke",
    "arthritis_any",
    "osteoporosis",
    "asthma_or_copd",
    "cancer",
    "low_back_pain",
)


# COMMAND ----------

# MAGIC %md
# MAGIC ## Shared validation and I/O helpers

# COMMAND ----------

import pandas as pd
import numpy as np
def require_columns(frame, columns: list[str] | tuple[str, ...], label: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def normalize_identifier(series: pd.Series) -> pd.Series:
    values = series.astype("string").str.strip()
    return values.where(values.str.fullmatch(r"\d{7}", na=False))


def parse_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(
        series.astype("string").str.strip().replace("", pd.NA),
        errors="coerce",
        format="mixed",
    )


def normalize_death(series: pd.Series) -> pd.Series:
    values = series.astype("string").str.strip().str.lower()
    missing = values.isna() | values.isin({"", "<na>", "nan", "-8", "-9"})
    yes = values.isin({"1", "yes", "y", "true", "dead", "deceased"})
    no = values.isin({"0", "2", "no", "n", "false", "alive", "living"})
    unknown = ~(missing | yes | no)
    if unknown.any():
        raise ValueError(
            "Unrecognized death encoding: "
            + str(values.loc[unknown].value_counts().head(20).to_dict())
        )
    result = pd.Series(pd.NA, index=series.index, dtype="Int64")
    result.loc[yes] = 1
    result.loc[no] = 0
    return result


def normalize_sex(series: pd.Series) -> pd.Series:
    values = series.astype("string").str.strip().str.lower()
    result = pd.Series(np.nan, index=series.index, dtype=float)
    result.loc[values.isin({"1", "m", "male", "man", "men"})] = 0.0
    result.loc[values.isin({"2", "f", "female", "woman", "women"})] = 1.0
    return result


def coerce_binary(series: pd.Series) -> pd.Series:
    values = series.astype("string").str.strip().str.upper()
    result = pd.Series(np.nan, index=series.index, dtype=float)
    result.loc[values.isin({"1", "Y", "YES", "TRUE", "T"})] = 1.0
    result.loc[values.isin({"0", "2", "N", "NO", "FALSE", "F"})] = 0.0
    numeric = pd.to_numeric(series, errors="coerce")
    result.loc[numeric.eq(1)] = 1.0
    result.loc[numeric.eq(0) | numeric.eq(2)] = 0.0
    return result


def stable_first(series: pd.Series):
    observed = series.dropna()
    return observed.iloc[0] if len(observed) else np.nan


def write_aggregate(frame: pd.DataFrame, stem: str) -> None:
    path = table_output / f"{stem}.csv"
    frame.to_csv(path, index=False)
    print("Wrote:", path)


def write_private(frame: pd.DataFrame, stem: str) -> None:
    path = private_output / f"{stem}.parquet"
    frame.to_parquet(path, index=False)
    print("Wrote governed private output:", path)


def first_existing(columns: list[str], candidates: tuple[str, ...]) -> str:
    for candidate in candidates:
        if candidate in columns:
            return candidate
    raise ValueError(f"None of these columns exists: {candidates}")


def extract_exact_member(archive_path: Path, member_path: str) -> Path:
    if not archive_path.is_file():
        raise FileNotFoundError(f"Mortality release not found: {archive_path}")
    destination = extract_output / PurePosixPath(member_path).name
    with zipfile.ZipFile(archive_path) as archive:
        info = archive.getinfo(member_path)
        if info.flag_bits & 0x1:
            raise RuntimeError("Participant-status CSV is unexpectedly encrypted.")
        if destination.exists() and destination.stat().st_size == info.file_size:
            return destination
        temporary = destination.with_suffix(destination.suffix + ".partial")
        if temporary.exists():
            temporary.unlink()
        with archive.open(info) as source, temporary.open("wb") as target:
            while True:
                block = source.read(1024 * 1024)
                if not block:
                    break
                target.write(block)
        if temporary.stat().st_size != info.file_size:
            raise IOError("Mortality CSV extraction size check failed.")
        temporary.replace(destination)
    return destination


def load_mortality_status() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    csv_path = extract_exact_member(mortality_archive_path, mortality_member_path)
    raw = pd.read_csv(csv_path, dtype="string", low_memory=False)
    require_columns(raw, ["entity_id", "death", "date_death"], "Mortality release")
    censor_column = first_existing(
        raw.columns.tolist(),
        ("clsa_status_last_known_date", "clsa_status_date", "clsa_last_known"),
    )
    baseline_column = first_existing(raw.columns.tolist(), ("clsa_baseline_date",))
    f1_column = next(
        (column for column in ("clsa_fup1_date", "clsa_followup1_date") if column in raw.columns),
        None,
    )
    core = pd.DataFrame(
        {
            "participant_id": normalize_identifier(raw["entity_id"]),
            "death_event": normalize_death(raw["death"]),
            "death_date": parse_date(raw["date_death"]),
            "censor_date": parse_date(raw[censor_column]),
            "baseline_date": parse_date(raw[baseline_column]),
            "f1_date": parse_date(raw[f1_column]) if f1_column else pd.NaT,
        }
    ).dropna(subset=["participant_id"])
    core = core.drop_duplicates("participant_id", keep="last")
    qc = pd.DataFrame(
        {
            "metric": [
                "release rows",
                "valid unique participant IDs",
                "deaths flagged",
                "deaths with date",
                "alive with censor date",
                "unknown vital status",
            ],
            "n": [
                len(raw),
                core["participant_id"].nunique(),
                int(core["death_event"].eq(1).sum()),
                int((core["death_event"].eq(1) & core["death_date"].notna()).sum()),
                int((core["death_event"].eq(0) & core["censor_date"].notna()).sum()),
                int(core["death_event"].isna().sum()),
            ],
        }
    )
    return core, qc, censor_column


def attach_survival(
    predictors: pd.DataFrame,
    index_dates: pd.DataFrame,
    cohort_label: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    require_columns(index_dates, ["participant_id", "index_date"], "Index dates")
    frame = predictors.merge(index_dates, on="participant_id", how="inner")
    frame = frame.merge(mortality_status, on="participant_id", how="inner")
    frame["index_date"] = parse_date(frame["index_date"])
    frame["event"] = frame["death_event"].astype("Int64")
    frame["end_date"] = frame["censor_date"]
    frame.loc[frame["event"].eq(1), "end_date"] = frame.loc[
        frame["event"].eq(1), "death_date"
    ]
    frame["followup_years"] = (
        (frame["end_date"] - frame["index_date"]).dt.total_seconds()
        / (365.25 * 24 * 60 * 60)
    )
    valid = (
        frame["event"].notna()
        & frame["index_date"].notna()
        & frame["end_date"].notna()
        & frame["followup_years"].gt(0)
    )
    flow = pd.DataFrame(
        {
            "cohort": cohort_label,
            "stage": [
                "predictor records",
                "matched index date and mortality status",
                "known vital status",
                "known index date",
                "known death/censor date",
                "positive prospective follow-up",
                "final analytic cohort",
            ],
            "n": [
                len(predictors),
                len(frame),
                int(frame["event"].notna().sum()),
                int(frame["index_date"].notna().sum()),
                int(frame["end_date"].notna().sum()),
                int(frame["followup_years"].gt(0).sum()),
                int(valid.sum()),
            ],
        }
    )
    analytic = frame.loc[valid].copy()
    analytic["event"] = analytic["event"].astype(int)
    analytic = analytic.drop(
        columns=[
            "index_date",
            "death_event",
            "death_date",
            "censor_date",
            "baseline_date",
            "f1_date",
            "end_date",
        ],
        errors="ignore",
    )
    return analytic.reset_index(drop=True), flow


def choose_n_splits(events: pd.Series, requested: int) -> int:
    events = pd.Series(events).astype(int)
    usable = min(requested, int(events.sum()), int((events == 0).sum()))
    if usable < 3:
        raise ValueError("Fewer than three event-stratified folds are possible.")
    return usable


def standardize_from_train(train: pd.Series, test: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    train = pd.to_numeric(train, errors="coerce")
    test = pd.to_numeric(test, errors="coerce")
    median = float(train.median())
    train = train.fillna(median)
    test = test.fillna(median)
    mean = float(train.mean())
    sd = float(train.std(ddof=0)) or 1.0
    return ((train - mean) / sd).to_numpy(float), ((test - mean) / sd).to_numpy(float)


def clinical_matrix(
    train: pd.DataFrame,
    test: pd.DataFrame,
    age_column: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    age_train, age_test = standardize_from_train(train[age_column], test[age_column])
    sex_train = pd.to_numeric(train["sex_female"], errors="coerce")
    sex_test = pd.to_numeric(test["sex_female"], errors="coerce")
    sex_median = float(sex_train.median()) if sex_train.notna().any() else 0.0
    sex_train = sex_train.fillna(sex_median).to_numpy(float)
    sex_test = sex_test.fillna(sex_median).to_numpy(float)
    return (
        np.column_stack([age_train, age_train**2, sex_train]),
        np.column_stack([age_test, age_test**2, sex_test]),
        ["age_z", "age_z_squared", "sex_female"],
    )


def add_scalar(
    x_train: np.ndarray,
    x_test: np.ndarray,
    names: list[str],
    train: pd.DataFrame,
    test: pd.DataFrame,
    column: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    z_train, z_test = standardize_from_train(train[column], test[column])
    return (
        np.column_stack([x_train, z_train]),
        np.column_stack([x_test, z_test]),
        [*names, f"{column}_z"],
    )


def fit_cox_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    x_train: np.ndarray,
    x_test: np.ndarray,
    names: list[str],
    penalizer: float = 0.01,
) -> tuple[np.ndarray, dict[float, np.ndarray]]:
    train_design = pd.DataFrame(x_train, columns=names, index=train.index)
    test_design = pd.DataFrame(x_test, columns=names, index=test.index)
    train_design["followup_years"] = train["followup_years"].astype(float)
    train_design["event"] = train["event"].astype(int)
    model = CoxPHFitter(penalizer=float(penalizer))
    model.fit(train_design, duration_col="followup_years", event_col="event", show_progress=False)
    risk = model.predict_log_partial_hazard(test_design).to_numpy(float)
    survival = {}
    for horizon in EVALUATION_HORIZONS:
        survival[horizon] = model.predict_survival_function(
            test_design, times=[horizon]
        ).iloc[0].to_numpy(float)
    return risk, survival


def prediction_rows(
    test: pd.DataFrame,
    risk: np.ndarray,
    survival: dict[float, np.ndarray],
    model: str,
    fold: int,
    analysis: str,
) -> pd.DataFrame:
    output = test[["participant_id", "followup_years", "event"]].reset_index(drop=True)
    output["log_risk"] = np.asarray(risk, dtype=float)
    output["model"] = model
    output["fold"] = int(fold)
    output["analysis"] = analysis
    for horizon, values in survival.items():
        output[f"predicted_survival_{horizon:g}y"] = values
    return output


def _admissible_pair_count(time: np.ndarray, event: np.ndarray) -> int:
    """Count Harrell-admissible pairs without constructing pair arrays."""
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


def comparable_pair_counts(frame: pd.DataFrame, risk_column: str = "log_risk") -> tuple[float, int]:
    """Return concordant-pair numerator and admissible pairs in O(n log n).

    Higher ``risk_column`` values mean higher mortality risk. Lifelines expects
    higher predicted scores to mean longer survival, so the risk is negated.
    """
    from lifelines.utils import concordance_index

    time = frame["followup_years"].to_numpy(float)
    event = frame["event"].to_numpy(int)
    risk = frame[risk_column].to_numpy(float)
    if not (
        np.isfinite(time).all()
        and np.isfinite(event).all()
        and np.isfinite(risk).all()
        and np.isin(event, [0, 1]).all()
    ):
        raise ValueError("Invalid time, event, or risk values for concordance.")

    admissible_pairs = _admissible_pair_count(time, event)
    if admissible_pairs == 0:
        return np.nan, 0
    c_index = float(concordance_index(time, -risk, event))
    return c_index * admissible_pairs, int(admissible_pairs)


def within_fold_c_index(frame: pd.DataFrame, risk_column: str = "log_risk") -> float:
    numerator = 0.0
    denominator = 0
    for _, fold_data in frame.groupby("fold"):
        value, pairs = comparable_pair_counts(fold_data, risk_column)
        if pairs:
            numerator += value
            denominator += pairs
    return numerator / denominator if denominator else np.nan


def paired_survival_bootstrap(
    predictions: pd.DataFrame,
    comparisons: dict[str, tuple[str, str]],
    repetitions: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired fold-stratified bootstrap with one shared resample per repetition.

    The earlier implementation recomputed explicit O(n^2) participant-pair
    arrays independently for every model and comparison. This implementation
    uses lifelines' O(n log n) concordance algorithm and derives every model CI
    and paired contrast from the same bootstrap matrix.
    """
    from lifelines.utils import concordance_index

    if repetitions < 1:
        raise ValueError("Bootstrap repetitions must be positive.")
    keys = ["participant_id", "fold", "followup_years", "event"]
    required = [*keys, "model", "log_risk"]
    require_columns(predictions, required, "Survival predictions")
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
        raise ValueError("Survival prediction rows differ across models.")
    model_position = {model: index for index, model in enumerate(model_names)}
    for label, (reduced_name, full_name) in comparisons.items():
        missing = {reduced_name, full_name} - set(model_names)
        if missing:
            raise ValueError(f"Comparison {label} references missing models: {missing}")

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
            raise ValueError(f"Fold {fold} contains invalid survival predictions.")
        fold_arrays.append((int(fold), time, event, risk))

    def evaluate(sampled_folds) -> np.ndarray:
        numerators = np.zeros(len(model_names), dtype=float)
        total_pairs = 0
        for _, time, event, risk in sampled_folds:
            pairs = _admissible_pair_count(time, event)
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
    bootstrap_values = np.full((repetitions, len(model_names)), np.nan, dtype=float)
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
                f"Survival bootstrap {repetition + 1:,}/{repetitions:,} complete."
            )

    metrics = []
    participants = int(len(wide))
    deaths = int(wide["event"].sum())
    for model in model_names:
        model_index = model_position[model]
        metrics.append(
            {
                "model": model,
                "participants": participants,
                "deaths": deaths,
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
        values = (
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
                "ci_low": float(np.nanquantile(values, 0.025)),
                "ci_high": float(np.nanquantile(values, 0.975)),
            }
        )
    return pd.DataFrame(metrics), pd.DataFrame(increments)


def calibration_table(predictions: pd.DataFrame, bins: int = 5) -> pd.DataFrame:
    rows = []
    for model, group in predictions.groupby("model"):
        for horizon in EVALUATION_HORIZONS:
            survival_column = f"predicted_survival_{horizon:g}y"
            usable = group.dropna(subset=[survival_column]).copy()
            if usable.empty:
                continue
            usable["predicted_risk"] = 1 - usable[survival_column]
            usable["risk_bin"] = pd.qcut(
                usable["predicted_risk"],
                q=min(bins, usable["predicted_risk"].nunique()),
                labels=False,
                duplicates="drop",
            )
            for risk_bin, subset in usable.groupby("risk_bin"):
                km = KaplanMeierFitter().fit(subset["followup_years"], subset["event"])
                rows.append(
                    {
                        "model": model,
                        "horizon_years": horizon,
                        "risk_bin": int(risk_bin),
                        "n": len(subset),
                        "deaths": int(subset["event"].sum()),
                        "mean_predicted_risk": float(subset["predicted_risk"].mean()),
                        "observed_km_risk": float(1 - km.predict(horizon)),
                    }
                )
    return pd.DataFrame(rows)


# COMMAND ----------

# Load and validate mortality release once.
import zipfile
mortality_status, mortality_qc, censor_date_column = load_mortality_status()
write_aggregate(mortality_qc, "mortality_release_qc")
print("Confirmed all-cause mortality release:", mortality_archive_path)
print("Censor-date field:", censor_date_column)


# COMMAND ----------

# MAGIC %md
# MAGIC ## Analysis 1 - Unexpected retinal-aging trajectory and post-F1 mortality
# MAGIC
# MAGIC The outcome clock starts at F1. Deaths before or on F1 therefore cannot
# MAGIC enter the analytic cohort. The trajectory feature is not the raw annualized
# MAGIC difference. Within each mortality outer fold, inner-fold models predict F1
# MAGIC retinal acceleration from baseline acceleration, age, follow-up interval,
# MAGIC sex, and image counts. The held-out residual is the unexpected trajectory.

# COMMAND ----------

for path, label in (
    (longitudinal_path, "longitudinal retinal predictions"),
    (participant_visit_path, "participant-visit covariates"),
):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")

longitudinal_full = pd.read_parquet(longitudinal_path)
longitudinal_full.attrs = {}
require_columns(
    longitudinal_full,
    [
        "participant_id",
        "chronological_age_bl",
        "chronological_age_f1",
        "retinal_acceleration_bl",
        "retinal_acceleration_f1",
        "followup_years",
    ],
    "Longitudinal retinal table",
)
longitudinal_full["participant_id"] = normalize_identifier(longitudinal_full["participant_id"])
longitudinal_full = longitudinal_full.dropna(subset=["participant_id"]).drop_duplicates("participant_id")

visit_covariates = pd.read_parquet(participant_visit_path)
visit_covariates.attrs = {}
require_columns(
    visit_covariates,
    ["participant_id", "visit", "n_embedded_images"],
    "Participant-visit covariates",
)
visit_covariates["participant_id"] = normalize_identifier(visit_covariates["participant_id"])
visit_covariates["visit"] = visit_covariates["visit"].astype("string").str.upper().replace("FUP1", "F1")
if "sex_labeled" in visit_covariates.columns:
    visit_covariates["sex_female"] = normalize_sex(visit_covariates["sex_labeled"])
elif "sex_at_birth" in visit_covariates.columns:
    visit_covariates["sex_female"] = normalize_sex(visit_covariates["sex_at_birth"])
else:
    visit_covariates["sex_female"] = np.nan

visit_rollup = (
    visit_covariates.groupby(["participant_id", "visit"], as_index=False)
    .agg(
        n_embedded_images=("n_embedded_images", "max"),
        sex_female=("sex_female", stable_first),
    )
)
baseline_visit = visit_rollup.loc[visit_rollup["visit"].eq("BL")].drop(columns="visit").rename(
    columns={"n_embedded_images": "n_images_bl", "sex_female": "sex_female_bl"}
)
followup_visit = visit_rollup.loc[visit_rollup["visit"].eq("F1")].drop(columns="visit").rename(
    columns={"n_embedded_images": "n_images_f1", "sex_female": "sex_female_f1"}
)
trajectory_predictors = longitudinal_full.merge(
    baseline_visit, on="participant_id", how="left", validate="one_to_one"
).merge(
    followup_visit, on="participant_id", how="left", validate="one_to_one"
)
trajectory_predictors = trajectory_predictors.rename(
    columns={"followup_years": "retinal_followup_years"}
)
trajectory_predictors["sex_female"] = trajectory_predictors["sex_female_bl"].fillna(
    trajectory_predictors["sex_female_f1"]
)

sap_spark = spark.read.format("delta").load(str(sap_path))
require_columns(
    sap_spark,
    ["participant_id", "visit", "fundus_visit_timestamp_proxy"],
    "SAP visit table",
)
f1_dates = (
    sap_spark.filter("upper(visit) in ('F1', 'FUP1')")
    # Transfer dates as strings so Arrow never attempts an unsafe
    # microsecond-to-nanosecond cast for an out-of-range source timestamp.
    .selectExpr(
        "cast(participant_id as string) as participant_id",
        "cast(fundus_visit_timestamp_proxy as string) "
        "as fundus_visit_timestamp_proxy",
    )
    .dropDuplicates(["participant_id"])
    .toPandas()
    .rename(columns={"fundus_visit_timestamp_proxy": "index_date"})
)
f1_dates["participant_id"] = normalize_identifier(f1_dates["participant_id"])
f1_dates["index_date"] = parse_date(f1_dates["index_date"])
f1_dates = f1_dates.merge(
    mortality_status[["participant_id", "f1_date"]],
    on="participant_id",
    how="outer",
)
f1_dates["index_date"] = f1_dates["index_date"].fillna(f1_dates["f1_date"])
f1_dates = f1_dates[["participant_id", "index_date"]].drop_duplicates("participant_id")

trajectory_survival, trajectory_flow = attach_survival(
    trajectory_predictors,
    f1_dates,
    "F1 landmark longitudinal retinal cohort",
)
trajectory_required = [
    "retinal_acceleration_bl",
    "retinal_acceleration_f1",
    "chronological_age_bl",
    "chronological_age_f1",
    "retinal_followup_years",
    "sex_female",
]
trajectory_survival = trajectory_survival.dropna(subset=trajectory_required).reset_index(drop=True)
if int(trajectory_survival["event"].sum()) < minimum_events:
    raise ValueError("Too few post-F1 deaths for longitudinal mortality modelling.")

trajectory_feature_columns = [
    "retinal_acceleration_bl",
    "chronological_age_bl",
    "retinal_followup_years",
    "sex_female",
    "n_images_bl",
    "n_images_f1",
]


def trajectory_pipeline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Ridge(alpha=10.0),
    )


trajectory_split_count = choose_n_splits(trajectory_survival["event"], outer_folds)
trajectory_outer = StratifiedKFold(
    n_splits=trajectory_split_count, shuffle=True, random_state=random_seed + 100
)
trajectory_oof_parts = []
trajectory_feature_parts = []

for fold, (outer_train_index, outer_test_index) in enumerate(
    trajectory_outer.split(trajectory_survival, trajectory_survival["event"]), start=1
):
    outer_train = trajectory_survival.iloc[outer_train_index].copy().reset_index(drop=True)
    outer_test = trajectory_survival.iloc[outer_test_index].copy().reset_index(drop=True)

    inner_count = min(inner_folds, len(outer_train))
    inner = KFold(n_splits=inner_count, shuffle=True, random_state=random_seed + 1000 + fold)
    inner_predictions = np.full(len(outer_train), np.nan, dtype=float)
    for inner_train_index, inner_valid_index in inner.split(outer_train):
        model = trajectory_pipeline()
        model.fit(
            outer_train.iloc[inner_train_index][trajectory_feature_columns],
            outer_train.iloc[inner_train_index]["retinal_acceleration_f1"],
        )
        inner_predictions[inner_valid_index] = model.predict(
            outer_train.iloc[inner_valid_index][trajectory_feature_columns]
        )
    if not np.isfinite(inner_predictions).all():
        raise RuntimeError(f"Outer fold {fold}: incomplete trajectory cross-fitting.")

    final_trajectory_model = trajectory_pipeline()
    final_trajectory_model.fit(
        outer_train[trajectory_feature_columns], outer_train["retinal_acceleration_f1"]
    )
    test_expected = final_trajectory_model.predict(outer_test[trajectory_feature_columns])
    outer_train["unexpected_retinal_aging"] = (
        outer_train["retinal_acceleration_f1"].to_numpy(float) - inner_predictions
    )
    outer_test["unexpected_retinal_aging"] = (
        outer_test["retinal_acceleration_f1"].to_numpy(float) - test_expected
    )

    trajectory_feature_parts.append(
        outer_test.assign(outer_fold=fold)[
            [
                "participant_id",
                "outer_fold",
                "retinal_acceleration_bl",
                "retinal_acceleration_f1",
                "unexpected_retinal_aging",
            ]
        ]
    )

    model_contract = {
        "clinical_base": [],
        "base_plus_baseline_retinal": ["retinal_acceleration_bl"],
        "base_plus_current_retinal": ["retinal_acceleration_f1"],
        "base_plus_unexpected_trajectory": ["unexpected_retinal_aging"],
        "base_plus_baseline_and_trajectory": [
            "retinal_acceleration_bl",
            "unexpected_retinal_aging",
        ],
    }
    for model_name, extra_columns in model_contract.items():
        x_train, x_test, names = clinical_matrix(
            outer_train, outer_test, "chronological_age_f1"
        )
        for column in extra_columns:
            x_train, x_test, names = add_scalar(
                x_train, x_test, names, outer_train, outer_test, column
            )
        risk, survival = fit_cox_predict(
            outer_train, outer_test, x_train, x_test, names, penalizer=0.01
        )
        trajectory_oof_parts.append(
            prediction_rows(
                outer_test,
                risk,
                survival,
                model_name,
                fold,
                "unexpected_retinal_aging_post_f1_mortality",
            )
        )
    print(f"Trajectory mortality outer fold {fold}/{trajectory_split_count} complete.")

trajectory_oof = pd.concat(trajectory_oof_parts, ignore_index=True)
trajectory_features_private = pd.concat(trajectory_feature_parts, ignore_index=True)
trajectory_comparisons = {
    "baseline_retinal_vs_base": ("clinical_base", "base_plus_baseline_retinal"),
    "current_retinal_vs_base": ("clinical_base", "base_plus_current_retinal"),
    "unexpected_trajectory_vs_base": ("clinical_base", "base_plus_unexpected_trajectory"),
    "unexpected_beyond_baseline": (
        "base_plus_baseline_retinal",
        "base_plus_baseline_and_trajectory",
    ),
}
trajectory_metrics, trajectory_increments = paired_survival_bootstrap(
    trajectory_oof,
    trajectory_comparisons,
    bootstraps,
    random_seed + 200,
)
trajectory_calibration = calibration_table(trajectory_oof)
trajectory_metrics["analysis"] = "unexpected_retinal_aging_post_f1_mortality"
trajectory_increments["analysis"] = "unexpected_retinal_aging_post_f1_mortality"
trajectory_calibration["analysis"] = "unexpected_retinal_aging_post_f1_mortality"

write_private(trajectory_oof, "trajectory_mortality_oof_predictions_private")
write_private(trajectory_features_private, "trajectory_cross_fitted_features_private")
write_aggregate(trajectory_flow, "trajectory_mortality_cohort_flow")
write_aggregate(trajectory_metrics, "trajectory_mortality_metrics")
write_aggregate(trajectory_increments, "trajectory_mortality_incremental_metrics")
write_aggregate(trajectory_calibration, "trajectory_mortality_calibration")


# COMMAND ----------

# MAGIC %md
# MAGIC ## Analysis 2 - Full-cohort retinal risk score and incremental Horvath value
# MAGIC
# MAGIC This is a nested stacking analysis. In every outer common-subset fold:
# MAGIC
# MAGIC - the outer test participants are excluded from every retinal-stage fit;
# MAGIC - retinal risk scores for outer-training participants are generated by
# MAGIC   additional inner cross-fitting; and
# MAGIC - the final retinal-stage model predicts only the outer test fold.
# MAGIC
# MAGIC Thus neither the RETFound feature construction nor the Cox stacking
# MAGIC weights are learned using the evaluated participants' mortality outcomes.

# COMMAND ----------

for path, label in (
    (participant_embedding_path, "participant-visit embeddings"),
    (three_clock_path, "three-clock phenotypes"),
):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")

embedding_rollup = pd.read_parquet(participant_embedding_path)
embedding_rollup.attrs = {}
require_columns(
    embedding_rollup,
    ["participant_id", "visit", "embedding", "n_embedded_images"],
    "Participant embedding rollup",
)
embedding_rollup["participant_id"] = normalize_identifier(embedding_rollup["participant_id"])
embedding_rollup["visit"] = embedding_rollup["visit"].astype("string").str.upper().replace("FUP1", "F1")
embedding_bl = embedding_rollup.loc[
    embedding_rollup["visit"].eq("BL") & embedding_rollup["embedding"].notna()
].copy()
embedding_bl = embedding_bl.drop_duplicates("participant_id")
embedding_bl["embedding"] = embedding_bl["embedding"].map(
    lambda value: np.asarray(value, dtype=np.float64).reshape(-1)
)
embedding_dimensions = embedding_bl["embedding"].map(len)
if embedding_dimensions.nunique() != 1 or int(embedding_dimensions.iloc[0]) != 1024:
    raise ValueError(
        "The RETFound stacking analysis expects one 1,024-element baseline vector per participant."
    )

baseline_covariates = visit_covariates.loc[visit_covariates["visit"].eq("BL")].copy()
baseline_covariates = baseline_covariates.sort_values("participant_id").drop_duplicates("participant_id")
if "chronological_age" not in baseline_covariates.columns:
    if "age_at_fundus_years" not in baseline_covariates.columns:
        raise ValueError("Baseline covariates have no chronological age column.")
    baseline_covariates["chronological_age"] = pd.to_numeric(
        baseline_covariates["age_at_fundus_years"], errors="coerce"
    )
baseline_covariates["chronological_age"] = pd.to_numeric(
    baseline_covariates["chronological_age"], errors="coerce"
)
baseline_covariates["sex_female"] = pd.to_numeric(
    baseline_covariates["sex_female"], errors="coerce"
)

sap_bl_dates = (
    sap_spark.filter("upper(visit) = 'BL'")
    # Apply the same Arrow-safe transfer used for the F1 landmark dates.
    .selectExpr(
        "cast(participant_id as string) as participant_id",
        "cast(fundus_visit_timestamp_proxy as string) "
        "as fundus_visit_timestamp_proxy",
    )
    .dropDuplicates(["participant_id"])
    .toPandas()
    .rename(columns={"fundus_visit_timestamp_proxy": "index_date"})
)
sap_bl_dates["participant_id"] = normalize_identifier(sap_bl_dates["participant_id"])
sap_bl_dates["index_date"] = parse_date(sap_bl_dates["index_date"])
sap_bl_dates = sap_bl_dates.merge(
    mortality_status[["participant_id", "baseline_date"]],
    on="participant_id",
    how="outer",
)
sap_bl_dates["index_date"] = sap_bl_dates["index_date"].fillna(
    sap_bl_dates["baseline_date"]
)
sap_bl_dates = sap_bl_dates[["participant_id", "index_date"]].drop_duplicates("participant_id")

full_retinal_predictors = embedding_bl[
    ["participant_id", "embedding", "n_embedded_images"]
].merge(
    baseline_covariates[["participant_id", "chronological_age", "sex_female"]],
    on="participant_id",
    how="inner",
    validate="one_to_one",
)
full_retinal_survival, retinal_stack_flow = attach_survival(
    full_retinal_predictors,
    sap_bl_dates,
    "Baseline full retinal mortality cohort",
)
full_retinal_survival = full_retinal_survival.dropna(
    subset=["chronological_age", "sex_female", "embedding"]
).reset_index(drop=True)
if int(full_retinal_survival["event"].sum()) < minimum_events:
    raise ValueError("Too few deaths in the full retinal cohort.")

three_clock = pd.read_parquet(three_clock_path)
three_clock.attrs = {}
require_columns(
    three_clock,
    ["participant_id", "z_horvath_acceleration"],
    "Three-clock phenotype table",
)
three_clock["participant_id"] = normalize_identifier(three_clock["participant_id"])
three_clock = three_clock.dropna(subset=["participant_id", "z_horvath_acceleration"])
three_clock = three_clock.drop_duplicates("participant_id")

stack_common = full_retinal_survival.merge(
    three_clock[["participant_id", "z_horvath_acceleration"]],
    on="participant_id",
    how="inner",
    validate="one_to_one",
)
stack_common = stack_common.dropna(
    subset=["chronological_age", "sex_female", "z_horvath_acceleration"]
).reset_index(drop=True)
if int(stack_common["event"].sum()) < minimum_events:
    raise ValueError("Too few deaths in the retinal-Horvath overlap cohort.")


def fit_retinal_stage1_score(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> np.ndarray:
    x_train = np.stack(train["embedding"].to_numpy()).astype(np.float64)
    x_test = np.stack(test["embedding"].to_numpy()).astype(np.float64)
    scaler = StandardScaler().fit(x_train)
    x_train = scaler.transform(x_train)
    x_test = scaler.transform(x_test)
    components = min(stage1_pca_components, x_train.shape[0] - 1, x_train.shape[1])
    if components < 2:
        raise ValueError("Insufficient observations for RETFound PCA.")
    pca = PCA(
        n_components=components,
        svd_solver="randomized",
        random_state=random_seed,
    ).fit(x_train)
    x_train = pca.transform(x_train)
    x_test = pca.transform(x_test)
    names = [f"retfound_pc_{index + 1:02d}" for index in range(components)]
    train_design = pd.DataFrame(x_train, columns=names, index=train.index)
    test_design = pd.DataFrame(x_test, columns=names, index=test.index)
    train_design["followup_years"] = train["followup_years"].to_numpy(float)
    train_design["event"] = train["event"].to_numpy(int)
    model = CoxPHFitter(penalizer=stage1_ridge_penalizer)
    model.fit(train_design, duration_col="followup_years", event_col="event", show_progress=False)
    return model.predict_log_partial_hazard(test_design).to_numpy(float)


stack_split_count = choose_n_splits(stack_common["event"], outer_folds)
stack_outer = StratifiedKFold(
    n_splits=stack_split_count,
    shuffle=True,
    random_state=random_seed + 300,
)
stack_oof_parts = []
stack_stage1_audit = []

for fold, (outer_train_index, outer_test_index) in enumerate(
    stack_outer.split(stack_common, stack_common["event"]), start=1
):
    common_train = stack_common.iloc[outer_train_index].copy().reset_index(drop=True)
    common_test = stack_common.iloc[outer_test_index].copy().reset_index(drop=True)
    outer_test_ids = set(common_test["participant_id"].astype(str))
    full_outer_training = full_retinal_survival.loc[
        ~full_retinal_survival["participant_id"].astype(str).isin(outer_test_ids)
    ].copy()
    if set(full_outer_training["participant_id"].astype(str)) & outer_test_ids:
        raise AssertionError("Outer test IDs leaked into the retinal-stage training cohort.")

    inner_count = choose_n_splits(common_train["event"], inner_folds)
    inner_splitter = StratifiedKFold(
        n_splits=inner_count,
        shuffle=True,
        random_state=random_seed + 3000 + fold,
    )
    inner_oof_score = np.full(len(common_train), np.nan, dtype=float)
    for inner_fold, (_, inner_valid_index) in enumerate(
        inner_splitter.split(common_train, common_train["event"]), start=1
    ):
        inner_valid = common_train.iloc[inner_valid_index]
        inner_valid_ids = set(inner_valid["participant_id"].astype(str))
        retinal_inner_training = full_outer_training.loc[
            ~full_outer_training["participant_id"].astype(str).isin(inner_valid_ids)
        ].copy()
        if set(retinal_inner_training["participant_id"].astype(str)) & inner_valid_ids:
            raise AssertionError("Inner validation IDs leaked into retinal-stage training.")
        inner_oof_score[inner_valid_index] = fit_retinal_stage1_score(
            retinal_inner_training,
            inner_valid,
        )
        stack_stage1_audit.append(
            {
                "outer_fold": fold,
                "inner_fold": inner_fold,
                "retinal_training_n": len(retinal_inner_training),
                "retinal_training_deaths": int(retinal_inner_training["event"].sum()),
                "common_validation_n": len(inner_valid),
                "common_validation_deaths": int(inner_valid["event"].sum()),
            }
        )
    if not np.isfinite(inner_oof_score).all():
        raise RuntimeError(f"Outer fold {fold}: incomplete inner retinal risk scores.")

    common_train["retinal_mortality_score"] = inner_oof_score
    common_test["retinal_mortality_score"] = fit_retinal_stage1_score(
        full_outer_training,
        common_test,
    )

    stack_models = {
        "clinical_base": [],
        "base_plus_dnam": ["z_horvath_acceleration"],
        "base_plus_retinal_score": ["retinal_mortality_score"],
        "base_plus_both": ["z_horvath_acceleration", "retinal_mortality_score"],
    }
    for model_name, extra_columns in stack_models.items():
        x_train, x_test, names = clinical_matrix(
            common_train, common_test, "chronological_age"
        )
        for column in extra_columns:
            x_train, x_test, names = add_scalar(
                x_train, x_test, names, common_train, common_test, column
            )
        risk, survival = fit_cox_predict(
            common_train, common_test, x_train, x_test, names, penalizer=0.01
        )
        stack_oof_parts.append(
            prediction_rows(
                common_test,
                risk,
                survival,
                model_name,
                fold,
                "nested_retinal_horvath_mortality_stack",
            )
        )
    print(f"Nested multimodal mortality outer fold {fold}/{stack_split_count} complete.")

stack_oof = pd.concat(stack_oof_parts, ignore_index=True)
stack_comparisons = {
    "dnam_vs_base": ("clinical_base", "base_plus_dnam"),
    "retinal_score_vs_base": ("clinical_base", "base_plus_retinal_score"),
    "both_vs_base": ("clinical_base", "base_plus_both"),
    "retinal_beyond_dnam": ("base_plus_dnam", "base_plus_both"),
    "dnam_beyond_retinal": ("base_plus_retinal_score", "base_plus_both"),
}
stack_metrics, stack_increments = paired_survival_bootstrap(
    stack_oof,
    stack_comparisons,
    bootstraps,
    random_seed + 400,
)
stack_calibration = calibration_table(stack_oof)
stack_metrics["analysis"] = "nested_retinal_horvath_mortality_stack"
stack_increments["analysis"] = "nested_retinal_horvath_mortality_stack"
stack_calibration["analysis"] = "nested_retinal_horvath_mortality_stack"

write_private(stack_oof, "nested_retinal_horvath_mortality_oof_private")
write_aggregate(retinal_stack_flow, "retinal_stack_cohort_flow")
write_aggregate(pd.DataFrame(stack_stage1_audit), "retinal_stack_stage1_fold_audit")
write_aggregate(stack_metrics, "retinal_horvath_mortality_metrics")
write_aggregate(stack_increments, "retinal_horvath_mortality_incremental_metrics")
write_aggregate(stack_calibration, "retinal_horvath_mortality_calibration")


# COMMAND ----------

# MAGIC %md
# MAGIC ## Analysis 3 - Incident multimorbidity and disease accumulation
# MAGIC
# MAGIC The primary endpoint is the number of newly reported conditions at F1
# MAGIC among nine conditions observed at both BL and F1. The secondary endpoint
# MAGIC is two or more new conditions. Predictors are baseline-only; follow-up
# MAGIC duration is included as an exposure opportunity. Because exact onset dates
# MAGIC are unavailable, this is fixed-visit prediction rather than survival
# MAGIC analysis.

# COMMAND ----------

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
    "Analysis 3: consolidating BL/F1 questionnaire rows in Spark.",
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
    "Analysis 3: transferred "
    f"{len(sap_prediction):,} consolidated participant-visit rows.",
    flush=True,
)
sap_prediction["participant_id"] = normalize_identifier(sap_prediction["participant_id"])
sap_prediction["visit"] = sap_prediction["visit"].astype("string")
print("Analysis 3: constructing the paired-visit cohort in pandas.", flush=True)
sap_bl = sap_prediction.loc[sap_prediction["visit"].eq("BL")].drop(columns="visit")
sap_f1 = sap_prediction.loc[sap_prediction["visit"].eq("F1")].drop(columns="visit")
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
        sap_wide[baseline_column].notna() & sap_wide[followup_column].notna(),
        ((sap_wide[baseline_column] == 0) & (sap_wide[followup_column] == 1)).astype(float),
        np.nan,
    )
    complete_status_columns.extend([baseline_column, followup_column])
    new_disease_columns.append(new_column)

sap_wide["complete_disease_pairs"] = sap_wide[complete_status_columns].notna().sum(axis=1) // 2
sap_wide["baseline_disease_burden"] = sap_wide[
    [f"{disease}_bl_binary" for disease in DISEASES]
].sum(axis=1, min_count=len(DISEASES))
sap_wide["at_risk_disease_count"] = len(DISEASES) - sap_wide["baseline_disease_burden"]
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
    f"Analysis 3: full longitudinal cohort has {len(disease_prediction):,} participants.",
    flush=True,
)


def count_preprocessor(numeric_columns: list[str], categorical_columns: list[str]):
    return ColumnTransformer(
        [
            (
                "numeric",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                numeric_columns,
            ),
            (
                "categorical",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False),
                ),
                categorical_columns,
            ),
        ],
        sparse_threshold=0.0,
    )


def disease_oof_predictions(
    frame: pd.DataFrame,
    models: dict[str, list[str]],
    seed: int,
) -> pd.DataFrame:
    base_numeric = [
        "chronological_age_bl",
        "followup_interval_years",
        "baseline_disease_burden",
        "at_risk_disease_count",
        "sex_female",
    ]
    categorical = ["smoking_status_bl"]
    splitter = KFold(n_splits=min(outer_folds, len(frame)), shuffle=True, random_state=seed)
    rows = []
    for fold, (train_index, test_index) in enumerate(splitter.split(frame), start=1):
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
            poisson.fit(train[numeric + categorical], train["new_disease_count"])
            predicted_count = np.clip(
                poisson.predict(test[numeric + categorical]), 1e-8, None
            )
            output = test[
                ["participant_id", "new_disease_count", "incident_multimorbidity"]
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
                output["predicted_multimorbidity"] = classifier.predict_proba(
                    test[numeric + categorical]
                )[:, 1]
            else:
                output["predicted_multimorbidity"] = np.nan
            rows.append(output)
        print(
            f"Disease prediction outer fold {fold}/{splitter.n_splits} complete.",
            flush=True,
        )
    return pd.concat(rows, ignore_index=True)


def count_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in predictions.groupby("model"):
        observed = group["new_disease_count"].to_numpy(float)
        predicted = np.clip(group["predicted_count"].to_numpy(float), 1e-8, None)
        rows.extend(
            [
                {"model": model, "metric": "r2", "value": r2_score(observed, predicted)},
                {"model": model, "metric": "mae", "value": mean_absolute_error(observed, predicted)},
                {"model": model, "metric": "rmse", "value": math.sqrt(mean_squared_error(observed, predicted))},
                {"model": model, "metric": "poisson_deviance", "value": mean_poisson_deviance(observed, predicted)},
            ]
        )
        binary = group.dropna(subset=["predicted_multimorbidity"])
        if binary["incident_multimorbidity"].nunique() == 2:
            y = binary["incident_multimorbidity"].astype(int).to_numpy()
            p = np.clip(binary["predicted_multimorbidity"].to_numpy(float), 1e-8, 1 - 1e-8)
            rows.extend(
                [
                    {"model": model, "metric": "multimorbidity_auc", "value": roc_auc_score(y, p)},
                    {"model": model, "metric": "multimorbidity_average_precision", "value": average_precision_score(y, p)},
                    {"model": model, "metric": "multimorbidity_brier", "value": brier_score_loss(y, p)},
                    {"model": model, "metric": "multimorbidity_log_loss", "value": log_loss(y, p)},
                ]
            )
    metrics = pd.DataFrame(rows)
    counts = predictions.groupby("model").size()
    metrics["participants"] = metrics["model"].map(counts)
    metrics["multimorbidity_events"] = metrics["model"].map(
        predictions.groupby("model")["incident_multimorbidity"].sum().astype(int)
    )
    return metrics


def metric_value(group: pd.DataFrame, metric: str) -> float:
    y_count = group["new_disease_count"].to_numpy(float)
    p_count = np.clip(group["predicted_count"].to_numpy(float), 1e-8, None)
    if metric == "r2":
        return float(r2_score(y_count, p_count))
    if metric == "mae":
        return float(mean_absolute_error(y_count, p_count))
    if metric == "rmse":
        return float(math.sqrt(mean_squared_error(y_count, p_count)))
    if metric == "poisson_deviance":
        return float(mean_poisson_deviance(y_count, p_count))
    binary = group.dropna(subset=["predicted_multimorbidity"])
    y = binary["incident_multimorbidity"].astype(int).to_numpy()
    p = np.clip(binary["predicted_multimorbidity"].to_numpy(float), 1e-8, 1 - 1e-8)
    if len(np.unique(y)) < 2:
        return np.nan
    if metric == "multimorbidity_auc":
        return float(roc_auc_score(y, p))
    if metric == "multimorbidity_average_precision":
        return float(average_precision_score(y, p))
    if metric == "multimorbidity_brier":
        return float(brier_score_loss(y, p))
    if metric == "multimorbidity_log_loss":
        return float(log_loss(y, p))
    raise KeyError(metric)


def metric_improvement(full_value: float, reduced_value: float, metric: str) -> float:
    higher_is_better = metric in {
        "r2",
        "multimorbidity_auc",
        "multimorbidity_average_precision",
    }
    return full_value - reduced_value if higher_is_better else reduced_value - full_value


def _weighted_auc_and_average_precision(
    outcome: np.ndarray,
    prediction: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact frequency-weighted AUC and AP for bootstrap rows."""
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
    auc_numerator = np.sum(
        positive * (lower_score_negative + 0.5 * negative), axis=1
    )
    auc = np.divide(
        auc_numerator,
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


def _count_metric_values(
    frame: pd.DataFrame,
    weights: np.ndarray,
) -> dict[str, np.ndarray]:
    """Evaluate all Analysis 3 metrics for frequency-weighted resamples."""
    observed = frame["new_disease_count"].to_numpy(float)
    predicted = np.clip(
        frame["predicted_count"].to_numpy(float), 1e-8, None
    )
    sample_size = weights.sum(axis=1).astype(float)
    weighted_observed = weights @ observed
    squared_error = (observed - predicted) ** 2
    sse = weights @ squared_error
    sst = weights @ (observed**2) - weighted_observed**2 / sample_size
    r2 = np.divide(
        sse,
        sst,
        out=np.full(len(weights), np.nan),
        where=sst > 0,
    )
    r2 = 1.0 - r2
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
        missing = np.full(len(weights), np.nan)
        for metric in (
            "multimorbidity_auc",
            "multimorbidity_average_precision",
            "multimorbidity_brier",
            "multimorbidity_log_loss",
        ):
            values[metric] = missing.copy()
        return values

    binary_outcome = frame.loc[valid, "incident_multimorbidity"].to_numpy(int)
    binary_prediction = np.clip(binary_prediction[valid], 1e-8, 1 - 1e-8)
    binary_weights = weights[:, valid]
    binary_size = binary_weights.sum(axis=1).astype(float)
    binary_positive = binary_weights @ binary_outcome
    binary_has_two_classes = (
        (binary_positive > 0) & (binary_positive < binary_size)
    )
    auc, average_precision = _weighted_auc_and_average_precision(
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


def paired_count_bootstrap(
    predictions: pd.DataFrame,
    comparisons: dict[str, tuple[str, str]],
    repetitions: int,
    seed: int,
) -> pd.DataFrame:
    """Shared paired bootstrap without repeated pandas slicing.

    Frequency weights exactly represent participant resampling with replacement.
    A single resample is reused across models, metrics, and comparisons.
    """
    if repetitions < 1:
        raise ValueError("Bootstrap repetitions must be positive.")
    rng = np.random.default_rng(seed)
    model_frames = {
        model: group.sort_values(["fold", "participant_id"]).reset_index(drop=True)
        for model, group in predictions.groupby("model")
    }
    reference = next(iter(model_frames.values()))[
        ["participant_id", "fold", "new_disease_count", "incident_multimorbidity"]
    ]
    for model, frame in model_frames.items():
        if not frame[
            ["participant_id", "fold", "new_disease_count", "incident_multimorbidity"]
        ].equals(reference):
            raise ValueError(f"Disease prediction rows differ for model {model}.")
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
            for metric, value in _count_metric_values(frame, point_weights).items()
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
    batch_size = min(25, repetitions)
    next_progress = max(1, repetitions // 10)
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
            batch_values = _count_metric_values(frame, weights)
            for metric in metrics:
                bootstrap_values[model][metric][start:stop] = batch_values[metric]
        if stop >= next_progress or stop == repetitions:
            print(f"Disease bootstrap {stop:,}/{repetitions:,} complete.")
            while next_progress <= stop:
                next_progress += max(1, repetitions // 10)

    rows = []
    for comparison, (reduced_name, full_name) in comparisons.items():
        for metric in metrics:
            reduced_value = point_values[reduced_name][metric]
            full_value = point_values[full_name][metric]
            point = metric_improvement(full_value, reduced_value, metric)
            if not np.isfinite(point):
                rows.append(
                    {
                        "comparison": comparison,
                        "reduced_model": reduced_name,
                        "full_model": full_name,
                        "metric": metric,
                        "reduced_value": reduced_value,
                        "full_value": full_value,
                        "improvement": np.nan,
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                    }
                )
                continue
            if metric in {
                "r2",
                "multimorbidity_auc",
                "multimorbidity_average_precision",
            }:
                values = (
                    bootstrap_values[full_name][metric]
                    - bootstrap_values[reduced_name][metric]
                )
            else:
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


full_disease_models = {
    "clinical_base": [],
    "base_plus_retinal": ["retinal_acceleration_bl"],
}
full_disease_oof = disease_oof_predictions(
    disease_prediction,
    full_disease_models,
    random_seed + 500,
)
full_disease_metrics = count_metrics(full_disease_oof)
full_disease_increments = paired_count_bootstrap(
    full_disease_oof,
    {"retinal_vs_base": ("clinical_base", "base_plus_retinal")},
    bootstraps,
    random_seed + 600,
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
dnam_disease_oof = disease_oof_predictions(
    dnam_disease_prediction,
    dnam_disease_models,
    random_seed + 700,
)
dnam_disease_metrics = count_metrics(dnam_disease_oof)
dnam_disease_increments = paired_count_bootstrap(
    dnam_disease_oof,
    {
        "dnam_vs_base": ("clinical_base", "base_plus_dnam"),
        "retinal_vs_base": ("clinical_base", "base_plus_retinal"),
        "both_vs_base": ("clinical_base", "base_plus_both"),
        "retinal_beyond_dnam": ("base_plus_dnam", "base_plus_both"),
        "dnam_beyond_retinal": ("base_plus_retinal", "base_plus_both"),
    },
    bootstraps,
    random_seed + 800,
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
            "participants": len(sap_wide.merge(baseline_retinal_features, on="participant_id", how="inner")),
            "multimorbidity_events": np.nan,
        },
        {
            "cohort": "complete nine-disease retinal cohort",
            "participants": len(disease_prediction),
            "multimorbidity_events": int(disease_prediction["incident_multimorbidity"].sum()),
        },
        {
            "cohort": "complete nine-disease retinal-Horvath subset",
            "participants": len(dnam_disease_prediction),
            "multimorbidity_events": int(dnam_disease_prediction["incident_multimorbidity"].sum()),
        },
    ]
)

write_private(full_disease_oof, "full_retinal_disease_accumulation_oof_private")
write_private(dnam_disease_oof, "retinal_horvath_disease_accumulation_oof_private")
write_aggregate(multimorbidity_flow, "disease_accumulation_cohort_flow")
write_aggregate(multimorbidity_metrics, "disease_accumulation_metrics")
write_aggregate(multimorbidity_increments, "disease_accumulation_incremental_metrics")


# COMMAND ----------

# MAGIC %md
# MAGIC ## Compact figures and run manifest

# COMMAND ----------

def plot_incremental_summary() -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8), layout="constrained")
    panels = [
        (
            axes[0],
            trajectory_increments,
            "comparison",
            "delta_c_index",
            "ci_low",
            "ci_high",
            "Post-F1 mortality",
            "Delta within-fold C-index",
        ),
        (
            axes[1],
            stack_increments,
            "comparison",
            "delta_c_index",
            "ci_low",
            "ci_high",
            "Nested retinal + Horvath mortality",
            "Delta within-fold C-index",
        ),
        (
            axes[2],
            dnam_disease_increments.loc[
                dnam_disease_increments["metric"].eq("poisson_deviance")
            ],
            "comparison",
            "improvement",
            "ci_low",
            "ci_high",
            "Disease accumulation",
            "Poisson-deviance improvement",
        ),
    ]
    for axis, data, label_col, value_col, low_col, high_col, title, xlabel in panels:
        data = data.reset_index(drop=True)
        y = np.arange(len(data))
        values = data[value_col].to_numpy(float)
        axis.axvline(0, color="#111827", linestyle="--", linewidth=1)
        axis.errorbar(
            values,
            y,
            xerr=np.vstack([values - data[low_col], data[high_col] - values]),
            fmt="o",
            color="#2F5597",
            capsize=3,
        )
        axis.set_yticks(y, data[label_col].str.replace("_", " "))
        axis.invert_yaxis()
        axis.set_title(title, fontweight="bold")
        axis.set_xlabel(xlabel)
        axis.grid(axis="x", color="#E5E7EB", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    path = figure_output / "longitudinal_prediction_incremental_summary.png"
    figure.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print("Wrote:", path)


plot_incremental_summary()

manifest = {
    "analysis": "longitudinal retinal aging, nested multimodal mortality, and disease accumulation",
    "mortality_release": str(mortality_archive_path),
    "mortality_member": mortality_member_path,
    "mortality_censor_date_column": censor_date_column,
    "private_source": str(private_source),
    "participant_embedding_path": str(participant_embedding_path),
    "sap_path": str(sap_path),
    "output_root": str(output_root),
    "primary_dnam": primary_dnam,
    "outer_folds_requested": outer_folds,
    "inner_folds_requested": inner_folds,
    "bootstraps": bootstraps,
    "random_seed": random_seed,
    "stage1_pca_components": stage1_pca_components,
    "stage1_ridge_penalizer": stage1_ridge_penalizer,
    "trajectory_time_origin": "F1 visit timing proxy with participant-status F1 fallback",
    "trajectory_feature": "outer-fold held-out residual of F1 retinal acceleration",
    "multimodal_stack": "outer-fold evaluation with inner cross-fitted retinal scores for stack training",
    "disease_accumulation_outcome": f"count of new conditions across {len(DISEASES)} prespecified BL/F1 disease pairs",
    "diseases": list(DISEASES),
    "raw_dates_persisted": False,
    "participant_predictions_private": True,
    "external_validation": False,
    "bootstrap_scope": "paired participant bootstrap of fixed out-of-fold predictions; no model-refitting uncertainty",
    "software": {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
    },
    "limitations": [
        "Observational prediction does not establish causation.",
        "The F1 disease outcomes do not contain exact onset times.",
        "The longitudinal trajectory uses two visits and remains sensitive to measurement error.",
        "Internal cross-validation is not external validation.",
        "Bootstrap intervals condition on the fitted out-of-fold predictions.",
    ],
}
(output_root / "analysis_manifest.json").write_text(
    json.dumps(manifest, indent=2), encoding="utf-8"
)
print(json.dumps(manifest, indent=2))





