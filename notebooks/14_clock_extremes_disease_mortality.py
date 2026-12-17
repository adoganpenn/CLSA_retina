# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 14 - Extreme clock acceleration, disease burden, and mortality
# MAGIC
# MAGIC This exploratory notebook compares participants in the upper 5% ("rapid")
# MAGIC and lower 5% ("decelerated") of three persisted, age-adjusted acceleration
# MAGIC scores: retinal, Horvath, and Hannum. It also evaluates a prespecified
# MAGIC equal-weight combined score, the row mean of all three standardized scores.
# MAGIC
# MAGIC Primary contrasts are rapid versus decelerated. Rapid versus middle and
# MAGIC decelerated versus middle are reported to show whether an association is
# MAGIC driven by one tail. Analyses include baseline nine-condition burden,
# MAGIC fixed-visit new-condition accumulation, and all-cause mortality. Individual
# MAGIC diseases and incident multimorbidity are secondary. These are observational
# MAGIC associations, not causal effects or clinically validated risk categories.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Environment
# MAGIC
# MAGIC On a fresh cluster run this cell once. The restart is intentional.

# COMMAND ----------

# MAGIC %pip install -r /Workspace/Users/ad0038@pennmedicine.upenn.edu/CLSA/CLSA_retina/requirements-clock-extremes.txt
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
from pathlib import Path, PurePosixPath
import platform
import warnings
import zipfile

from lifelines import CoxPHFitter, KaplanMeierFitter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

# COMMAND ----------

# Reproducible defaults matching the established governed CLSA layout.
dataset_root = Path("/Volumes/ophthalmology_analytics/dev_optic/clsa_dataset")
derived_root = dataset_root / "derived" / "clsa_retinal_aging"
fairness_root = derived_root / "Age_Glaucoma" / "16_algorithm_fairness"
epigenetics_root = fairness_root / "08_epigenetics"
private_source_default = epigenetics_root / "01_private"
mortality_archive_default = dataset_root / "2209017_UOttawa_EFreeman_Mortality_DRU_Aug2025.zip"
mortality_member_default = (
    "2209017_UOttawa_EFreeman_Mortality_DRU_Aug2025/"
    "2209017_UOttawa_EFreeman_ParticipantStatus_CoP_v4_May2025.csv"
)
output_root_default = derived_root / "clock_extremes_disease_mortality"


def widget(name: str, default: str, label: str) -> str:
    try:
        dbutils.widgets.text(name, default, label)
        return dbutils.widgets.get(name).strip()
    except Exception:
        return default


private_source = Path(
    widget("private_source", str(private_source_default), "Private epigenetics output directory")
)
mortality_archive_path = Path(
    widget("mortality_archive_path", str(mortality_archive_default), "Mortality release ZIP")
)
mortality_member_path = widget(
    "mortality_member_path", mortality_member_default, "Mortality member path"
)
output_root = Path(widget("output_root", str(output_root_default), "Governed output directory"))
lower_quantile = float(widget("lower_quantile", "0.05", "Decelerated quantile"))
upper_quantile = float(widget("upper_quantile", "0.95", "Rapid quantile"))
minimum_group_n = int(widget("minimum_group_n", "30", "Minimum participants per tail"))
minimum_events = int(widget("minimum_events", "20", "Minimum binary events"))
minimum_reporting_n = int(widget("minimum_reporting_n", "10", "Minimum aggregate cell count"))
cox_penalizer = float(widget("cox_penalizer", "0.0", "Cox ridge penalizer (reporting: 0)"))
include_bmi = widget("include_bmi", "true", "Adjust for BMI when available").lower() == "true"

if not (0 < lower_quantile < 0.5 < upper_quantile < 1):
    raise ValueError("Use lower_quantile between 0 and 0.5 and upper_quantile between 0.5 and 1.")
if not math.isclose(lower_quantile, 1 - upper_quantile, abs_tol=1e-12):
    warnings.warn("Tail definitions are asymmetric; reporting defaults use 0.05 and 0.95.")
if minimum_group_n < 20 or minimum_events < 10:
    raise ValueError("Use at least 20 participants per tail and at least 10 events per binary model.")
if minimum_reporting_n < 10:
    raise ValueError("minimum_reporting_n must be at least 10 for aggregate disclosure control.")
if cox_penalizer != 0:
    raise ValueError(
        "The reporting analysis requires cox_penalizer=0 so pairwise reparameterization "
        "does not change the fitted estimand. Use a separately labeled sensitivity notebook for penalization."
    )

private_output = output_root / "01_private"
table_output = output_root / "02_tables"
figure_output = output_root / "03_figures"
extract_output = output_root / "04_restricted_extract"
for directory in (private_output, table_output, figure_output, extract_output):
    directory.mkdir(parents=True, exist_ok=True)

CLOCKS = {
    "retinal": ("z_retinal_acceleration", "Retinal"),
    "horvath": ("z_horvath_acceleration", "Horvath"),
    "hannum": ("z_hannum_acceleration", "Hannum"),
}
COMBINED_KEY = "combined_three_clock"
DISEASES = {
    "diabetes": "Diabetes",
    "hypertension": "Hypertension",
    "heart_disease": "Heart disease",
    "stroke": "Stroke",
    "arthritis_any": "Arthritis",
    "osteoporosis": "Osteoporosis",
    "asthma_or_copd": "Asthma or COPD",
    "cancer": "Cancer",
    "low_back_pain": "Low back pain",
}
GROUP_ORDER = ["decelerated", "middle", "rapid"]
CONTRASTS = {
    "rapid_vs_decelerated": np.array([0.0, 1.0]),
    "rapid_vs_middle": np.array([-1.0, 1.0]),
    "decelerated_vs_middle": np.array([-1.0, 0.0]),
}
COLORS = {
    "retinal": "#2F5597",
    "horvath": "#D97706",
    "hannum": "#009E73",
    COMBINED_KEY: "#7C3AED",
    "decelerated": "#2F5597",
    "middle": "#9E9E9E",
    "rapid": "#C53A32",
}

# COMMAND ----------

# MAGIC %md
# MAGIC ## Shared validation, transformations, and inference helpers

# COMMAND ----------


def require_columns(frame: pd.DataFrame, columns, label: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def identifiers(series: pd.Series) -> pd.Series:
    values = series.astype("string").str.strip()
    return values.where(values.str.fullmatch(r"\d{7}", na=False))


def numeric(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    missing = {"", "-8", "-77771", "-77772", "-88880", "-88888", "-99991", "-99993", "-99999"}
    return pd.to_numeric(text.mask(text.isin(missing)), errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )


def binary(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip().str.upper().str.replace(r"\.0$", "", regex=True)
    return text.map(
        {
            "1": 1.0,
            "Y": 1.0,
            "YES": 1.0,
            "TRUE": 1.0,
            "T": 1.0,
            "0": 0.0,
            "2": 0.0,
            "N": 0.0,
            "NO": 0.0,
            "FALSE": 0.0,
            "F": 0.0,
        }
    ).astype(float)


def normalize_sex(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip().str.lower()
    result = pd.Series(np.nan, index=series.index, dtype=float)
    result.loc[text.isin({"0", "1", "m", "male", "man", "men"})] = 0.0
    result.loc[text.isin({"2", "f", "female", "woman", "women"})] = 1.0
    return result


def parse_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(
        series.astype("string").str.strip().replace("", pd.NA),
        errors="coerce",
        format="mixed",
    )


def normalize_death(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip().str.lower()
    missing = text.isna() | text.isin({"", "<na>", "nan", "-8", "-9"})
    yes = text.isin({"1", "yes", "y", "true", "dead", "deceased"})
    no = text.isin({"0", "2", "no", "n", "false", "alive", "living"})
    unknown = ~(missing | yes | no)
    if unknown.any():
        raise ValueError("Unrecognized death encoding: " + str(text.loc[unknown].value_counts().head().to_dict()))
    result = pd.Series(pd.NA, index=series.index, dtype="Int64")
    result.loc[yes] = 1
    result.loc[no] = 0
    return result


def stable_first(series: pd.Series):
    observed = series.dropna()
    return observed.iloc[0] if len(observed) else np.nan


def reportable_count(value: int) -> float:
    value = int(value)
    return float(value) if value == 0 or value >= minimum_reporting_n else np.nan


def write_aggregate(frame: pd.DataFrame, stem: str) -> Path:
    path = table_output / f"{stem}.csv"
    frame.to_csv(path, index=False)
    print("Wrote:", path)
    return path


def write_private(frame: pd.DataFrame, stem: str) -> Path:
    path = private_output / f"{stem}.parquet"
    frame.to_parquet(path, index=False)
    print("Wrote governed private output:", path)
    return path


def first_existing(columns, candidates):
    return next((column for column in candidates if column in columns), None)


def make_extreme_groups(
    values: pd.Series,
    lower: float = 0.05,
    upper: float = 0.95,
) -> tuple[pd.Series, dict]:
    values = pd.to_numeric(values, errors="coerce")
    observed = values.dropna()
    if observed.nunique() < 20:
        raise ValueError("Acceleration score has fewer than 20 unique observed values.")
    low = float(observed.quantile(lower))
    high = float(observed.quantile(upper))
    if not np.isfinite(low) or not np.isfinite(high) or low >= high:
        raise ValueError("Acceleration quantiles are invalid or tied.")
    group = pd.Series(pd.NA, index=values.index, dtype="string")
    group.loc[values.lt(low)] = "decelerated"
    group.loc[values.gt(high)] = "rapid"
    group.loc[values.between(low, high, inclusive="both")] = "middle"
    counts = group.value_counts()
    details = {
        "lower_quantile": lower,
        "upper_quantile": upper,
        "lower_threshold": low,
        "upper_threshold": high,
        "n_nonmissing": int(values.notna().sum()),
        "n_decelerated": int(counts.get("decelerated", 0)),
        "n_middle": int(counts.get("middle", 0)),
        "n_rapid": int(counts.get("rapid", 0)),
    }
    return group, details


def benjamini_hochberg(
    frame: pd.DataFrame,
    family_columns: list[str],
    p_column: str = "p_value",
    q_column: str = "q_value",
) -> pd.DataFrame:
    result = frame.copy()
    result[q_column] = np.nan
    if result.empty:
        return result
    grouped = result.groupby(family_columns, dropna=False, sort=False).groups
    for indices in grouped.values():
        p = pd.to_numeric(result.loc[indices, p_column], errors="coerce")
        valid = p.notna()
        if valid.any():
            result.loc[p.index[valid], q_column] = multipletests(p.loc[valid], method="fdr_bh")[1]
    return result


def model_covariates(frame: pd.DataFrame, include_followup: bool = False) -> tuple[pd.DataFrame, list[str]]:
    work = frame.copy()
    work["chronological_age_z"] = (
        work["chronological_age"] - work["chronological_age"].mean()
    ) / work["chronological_age"].std(ddof=1)
    work["chronological_age_z_sq"] = work["chronological_age_z"] ** 2
    terms = ["chronological_age_z", "chronological_age_z_sq", "sex_female"]
    if "smoking_status" in work and work["smoking_status"].notna().any():
        work["smoking_status"] = work["smoking_status"].astype("string").fillna("Missing")
        if work["smoking_status"].nunique(dropna=True) > 1:
            terms.append("C(smoking_status)")
    if include_bmi and "bmi" in work and work["bmi"].notna().sum() >= max(100, int(0.5 * len(work))):
        work["bmi_z"] = (work["bmi"] - work["bmi"].mean()) / work["bmi"].std(ddof=1)
        terms.append("bmi_z")
    if include_followup:
        work["followup_interval_z"] = (
            work["followup_interval_years"] - work["followup_interval_years"].mean()
        ) / work["followup_interval_years"].std(ddof=1)
        terms.append("followup_interval_z")
        if "baseline_disease_burden" in work:
            work["baseline_disease_burden_z"] = (
                work["baseline_disease_burden"] - work["baseline_disease_burden"].mean()
            ) / work["baseline_disease_burden"].std(ddof=1)
            terms.append("baseline_disease_burden_z")
    return work, terms


def group_design(frame: pd.DataFrame, group_column: str) -> pd.DataFrame:
    work = frame.copy()
    group = work[group_column].astype("string")
    work["group_middle"] = group.eq("middle").astype(float)
    work["group_rapid"] = group.eq("rapid").astype(float)
    return work


def contrast_rows_from_glm(
    fit,
    score: str,
    stage: str,
    outcome: str,
    outcome_label: str,
    effect_type: str,
) -> list[dict]:
    names = list(fit.params.index)
    middle_index = names.index("group_middle")
    rapid_index = names.index("group_rapid")
    rows = []
    for contrast, pair_weights in CONTRASTS.items():
        weights = np.zeros(len(names), dtype=float)
        weights[middle_index], weights[rapid_index] = pair_weights
        test = fit.t_test(weights)
        coefficient = float(np.asarray(test.effect).reshape(-1)[0])
        se = float(np.asarray(test.sd).reshape(-1)[0])
        p_value = float(np.asarray(test.pvalue).reshape(-1)[0])
        rows.append(
            {
                "stage": stage,
                "outcome": outcome,
                "outcome_label": outcome_label,
                "score": score,
                "contrast": contrast,
                "n": int(fit.nobs),
                "events": np.nan,
                "coefficient": coefficient,
                "se": se,
                "effect_ratio": float(np.exp(coefficient)),
                "ci_low": float(np.exp(coefficient - 1.96 * se)),
                "ci_high": float(np.exp(coefficient + 1.96 * se)),
                "p_value": p_value,
                "effect_type": effect_type,
                "status": "ok",
            }
        )
    return rows


def fit_group_glm(
    frame: pd.DataFrame,
    group_column: str,
    outcome: str,
    score: str,
    stage: str,
    outcome_label: str,
    family,
    effect_type: str,
    *,
    include_followup: bool = False,
    offset: pd.Series | None = None,
) -> list[dict]:
    work, terms = model_covariates(frame, include_followup=include_followup)
    work = group_design(work, group_column)
    required = [outcome, group_column, "chronological_age_z", "sex_female", "group_middle", "group_rapid"]
    if "bmi_z" in terms:
        required.append("bmi_z")
    if include_followup:
        required.append("followup_interval_z")
        if "baseline_disease_burden_z" in terms:
            required.append("baseline_disease_burden_z")
    work = work.dropna(subset=required).copy()
    counts = work[group_column].value_counts()
    if any(int(counts.get(group, 0)) < minimum_group_n for group in ("decelerated", "rapid")):
        raise ValueError("One or both extreme groups are below minimum_group_n.")
    if isinstance(family, sm.families.Binomial):
        events = int(work[outcome].sum())
        if min(events, len(work) - events) < minimum_events:
            raise ValueError("Binary outcome has too few events or non-events.")
    formula = outcome + " ~ " + " + ".join(["group_middle", "group_rapid", *terms])
    fit_offset = None
    if offset is not None:
        fit_offset = pd.to_numeric(offset.reindex(work.index), errors="coerce")
        valid = fit_offset.notna() & np.isfinite(fit_offset)
        work = work.loc[valid].copy()
        fit_offset = fit_offset.loc[valid]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = smf.glm(
            formula,
            data=work,
            family=family,
            offset=fit_offset,
            missing="raise",
        ).fit(cov_type="HC3", maxiter=200, tol=1e-10)
    warning_text = " | ".join(str(item.message) for item in caught)
    if not fit.converged or "separation" in warning_text.lower():
        raise ValueError("Model did not converge cleanly: " + warning_text)
    rows = contrast_rows_from_glm(fit, score, stage, outcome, outcome_label, effect_type)
    if isinstance(family, sm.families.Binomial):
        for row in rows:
            row["events"] = int(work[outcome].sum())
    for row in rows:
        row["formula"] = formula
        row["covariance"] = "HC3"
        row["warning"] = warning_text
    return rows


def fit_group_cox(
    frame: pd.DataFrame,
    group_column: str,
    score: str,
) -> list[dict]:
    work, terms = model_covariates(frame)
    work = group_design(work, group_column)
    required = [
        "followup_years",
        "event",
        group_column,
        "chronological_age_z",
        "sex_female",
        "group_middle",
        "group_rapid",
    ]
    if "bmi_z" in terms:
        required.append("bmi_z")
    work = work.dropna(subset=required).copy()
    counts = work[group_column].value_counts()
    if any(int(counts.get(group, 0)) < minimum_group_n for group in ("decelerated", "rapid")):
        raise ValueError("One or both extreme groups are below minimum_group_n.")
    if int(work["event"].sum()) < minimum_events:
        raise ValueError("Mortality cohort has too few deaths.")
    if any(int(work.loc[work[group_column].eq(group), "event"].sum()) == 0 for group in GROUP_ORDER):
        raise ValueError("At least one acceleration group has no deaths.")
    base_model_columns = [
        "followup_years",
        "event",
        "chronological_age_z",
        "chronological_age_z_sq",
        "sex_female",
    ]
    if "bmi_z" in terms:
        base_model_columns.append("bmi_z")
    if "C(smoking_status)" in terms:
        base_model_columns.append("smoking_status")
    # Reparameterize the same three-level model so each pairwise coefficient has
    # the robust standard error reported directly by lifelines. This avoids using
    # the model-based variance matrix for a contrast when robust=True.
    specifications = {
        "rapid_vs_decelerated": ("group_rapid", ["group_middle", "group_rapid"]),
        "rapid_vs_middle": ("group_rapid", ["group_decelerated", "group_rapid"]),
        "decelerated_vs_middle": ("group_decelerated", ["group_decelerated", "group_rapid"]),
    }
    work["group_decelerated"] = work[group_column].astype("string").eq("decelerated").astype(float)
    rows = []
    for contrast, (target_term, group_terms) in specifications.items():
        formula = " + ".join([*group_terms, *terms])
        model_columns = [*base_model_columns, *group_terms]
        cox = CoxPHFitter(penalizer=cox_penalizer)
        cox.fit(
            work[model_columns],
            duration_col="followup_years",
            event_col="event",
            formula=formula,
            robust=True,
            show_progress=False,
        )
        coefficient = float(cox.summary.loc[target_term, "coef"])
        se = float(cox.summary.loc[target_term, "se(coef)"])
        p_value = float(cox.summary.loc[target_term, "p"])
        rows.append(
            {
                "stage": "mortality",
                "outcome": "all_cause_mortality",
                "outcome_label": "All-cause mortality",
                "score": score,
                "contrast": contrast,
                "n": len(work),
                "events": int(work["event"].sum()),
                "coefficient": coefficient,
                "se": se,
                "effect_ratio": float(np.exp(coefficient)),
                "ci_low": float(np.exp(coefficient - 1.96 * se)),
                "ci_high": float(np.exp(coefficient + 1.96 * se)),
                "p_value": p_value,
                "effect_type": "hazard ratio",
                "formula": formula,
                "covariance": "lifelines robust sandwich",
                "status": "ok",
            }
        )
    return rows


def safe_fit(label: str, function, audit: list[dict], *args, **kwargs) -> list[dict]:
    try:
        rows = function(*args, **kwargs)
        audit.append({"analysis": label, "status": "ok", "error": ""})
        return rows
    except Exception as error:
        audit.append({"analysis": label, "status": "failed", "error": str(error)})
        print(f"WARNING: {label} failed: {error}")
        if function is fit_group_glm:
            outcome, score, stage, outcome_label, effect_type = (
                args[2],
                args[3],
                args[4],
                args[5],
                args[7],
            )
        elif function is fit_group_cox:
            outcome, score, stage, outcome_label, effect_type = (
                "all_cause_mortality",
                args[2],
                "mortality",
                "All-cause mortality",
                "hazard ratio",
            )
        else:
            return []
        # Failed planned fits remain in the correction family as p=1 rather
        # than silently reducing the multiple-testing denominator.
        return [
            {
                "stage": stage,
                "outcome": outcome,
                "outcome_label": outcome_label,
                "score": score,
                "contrast": contrast,
                "n": np.nan,
                "events": np.nan,
                "coefficient": np.nan,
                "se": np.nan,
                "effect_ratio": np.nan,
                "ci_low": np.nan,
                "ci_high": np.nan,
                "p_value": 1.0,
                "effect_type": effect_type,
                "formula": "",
                "covariance": "",
                "status": "failed",
                "error": str(error),
            }
            for contrast in CONTRASTS
        ]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load the persisted baseline clock table and define extremes
# MAGIC
# MAGIC The clock variables are the existing cross-fitted, age-adjusted,
# MAGIC standardized acceleration scores. No outcome is used to choose thresholds
# MAGIC or weights. The combined score requires all three clocks and gives each
# MAGIC one exactly one-third weight.

# COMMAND ----------

clock_path = private_source / "patient_three_clock_phenotypes_private.parquet"
visit_path = private_source / "participant_visit_covariates_private.parquet"
if not clock_path.is_file():
    raise FileNotFoundError(f"Missing three-clock phenotype table: {clock_path}")
if not visit_path.is_file():
    raise FileNotFoundError(f"Missing participant-visit table: {visit_path}")

baseline = pd.read_parquet(clock_path)
baseline.attrs = {}
require_columns(
    baseline,
    ["participant_id", "chronological_age", *[column for column, _ in CLOCKS.values()]],
    "Three-clock phenotype table",
)
baseline["participant_id"] = identifiers(baseline["participant_id"])
baseline = baseline.dropna(subset=["participant_id"]).copy()
if baseline["participant_id"].duplicated().any():
    raise ValueError("Three-clock phenotype table is not participant-unique.")
baseline["chronological_age"] = numeric(baseline["chronological_age"])
for column, _ in CLOCKS.values():
    baseline[column] = numeric(baseline[column])

if "sex_female" in baseline:
    baseline["sex_female"] = numeric(baseline["sex_female"])
else:
    sex_column = first_existing(baseline.columns, ["sex_labeled", "sex_at_birth", "sex"])
    if sex_column is None:
        raise ValueError("Baseline table has no usable sex variable.")
    baseline["sex_female"] = normalize_sex(baseline[sex_column])

smoking_column = first_existing(baseline.columns, ["smoking_status", "smoking_status_bl"])
baseline["smoking_status"] = (
    baseline[smoking_column].astype("string") if smoking_column else "Unavailable"
)
bmi_column = first_existing(baseline.columns, ["bmi", "body_mass_index", "HWT_DBMI_COM"])
baseline["bmi"] = numeric(baseline[bmi_column]) if bmi_column else np.nan

missing_diseases = sorted(
    disease
    for disease in DISEASES
    if disease not in baseline.columns and disease + "_binary" not in baseline.columns
)
if missing_diseases:
    raise ValueError(
        "The complete nine-condition baseline burden cannot be built; missing: "
        + str(missing_diseases)
    )
for disease in DISEASES:
    saved_binary = disease + "_binary"
    baseline["d_" + disease] = (
        numeric(baseline[saved_binary]) if saved_binary in baseline else binary(baseline[disease])
    )
baseline_disease_columns = ["d_" + disease for disease in DISEASES]
baseline["baseline_disease_burden"] = baseline[baseline_disease_columns].sum(
    axis=1, min_count=len(DISEASES)
)
baseline["baseline_diseases_observed"] = baseline[baseline_disease_columns].notna().sum(axis=1)

baseline["combined_three_clock_score"] = baseline[
    [column for column, _ in CLOCKS.values()]
].mean(axis=1, skipna=False)
combined_mean = float(baseline["combined_three_clock_score"].mean())
combined_sd = float(baseline["combined_three_clock_score"].std(ddof=1))
baseline["combined_three_clock_score"] = (
    baseline["combined_three_clock_score"] - combined_mean
) / combined_sd

score_columns = {key: column for key, (column, _) in CLOCKS.items()}
score_columns[COMBINED_KEY] = "combined_three_clock_score"
score_labels = {key: label for key, (_, label) in CLOCKS.items()}
score_labels[COMBINED_KEY] = "Equal-weight combined"

threshold_rows = []
for score, column in score_columns.items():
    group_column = f"group_{score}"
    baseline[group_column], details = make_extreme_groups(
        baseline[column], lower_quantile, upper_quantile
    )
    details.update(
        {
            "score": score,
            "score_label": score_labels[score],
            "source_column": column,
            "tail_rule": "value < lower threshold; value > upper threshold; ties remain middle",
        }
    )
    threshold_rows.append(details)
    if min(details["n_decelerated"], details["n_rapid"]) < minimum_group_n:
        raise ValueError(f"{score} has fewer than minimum_group_n participants in a tail.")

thresholds = pd.DataFrame(threshold_rows)
write_aggregate(thresholds, "clock_extreme_thresholds")

core_group_columns = [f"group_{score}" for score in CLOCKS]
baseline["n_rapid_clocks"] = baseline[core_group_columns].eq("rapid").sum(axis=1)
baseline["n_decelerated_clocks"] = baseline[core_group_columns].eq("decelerated").sum(axis=1)
overlap_rows = []
for first_index, first in enumerate(CLOCKS):
    for second in list(CLOCKS)[first_index + 1 :]:
        for tail in ("rapid", "decelerated"):
            first_members = baseline[f"group_{first}"].eq(tail)
            second_members = baseline[f"group_{second}"].eq(tail)
            intersection = int((first_members & second_members).sum())
            union = int((first_members | second_members).sum())
            displayed_intersection = reportable_count(intersection)
            overlap_rows.append(
                {
                    "first_score": first,
                    "second_score": second,
                    "tail": tail,
                    "first_n": int(first_members.sum()),
                    "second_n": int(second_members.sum()),
                    "intersection_n": displayed_intersection,
                    "union_n": union,
                    "jaccard_overlap": (
                        intersection / union
                        if union and np.isfinite(displayed_intersection)
                        else np.nan
                    ),
                    "small_intersection_suppressed": bool(
                        0 < intersection < minimum_reporting_n
                    ),
                }
            )
write_aggregate(pd.DataFrame(overlap_rows), "clock_extreme_overlap")
pattern_counts = (
    baseline[core_group_columns]
    .fillna("missing")
    .value_counts(dropna=False)
    .rename("n")
    .reset_index()
)
small_patterns = pattern_counts["n"].lt(minimum_reporting_n)
reportable_patterns = pattern_counts.loc[~small_patterns].copy()
if small_patterns.any():
    reportable_patterns = pd.concat(
        [
            reportable_patterns,
            pd.DataFrame(
                [
                    {
                        **{column: "suppressed" for column in core_group_columns},
                        "n": reportable_count(
                            int(pattern_counts.loc[small_patterns, "n"].sum())
                        ),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
write_aggregate(reportable_patterns, "clock_extreme_group_patterns")

private_columns = [
    "participant_id",
    "chronological_age",
    *score_columns.values(),
    *[f"group_{score}" for score in score_columns],
    "n_rapid_clocks",
    "n_decelerated_clocks",
    "baseline_disease_burden",
    *baseline_disease_columns,
]
write_private(baseline[private_columns], "clock_extreme_groups_private")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Baseline burden and disease-specific prevalence
# MAGIC
# MAGIC Count ratios use a negative-binomial GLM with HC3 covariance. Disease-
# MAGIC specific odds ratios are secondary and are corrected as one prevalence
# MAGIC family. Models adjust for chronological age (linear and quadratic), sex,
# MAGIC smoking when informative, and BMI when requested and sufficiently observed.

# COMMAND ----------

audit = []
association_rows = []
for score in score_columns:
    group_column = f"group_{score}"
    burden_frame = baseline.dropna(subset=["baseline_disease_burden", group_column]).copy()
    association_rows.extend(
        safe_fit(
            f"baseline burden: {score}",
            fit_group_glm,
            audit,
            burden_frame,
            group_column,
            "baseline_disease_burden",
            score,
            "baseline_burden",
            "Nine-condition baseline burden",
            sm.families.NegativeBinomial(alpha=1.0),
            "count ratio",
        )
    )
    for disease, disease_label in DISEASES.items():
        outcome = "d_" + disease
        disease_frame = baseline.dropna(subset=[outcome, group_column]).copy()
        association_rows.extend(
            safe_fit(
                f"baseline prevalence: {score}: {disease}",
                fit_group_glm,
                audit,
                disease_frame,
                group_column,
                outcome,
                score,
                "prevalence",
                disease_label,
                sm.families.Binomial(),
                "odds ratio",
            )
        )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Fixed-visit disease accumulation
# MAGIC
# MAGIC New conditions are counted across the same nine conditions among people
# MAGIC observed at baseline and F1. The count model uses the number of conditions
# MAGIC still at risk at baseline as an offset and adjusts for observed follow-up
# MAGIC interval. Exact onset dates are unavailable, so this is not disease-event
# MAGIC survival analysis.

# COMMAND ----------

visits = pd.read_parquet(visit_path)
visits.attrs = {}
require_columns(visits, ["participant_id", "visit"], "Participant-visit table")
visits["participant_id"] = identifiers(visits["participant_id"])
visits["visit"] = visits["visit"].astype("string").str.strip().str.upper().replace({"FUP1": "F1"})
followup = visits.loc[visits["visit"].eq("F1")].copy()
if followup["participant_id"].duplicated().any():
    raise ValueError("Participant-visit table has duplicate F1 participant IDs.")
missing_followup = sorted(set(DISEASES) - set(followup.columns))
if missing_followup:
    raise ValueError("F1 table is missing prespecified diseases: " + str(missing_followup))
for disease in DISEASES:
    followup["f_" + disease] = binary(followup[disease])

followup_age_column = first_existing(followup.columns, ["chronological_age", "age_at_fundus_years"])
if followup_age_column is None:
    raise ValueError("F1 table has no chronological age for the follow-up interval.")
followup["chronological_age_f1"] = numeric(followup[followup_age_column])

longitudinal = baseline.merge(
    followup[
        ["participant_id", "chronological_age_f1", *["f_" + disease for disease in DISEASES]]
    ],
    on="participant_id",
    how="inner",
    validate="one_to_one",
)
longitudinal["followup_interval_years"] = (
    longitudinal["chronological_age_f1"] - longitudinal["chronological_age"]
)
new_columns = []
for disease in DISEASES:
    new_column = "incident_" + disease
    baseline_column = "d_" + disease
    followup_column = "f_" + disease
    longitudinal[new_column] = np.where(
        longitudinal[[baseline_column, followup_column]].notna().all(axis=1),
        (
            longitudinal[baseline_column].eq(0)
            & longitudinal[followup_column].eq(1)
        ).astype(float),
        np.nan,
    )
    new_columns.append(new_column)
longitudinal["complete_disease_pairs"] = longitudinal[
    [*baseline_disease_columns, *["f_" + disease for disease in DISEASES]]
].notna().sum(axis=1)
longitudinal["at_risk_disease_count"] = len(DISEASES) - longitudinal["baseline_disease_burden"]
longitudinal["new_disease_count"] = longitudinal[new_columns].sum(
    axis=1, min_count=len(DISEASES)
)
longitudinal["incident_multimorbidity"] = np.where(
    longitudinal["new_disease_count"].notna(),
    longitudinal["new_disease_count"].ge(2).astype(float),
    np.nan,
)
longitudinal = longitudinal.loc[
    longitudinal["complete_disease_pairs"].eq(2 * len(DISEASES))
    & longitudinal["followup_interval_years"].between(0.25, 15)
].copy()

for score in score_columns:
    group_column = f"group_{score}"
    count_frame = longitudinal.loc[longitudinal["at_risk_disease_count"].gt(0)].copy()
    offset = np.log(count_frame["at_risk_disease_count"].astype(float))
    association_rows.extend(
        safe_fit(
            f"new disease count: {score}",
            fit_group_glm,
            audit,
            count_frame,
            group_column,
            "new_disease_count",
            score,
            "incident_burden",
            "New-condition accumulation",
            sm.families.NegativeBinomial(alpha=1.0),
            "count ratio",
            include_followup=True,
            offset=offset,
        )
    )
    association_rows.extend(
        safe_fit(
            f"incident multimorbidity: {score}",
            fit_group_glm,
            audit,
            longitudinal,
            group_column,
            "incident_multimorbidity",
            score,
            "incident_multimorbidity",
            "Two or more new conditions",
            sm.families.Binomial(),
            "odds ratio",
            include_followup=True,
        )
    )
    for disease, disease_label in DISEASES.items():
        outcome = "incident_" + disease
        at_risk = longitudinal.loc[longitudinal["d_" + disease].eq(0)].copy()
        association_rows.extend(
            safe_fit(
                f"incident disease: {score}: {disease}",
                fit_group_glm,
                audit,
                at_risk,
                group_column,
                outcome,
                score,
                "incidence",
                disease_label,
                sm.families.Binomial(),
                "odds ratio",
                include_followup=True,
            )
        )

write_private(
    longitudinal[
        [
            "participant_id",
            "followup_interval_years",
            "baseline_disease_burden",
            "at_risk_disease_count",
            "new_disease_count",
            "incident_multimorbidity",
            *new_columns,
            *[f"group_{score}" for score in score_columns],
        ]
    ],
    "clock_extreme_longitudinal_disease_private",
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## All-cause mortality
# MAGIC
# MAGIC Time zero is the released CLSA baseline date. Deaths use the released death
# MAGIC date; other participants are censored at last known status. Cox models use
# MAGIC the same three-category groups and covariates as the burden analyses. The
# MAGIC combined-score Kaplan–Meier plot is unadjusted and descriptive.

# COMMAND ----------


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
            while block := source.read(1024 * 1024):
                target.write(block)
        if temporary.stat().st_size != info.file_size:
            raise IOError("Mortality CSV extraction size check failed.")
        temporary.replace(destination)
    return destination


mortality_csv = extract_exact_member(mortality_archive_path, mortality_member_path)
mortality_raw = pd.read_csv(mortality_csv, dtype="string", low_memory=False)
require_columns(mortality_raw, ["entity_id", "death", "date_death", "clsa_baseline_date"], "Mortality release")
censor_column = first_existing(
    mortality_raw.columns,
    ["clsa_status_last_known_date", "clsa_status_date", "clsa_last_known"],
)
if censor_column is None:
    raise ValueError("Mortality release has no supported last-known-status date.")
mortality = pd.DataFrame(
    {
        "participant_id": identifiers(mortality_raw["entity_id"]),
        "event": normalize_death(mortality_raw["death"]),
        "death_date": parse_date(mortality_raw["date_death"]),
        "censor_date": parse_date(mortality_raw[censor_column]),
        "index_date": parse_date(mortality_raw["clsa_baseline_date"]),
    }
).dropna(subset=["participant_id"])
mortality = mortality.drop_duplicates("participant_id", keep="last")
mortality["end_date"] = mortality["censor_date"]
mortality.loc[mortality["event"].eq(1), "end_date"] = mortality.loc[
    mortality["event"].eq(1), "death_date"
]
mortality["followup_years"] = (
    mortality["end_date"] - mortality["index_date"]
).dt.total_seconds() / (365.25 * 24 * 60 * 60)
mortality = mortality.loc[
    mortality["event"].notna()
    & mortality["index_date"].notna()
    & mortality["end_date"].notna()
    & mortality["followup_years"].gt(0)
].copy()
mortality["event"] = mortality["event"].astype(int)

survival = baseline.merge(
    mortality[["participant_id", "followup_years", "event"]],
    on="participant_id",
    how="inner",
    validate="one_to_one",
)
for score in score_columns:
    association_rows.extend(
        safe_fit(
            f"all-cause mortality: {score}",
            fit_group_cox,
            audit,
            survival,
            f"group_{score}",
            score,
        )
    )

write_private(
    survival[
        [
            "participant_id",
            "followup_years",
            "event",
            *[f"group_{score}" for score in score_columns],
        ]
    ],
    "clock_extreme_mortality_private",
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Multiplicity correction, descriptive tables, and figures
# MAGIC
# MAGIC BH correction is applied separately within baseline burden, mortality,
# MAGIC incident burden, incident multimorbidity, prevalence, and incidence. Within
# MAGIC each stage, all clocks and all three planned contrasts belong to the same
# MAGIC family. The rapid-versus-decelerated contrast is primary; the others explain
# MAGIC which tail drives a result.

# COMMAND ----------

associations = pd.DataFrame(association_rows)
if associations.empty:
    raise RuntimeError("No planned association model completed successfully; inspect the audit.")
associations = benjamini_hochberg(associations, ["stage"])
associations["score_label"] = associations["score"].map(score_labels)
associations["primary_contrast"] = associations["contrast"].eq("rapid_vs_decelerated")
write_aggregate(associations, "clock_extreme_associations")
write_aggregate(pd.DataFrame(audit), "clock_extreme_analysis_audit")

descriptive_rows = []
for score in score_columns:
    group_column = f"group_{score}"
    for group in GROUP_ORDER:
        base_group = baseline.loc[baseline[group_column].eq(group)]
        long_group = longitudinal.loc[longitudinal[group_column].eq(group)]
        survival_group = survival.loc[survival[group_column].eq(group)]
        death_count = int(survival_group["event"].sum())
        displayed_deaths = reportable_count(death_count)
        descriptive_rows.append(
            {
                "score": score,
                "score_label": score_labels[score],
                "group": group,
                "n_baseline": len(base_group),
                "mean_baseline_burden": base_group["baseline_disease_burden"].mean(),
                "n_longitudinal": len(long_group),
                "mean_new_disease_count": long_group["new_disease_count"].mean(),
                "n_mortality": len(survival_group),
                "deaths": displayed_deaths,
                "crude_death_percent": (
                    100 * survival_group["event"].mean()
                    if len(survival_group) and np.isfinite(displayed_deaths)
                    else np.nan
                ),
                "small_death_count_suppressed": bool(
                    0 < death_count < minimum_reporting_n
                ),
                "median_followup_years": survival_group["followup_years"].median(),
            }
        )
descriptive = pd.DataFrame(descriptive_rows)
write_aggregate(descriptive, "clock_extreme_descriptive_summary")


def forest_plot(frame: pd.DataFrame, stages: list[str], title: str, filename: str) -> None:
    plot = frame.loc[
        frame["stage"].isin(stages)
        & frame["contrast"].eq("rapid_vs_decelerated")
        & frame["status"].eq("ok")
    ].copy()
    if plot.empty:
        return
    stage_order = {stage: index for index, stage in enumerate(stages)}
    score_order = {score: index for index, score in enumerate(score_columns)}
    plot["stage_order"] = plot["stage"].map(stage_order)
    plot["score_order"] = plot["score"].map(score_order)
    plot = plot.sort_values(["stage_order", "score_order"]).reset_index(drop=True)
    y = np.arange(len(plot))[::-1]
    fig, ax = plt.subplots(figsize=(8.5, max(3.8, 0.52 * len(plot) + 1.4)))
    for index, row in plot.iterrows():
        position = y[index]
        ax.errorbar(
            row["effect_ratio"],
            position,
            xerr=[[row["effect_ratio"] - row["ci_low"]], [row["ci_high"] - row["effect_ratio"]]],
            fmt="o",
            color=COLORS[row["score"]],
            capsize=3,
            markersize=7,
        )
    labels = [
        f"{row.score_label} — {row.outcome_label}"
        + (" *" if pd.notna(row.q_value) and row.q_value < 0.05 else "")
        for row in plot.itertuples()
    ]
    ax.set_yticks(y, labels)
    ax.axvline(1.0, color="#555555", linewidth=1, linestyle="--")
    ax.set_xscale("log")
    ax.set_xlabel("Adjusted effect ratio, rapid vs decelerated (95% CI)")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="x", alpha=0.2)
    ax.text(0.01, -0.14, "* BH q < 0.05 within analysis family", transform=ax.transAxes, fontsize=9)
    fig.tight_layout()
    path = figure_output / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print("Wrote:", path)


forest_plot(
    associations,
    ["baseline_burden", "incident_burden", "incident_multimorbidity"],
    "Disease burden in rapid versus decelerated aging groups",
    "clock_extreme_disease_burden_forest.png",
)
forest_plot(
    associations,
    ["mortality"],
    "All-cause mortality in rapid versus decelerated aging groups",
    "clock_extreme_mortality_forest.png",
)

combined_group = f"group_{COMBINED_KEY}"
km_data = survival.dropna(subset=[combined_group, "followup_years", "event"]).copy()
if not km_data.empty:
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    maximum_display = min(10.0, float(km_data["followup_years"].quantile(0.99)))
    for group in GROUP_ORDER:
        subset = km_data.loc[km_data[combined_group].eq(group)]
        if subset.empty:
            continue
        KaplanMeierFitter(label=f"{group.title()} (n={len(subset):,})").fit(
            subset["followup_years"], subset["event"]
        ).plot_survival_function(ax=ax, ci_show=True, color=COLORS[group])
    ax.set_xlim(0, maximum_display)
    ax.set_ylim(0.80, 1.005)
    ax.set_xlabel("Years since CLSA baseline")
    ax.set_ylabel("Observed survival probability")
    ax.set_title("Equal-weight combined clock extremes", loc="left", fontweight="bold")
    ax.text(
        0.01,
        0.02,
        "Unadjusted descriptive curves; use the adjusted Cox table for inference.",
        transform=ax.transAxes,
        fontsize=9,
    )
    ax.grid(alpha=0.2)
    fig.tight_layout()
    path = figure_output / "combined_clock_extremes_kaplan_meier.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print("Wrote:", path)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run manifest and interpretation guardrails

# COMMAND ----------

manifest = {
    "analysis": "clock acceleration extremes and disease/mortality associations",
    "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
    "inputs": {
        "clock_table": str(clock_path),
        "clock_table_sha256": sha256(clock_path),
        "visit_table": str(visit_path),
        "visit_table_sha256": sha256(visit_path),
        "mortality_archive": str(mortality_archive_path),
        "mortality_member": mortality_member_path,
        "mortality_censor_column": censor_column,
    },
    "extreme_definition": {
        "lower_quantile": lower_quantile,
        "upper_quantile": upper_quantile,
        "strict_inequalities": True,
        "combined_score": "equal-weight mean of persisted retinal, Horvath, and Hannum z acceleration scores; complete cases only; standardized once before quantiles",
        "outcome_used_to_define_score_or_threshold": False,
    },
    "adjustment": {
        "core": ["chronological age", "chronological age squared", "sex"],
        "smoking": "included when informative",
        "bmi": "included when requested and at least half of the model cohort and 100 participants have values",
        "incident_models": "also adjusted for baseline disease burden and follow-up interval; count model offsets by conditions at risk",
    },
    "multiplicity": "Benjamini-Hochberg within each stage across all clocks and three planned contrasts; failed planned fits remain in the family as p=1",
    "minimum_aggregate_reporting_count": minimum_reporting_n,
    "primary_contrast": "rapid_vs_decelerated",
    "secondary_contrasts": ["rapid_vs_middle", "decelerated_vs_middle"],
    "diseases": DISEASES,
    "software": {
        package: importlib.metadata.version(package)
        for package in ["numpy", "pandas", "scipy", "statsmodels", "lifelines", "matplotlib", "pyarrow"]
    },
    "python": platform.python_version(),
    "limitations": [
        "The 5% cut points are exploratory operational definitions, not validated clinical thresholds.",
        "Acceleration scores are estimated measures; upstream estimation uncertainty is not propagated.",
        "The combined score uses equal weights and complete cases and is not an outcome-trained risk score.",
        "Extreme-group analyses discard information and may be unstable when deaths or incident diseases are sparse.",
        "Disease onset dates are unavailable; F1 incidence is fixed-visit accumulation rather than event-time incidence.",
        "Residual confounding, selection, missingness, and measurement error can remain after covariate adjustment.",
        "Kaplan-Meier curves are unadjusted and descriptive; inferential estimates come from adjusted Cox models.",
    ],
    "procedural_reference": "Kassis T, Agarwal V, He Y, Patel D, Brueckner AM. Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents. arXiv:2609.00065. https://doi.org/10.48550/arXiv.2609.00065",
}
manifest_path = output_root / "analysis_manifest.json"
manifest_path.write_text(json.dumps(manifest, indent=2))
print("Wrote:", manifest_path)

primary = associations.loc[associations["primary_contrast"]].sort_values(
    ["stage", "q_value", "score"], na_position="last"
)
display(primary) if "display" in globals() else print(primary.to_string(index=False))

# MAGIC %md
# MAGIC ### Interpretation
# MAGIC
# MAGIC - An effect ratio above 1 means the rapid group has greater burden, odds,
# MAGIC   or mortality hazard than the decelerated group; below 1 means less.
# MAGIC - The 95% confidence interval describes precision. The BH q value addresses
# MAGIC   the planned family of tests; do not label a result robust from nominal
# MAGIC   `p < 0.05` alone.
# MAGIC - Compare rapid versus middle and decelerated versus middle before claiming
# MAGIC   a monotonic gradient. A significant tail-to-tail contrast can be driven by
# MAGIC   only one extreme.
# MAGIC - A combined-score result means concordant acceleration across the three
# MAGIC   equally weighted measures is associated with the outcome. It does not mean
# MAGIC   the three clocks independently contribute, nor that the score is calibrated
# MAGIC   for individual clinical prediction.
# MAGIC
# MAGIC Procedural reference: Kassis T, Agarwal V, He Y, Patel D, Brueckner AM.
# MAGIC *Scientific Agent Skills: A Library of Procedural Knowledge for Research
# MAGIC Agents*. arXiv:2609.00065. https://doi.org/10.48550/arXiv.2609.00065
