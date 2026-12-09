"""Standalone CLSA clinical associations: separate clocks, matched cohorts, no age refitting."""

from pathlib import Path
import hashlib
import io
import itertools
import importlib.metadata
import json
import shutil
import tempfile
import warnings
import zipfile

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

METRICS = {
    "retinal": ("z_retinal_acceleration", "Retinal acceleration", "core", "#2F5597"),
    "horvath": ("z_horvath_acceleration", "Horvath acceleration", "core", "#D97706"),
    "hannum": ("z_hannum_acceleration", "Hannum acceleration", "core", "#009E73"),
    "ieaa": ("epigenetic_ieaa", "IEAA", "released", "#CC79A7"),
    "eeaa": ("epigenetic_eeaa", "EEAA", "released", "#56B4E9"),
    "released_residual": (
        "epigenetic_age_acceleration_residual",
        "Released residual acceleration",
        "released",
        "#7C3AED",
    ),
    "released_difference": (
        "epigenetic_age_acceleration_difference",
        "Released acceleration difference",
        "released",
        "#6B7280",
    ),
}
DISEASES = {
    "diabetes": "Diabetes",
    "hypertension": "Hypertension",
    "heart_disease": "Heart disease",
    "cancer": "Cancer",
    "asthma_or_copd": "Asthma or COPD",
    "arthritis_any": "Arthritis",
    "osteoporosis": "Osteoporosis",
    "low_back_pain": "Low back pain",
    "stroke": "Stroke",
}
CORE = ["retinal", "horvath", "hannum"]
MISSING = {
    "",
    "-8",
    "-77771",
    "-77772",
    "-88880",
    "-88888",
    "-99991",
    "-99993",
    "-99999",
}
VERSION = "1.0"


def numeric(series):
    text = series.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    return pd.to_numeric(text.mask(text.isin(MISSING)), errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )


def binary(series):
    """Original CLSA yes/no mapping: 1=yes, 0 or 2=no; unknown remains missing."""
    text = (
        series.astype("string")
        .str.strip()
        .str.upper()
        .str.replace(r"\.0$", "", regex=True)
    )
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


def identifiers(series):
    result = series.astype("string").str.strip()
    if result.isna().any() or result.eq("").any():
        raise ValueError("Missing participant identifiers")
    return result


def json_clean(value):
    if isinstance(value, dict):
        return {str(k): json_clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_clean(v) for v in value]
    if isinstance(value, np.generic):
        return json_clean(value.item())
    if value is pd.NA or isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def publish_bytes(content, path):
    """Finish encoding locally before copying to a Unity Catalog FUSE volume."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="clsa_individual_") as tmp:
        local = Path(tmp) / path.name
        local.write_bytes(content)
        shutil.copyfile(local, path)


def write_csv(frame, path):
    publish_bytes(frame.to_csv(index=False, float_format="%.12g").encode("utf-8"), path)


def write_json(value, path):
    publish_bytes(
        (
            json.dumps(json_clean(value), indent=2, ensure_ascii=False, allow_nan=False)
            + "\n"
        ).encode("utf-8"),
        path,
    )


def read_private(source, filename, cell):
    """Read a known completed artifact from a folder or the downloaded 01_private ZIP."""
    source = Path(source)
    if source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as archive:
            matches = [
                n for n in archive.namelist() if n.rsplit("/", 1)[-1] == filename
            ]
            if len(matches) != 1:
                raise FileNotFoundError(
                    f"{filename}: expected one member in {source}; found {len(matches)}. Producing epigenetics cell {cell}."
                )
            content = archive.read(matches[0])
        frame = pd.read_parquet(io.BytesIO(content))
        origin = {
            "path": str(source),
            "member": matches[0],
            "sha256": hashlib.sha256(content).hexdigest(),
            "producing_cell": cell,
        }
    else:
        path = source / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}; producing epigenetics cell {cell}. No retinal or DNAm clock will be refitted."
            )
        frame = pd.read_parquet(path)
        origin = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "producing_cell": cell,
        }
    frame.attrs = {}
    return frame, origin


def fdr(frame, group_columns, p_column="p_value", q_column="q_global"):
    """Failed planned tests count as p=1, not as removed hypotheses."""
    frame = frame.copy()
    frame[q_column] = np.nan
    if frame.empty:
        return frame
    by = group_columns[0] if len(group_columns) == 1 else group_columns
    groups = (
        frame.groupby(by, sort=True, dropna=False).groups
        if group_columns
        else {"all": frame.index}
    )
    for indices in groups.values():
        p = (
            pd.to_numeric(frame.loc[indices, p_column], errors="coerce")
            .fillna(1.0)
            .to_numpy()
        )
        if np.any((p < 0) | (p > 1)):
            raise ValueError("Invalid p value")
        frame.loc[indices, q_column] = multipletests(p, method="fdr_bh")[1]
    return frame


class IndividualClockAnalysis:
    def __init__(
        self,
        private_source,
        output_root,
        require_all_released=True,
        minimum_events=30,
        minimum_n=100,
        minimum_reporting_group_n=10,
        *, include_bmi=True,
    ):
        self.source, self.out = Path(private_source), Path(output_root)
        self.require_all_released = bool(require_all_released)
        self.minimum_events, self.minimum_n = int(minimum_events), int(minimum_n)
        self.group_n = int(minimum_reporting_group_n)
        self.include_bmi = include_bmi
        self.sources, self.audit, self.scaling, self.tables = [], [], [], {}
        self.out.mkdir(parents=True, exist_ok=True)

    def load(self):
        d, origin = read_private(
            self.source, "patient_three_clock_phenotypes_private.parquet", 26
        )
        self.sources.append(origin)
        required = {
            "participant_id",
            "chronological_age",
            "n_embedded_images",
            *(METRICS[k][0] for k in CORE),
        }
        missing = required - set(d)
        if missing:
            raise ValueError(
                f"Completed three-clock table lacks {sorted(missing)}; rerun original cell 26. Do not substitute raw ages or RETFound-predicted DNAm ages."
            )
        d["participant_id"] = identifiers(d.participant_id)
        if d.participant_id.duplicated().any():
            raise ValueError("Baseline three-clock table is not participant-unique")
        if "visit" in d and not d.visit.astype("string").str.upper().eq("BL").all():
            raise ValueError("The baseline three-clock table includes non-BL visits")
        d = d.sort_values("participant_id", kind="stable").reset_index(drop=True)
        self.metrics = []
        for key, (source, label, family, color) in METRICS.items():
            if source not in d or numeric(d[source]).notna().sum() < self.minimum_n:
                if key in CORE or self.require_all_released:
                    raise ValueError(
                        f"{label} unavailable in completed cell-26 table ({source}). Released inputs originate in cell 8. Check the saved source rather than deriving a replacement."
                    )
                self.audit.append(
                    {"stage": "coverage", "metric": key, "status": "unavailable_metric"}
                )
                continue
            values = numeric(d[source])
            mean, sd = float(values.mean()), float(values.std(ddof=1))
            if not np.isfinite(sd) or sd <= 0:
                raise ValueError(f"{source} has zero/nonfinite SD")
            # Retinal/Horvath/Hannum retain the exact persisted cell-26 z values.
            # Only the released definitions are standardized, once on baseline participants.
            d["m_" + key] = values if family == "core" else (values - mean) / sd
            if family == "core" and (abs(mean) > 0.02 or abs(sd - 1) > 0.02):
                raise ValueError(
                    f"Persisted {source} is not standardized as expected (mean={mean}, SD={sd})"
                )
            self.scaling.append(
                {
                    "metric": key,
                    "label": label,
                    "source_column": source,
                    "source_n": int(values.notna().sum()),
                    "source_mean": mean,
                    "source_sd": sd,
                    "action": "persisted z values unchanged"
                    if family == "core"
                    else "baseline sample z score",
                    "definition_family": family,
                }
            )
            self.metrics.append(key)
        age = numeric(d.chronological_age)
        self.age_mean, self.age_sd = float(age.mean()), float(age.std(ddof=1))
        if not np.isfinite(self.age_sd) or self.age_sd <= 0:
            raise ValueError("Invalid chronological age SD")
        d["age_z"] = (age - self.age_mean) / self.age_sd
        d["age_z_sq"] = d.age_z**2
        count = numeric(d.n_embedded_images)
        if count.dropna().lt(0).any():
            raise ValueError("Negative image counts")
        d["log_n_embedded_images"] = np.log1p(
            count.fillna(0)
        )  # Matches original cell 28.
        self.covariate_terms = ["age_z", "age_z_sq", "log_n_embedded_images"]
        self.covariate_columns = list(self.covariate_terms)
        for column in ["sex_labeled", "racial_background", "smoking_status"]:
            if column not in d:
                self.audit.append(
                    {
                        "stage": "covariates",
                        "variable": column,
                        "status": "not_available",
                    }
                )
                continue
            values = d[column].astype("string").str.strip()
            counts = values.value_counts(dropna=True)
            if len(counts) < 2:
                self.audit.append(
                    {
                        "stage": "covariates",
                        "variable": column,
                        "status": "not_variable",
                    }
                )
                continue
            levels = counts[counts >= self.group_n].index
            values = values.where(
                values.isna() | values.isin(levels), "Other/low-frequency"
            ).fillna("Missing")
            target = "cov_" + column
            d[target] = pd.Categorical(
                values, categories=sorted(values.unique().tolist())
            )
            self.covariate_terms.append(f"C({target})")
            self.covariate_columns.append(target)
        bmi_candidates = ("bmi", "body_mass_index") if self.include_bmi else ()
        for column in bmi_candidates:
            if column in d and numeric(d[column]).notna().sum() >= self.minimum_n:
                d[column] = numeric(d[column])
                self.covariate_terms.append(column)
                self.covariate_columns.append(column)
                break
        else:
            self.audit.append(
                {
                    "stage": "covariates",
                    "variable": "bmi",
                    "status": "not_available_or_insufficient_coverage" if self.include_bmi else "omitted_by_specification",
                }
            )
        self.diseases = {}
        for source, label in DISEASES.items():
            if source + "_binary" in d:
                values = numeric(d[source + "_binary"])
                if not values.dropna().isin([0, 1]).all():
                    raise ValueError(f"{source}_binary has invalid saved binary codes")
            elif source in d:
                values = binary(d[source])
            else:
                self.audit.append(
                    {"stage": "outcomes", "outcome": source, "status": "not_available"}
                )
                continue
            d["d_" + source] = values
            if values.notna().any():
                self.diseases[source] = label
        missing_diseases = sorted(set(DISEASES) - set(self.diseases))
        if missing_diseases:
            raise ValueError(f"Missing components of the nine-condition count: {missing_diseases}")
        disease_indicators = d[["d_" + key for key in DISEASES]]
        d["burden"] = disease_indicators.sum(axis=1, min_count=1)
        d["burden_observed"] = disease_indicators.notna().sum(axis=1)
        self.baseline = d
        self.baseline_n = len(d)
        self.common_columns = [
            *self.covariate_columns,
            *["m_" + k for k in self.metrics],
        ]
        eligible = d.dropna(subset=self.common_columns)
        self.tables["metric_coverage"] = pd.DataFrame(self.scaling)
        self.tables["metric_correlations"] = (
            eligible[["m_" + k for k in self.metrics]]
            .corr()
            .rename_axis("metric")
            .reset_index()
        )
        return self

    def followup(self):
        f, origin = read_private(
            self.source, "participant_visit_covariates_private.parquet", 6
        )
        self.sources.append(origin)
        if not {"participant_id", "visit"} <= set(f):
            raise ValueError("Saved participant-visit covariates lack ID/visit")
        f["participant_id"] = identifiers(f.participant_id)
        f["visit"] = (
            f.visit.astype("string").str.strip().str.upper().replace({"FUP1": "F1"})
        )
        if f.duplicated(["participant_id", "visit"]).any():
            raise ValueError("Saved participant-visits are not unique")
        f = f.loc[f.visit.eq("F1")].copy()
        if f.empty:
            raise ValueError(
                "No F1 records in completed participant-visit table; original cell 6 is required for incident analyses"
            )
        available = [k for k in self.diseases if k in f]
        for k in available:
            f["f_" + k] = binary(f[k])
        self.followup_available = available
        self.long = self.baseline.merge(
            f[["participant_id", *["f_" + k for k in available]]],
            on="participant_id",
            how="left",
            validate="one_to_one",
            indicator="_followup_link",
        )
        return self

    def fit(self, work, y, keys, stage, outcome, framework, count=False):
        terms = [*self.covariate_terms, *["m_" + k for k in keys]]
        formula = y + " ~ " + " + ".join(terms)
        family = (
            sm.families.NegativeBinomial(alpha=1.0) if count else sm.families.Binomial()
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = smf.glm(formula, work, family=family, missing="raise").fit(
                cov_type="HC3", maxiter=200, tol=1e-10
            )
        warning_text = " | ".join(str(w.message) for w in caught)
        if not fit.converged or "separation" in warning_text.lower():
            raise ValueError("Nonconvergence/perfect separation: " + warning_text)
        if warning_text:
            self.audit.append(
                {
                    "stage": stage,
                    "outcome": outcome,
                    "framework": framework,
                    "status": "model_warning",
                    "warning": warning_text,
                }
            )
        if np.linalg.matrix_rank(fit.model.exog) < fit.model.exog.shape[1]:
            raise ValueError("Rank-deficient model design")
        if not np.all(np.isfinite(fit.params)) or not np.all(
            np.isfinite(fit.cov_params())
        ):
            raise ValueError("Nonfinite model coefficients/covariance")
        ci = fit.conf_int()
        rows = []
        for key in keys:
            term = "m_" + key
            rows.append(
                {
                    "stage": stage,
                    "outcome": outcome,
                    "outcome_label": "Overall disease burden"
                    if count
                    else self.diseases[outcome],
                    "framework": framework,
                    "metric": key,
                    "metric_label": METRICS[key][1],
                    "definition_family": METRICS[key][2],
                    "n": int(fit.nobs),
                    "events": None if count else int(work[y].sum()),
                    "coefficient": float(fit.params[term]),
                    "se": float(fit.bse[term]),
                    "effect_ratio": float(np.exp(fit.params[term])),
                    "ci_low": float(np.exp(ci.loc[term, 0])),
                    "ci_high": float(np.exp(ci.loc[term, 1])),
                    "p_value": float(fit.pvalues[term]),
                    "effect_type": "count ratio" if count else "odds ratio",
                    "formula": formula,
                    "covariance": "HC3",
                    "status": "ok",
                    "events_per_parameter": None
                    if count
                    else float(
                        min(work[y].sum(), len(work) - work[y].sum())
                        / (fit.model.exog.shape[1] - 1)
                    ),
                }
            )
        return fit, rows

    def contrasts(self, fit, keys, stage, outcome, framework, count=False):
        result = []
        for first, second in itertools.combinations(keys, 2):
            test = fit.t_test("m_" + first + " - m_" + second + " = 0")
            ci = np.asarray(test.conf_int()).reshape(2)
            result.append(
                {
                    "stage": stage,
                    "outcome": outcome,
                    "outcome_label": "Overall disease burden"
                    if count
                    else self.diseases[outcome],
                    "framework": framework,
                    "first_metric": first,
                    "second_metric": second,
                    "contrast_label": METRICS[first][1] + " − " + METRICS[second][1],
                    "n": int(fit.nobs),
                    "coefficient_difference": float(np.asarray(test.effect).item()),
                    "se": float(np.asarray(test.sd).item()),
                    "ci_low": float(ci[0]),
                    "ci_high": float(ci[1]),
                    "p_value": float(np.asarray(test.pvalue).item()),
                    "status": "ok",
                    "scale": "difference in log count ratios per baseline SD"
                    if count
                    else "difference in log odds ratios per baseline SD",
                }
            )
        return result

    def run(self):
        self.load().followup()
        single, joint, contrasts, omnibus, diagnostics, flow, legacy = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        for stage in ["prevalent", "incident", "burden", "burden_complete"]:
            outcomes = ["burden"] if stage.startswith("burden") else list(self.diseases)
            count = stage.startswith("burden")
            for outcome in outcomes:
                frame = (
                    self.long.copy() if stage == "incident" else self.baseline.copy()
                )
                start = len(frame)
                if stage == "incident":
                    if outcome not in self.followup_available:
                        self.audit.append(
                            {
                                "stage": stage,
                                "outcome": outcome,
                                "status": "no_followup_column",
                            }
                        )
                        continue
                    disease_free = frame["d_" + outcome].eq(0)
                    at_risk = int(disease_free.sum())
                    linked = int((disease_free & frame._followup_link.eq("both")).sum())
                    observed = int((disease_free & frame["f_" + outcome].notna()).sum())
                    frame = frame.loc[disease_free].copy()
                    y = "f_" + outcome
                elif count:
                    y = "burden"
                    at_risk = linked = observed = None
                    if stage == "burden_complete":
                        frame = frame.loc[
                            frame.burden_observed.eq(len(self.diseases))
                        ].copy()
                else:
                    y = "d_" + outcome
                    at_risk = linked = observed = None
                work = frame.dropna(subset=[*self.common_columns, y]).copy()
                events = None if count else int(work[y].sum())
                flow.append(
                    {
                        "stage": stage,
                        "outcome": outcome,
                        "baseline_n": start,
                        "baseline_disease_free": at_risk,
                        "disease_free_linked_F1": linked,
                        "disease_free_known_F1_outcome": observed,
                        "common_model_n": len(work),
                        "events": events,
                        "excluded_before_common_model": start - len(work),
                    }
                )
                if (
                    len(work) < self.minimum_n
                    or not count
                    and min(events, len(work) - events) < self.minimum_events
                ):
                    self.audit.append(
                        {
                            "stage": stage,
                            "outcome": outcome,
                            "status": "insufficient_n_or_events",
                            "n": len(work),
                            "events": events,
                        }
                    )
                    continue
                for key in self.metrics:
                    try:
                        fit, rows = self.fit(
                            work, y, [key], stage, outcome, "separate_clock", count
                        )
                        single.extend(rows)
                    except Exception as e:
                        single.append(
                            {
                                "stage": stage,
                                "outcome": outcome,
                                "outcome_label": "Overall disease burden"
                                if count
                                else self.diseases[outcome],
                                "metric": key,
                                "metric_label": METRICS[key][1],
                                "definition_family": METRICS[key][2],
                                "n": len(work),
                                "events": events,
                                "status": "failed",
                                "p_value": np.nan,
                            }
                        )
                        self.audit.append(
                            {
                                "stage": stage,
                                "outcome": outcome,
                                "metric": key,
                                "status": "failed",
                                "error": str(e),
                            }
                        )
                specs = [("joint_three_clocks", CORE)] + [
                    ("retinal_plus_" + k, ["retinal", k])
                    for k in self.metrics
                    if k not in CORE
                ]
                for framework, keys in specs:
                    try:
                        fit, rows = self.fit(
                            work, y, keys, stage, outcome, framework, count
                        )
                        joint.extend(rows)
                        contrasts.extend(
                            self.contrasts(fit, keys, stage, outcome, framework, count)
                        )
                        x = fit.model.exog
                        for key in keys:
                            j = fit.model.exog_names.index("m_" + key)
                            diagnostics.append(
                                {
                                    "stage": stage,
                                    "outcome": outcome,
                                    "framework": framework,
                                    "metric": key,
                                    "vif": float(variance_inflation_factor(x, j)),
                                    "condition_number": float(np.linalg.cond(x)),
                                    "n": len(work),
                                    "parameters_excluding_intercept": x.shape[1] - 1,
                                    "events_per_parameter": None
                                    if count
                                    else float(
                                        min(events, len(work) - events)
                                        / (x.shape[1] - 1)
                                    ),
                                }
                            )
                        if framework == "joint_three_clocks":
                            for hypothesis, restriction in [
                                (
                                    "any_clock_association",
                                    ", ".join("m_" + k + " = 0" for k in CORE),
                                ),
                                (
                                    "equal_clock_coefficients",
                                    "m_retinal - m_horvath = 0, m_horvath - m_hannum = 0",
                                ),
                            ]:
                                test = fit.wald_test(restriction, scalar=True)
                                omnibus.append(
                                    {
                                        "stage": stage,
                                        "outcome": outcome,
                                        "hypothesis": hypothesis,
                                        "wald_chi2": float(test.statistic),
                                        "df": int(test.df_denom),
                                        "p_value": float(test.pvalue),
                                        "n": int(fit.nobs),
                                        "status": "ok",
                                    }
                                )
                    except Exception as e:
                        for key in keys:
                            joint.append(
                                {
                                    "stage": stage,
                                    "outcome": outcome,
                                    "framework": framework,
                                    "metric": key,
                                    "metric_label": METRICS[key][1],
                                    "n": len(work),
                                    "events": events,
                                    "status": "failed",
                                    "p_value": np.nan,
                                }
                            )
                        for first, second in itertools.combinations(keys, 2):
                            contrasts.append(
                                {
                                    "stage": stage,
                                    "outcome": outcome,
                                    "framework": framework,
                                    "first_metric": first,
                                    "second_metric": second,
                                    "contrast_label": METRICS[first][1]
                                    + " − "
                                    + METRICS[second][1],
                                    "n": len(work),
                                    "status": "failed",
                                    "p_value": np.nan,
                                }
                            )
                        self.audit.append(
                            {
                                "stage": stage,
                                "outcome": outcome,
                                "framework": framework,
                                "status": "failed",
                                "error": str(e),
                            }
                        )
                # Reproduce the old mean-DNAm model with the same original baseline terms.
                # Incident legacy intentionally uses only age, as in original cell 55.
                if (
                    stage in ["prevalent", "incident"]
                    and "z_epigenetic_mean_acceleration" in work
                ):
                    try:
                        work["m_mean"] = numeric(work.z_epigenetic_mean_acceleration)
                        terms = (
                            ["age_z"] if stage == "incident" else self.covariate_terms
                        )
                        old = smf.glm(
                            y + " ~ " + " + ".join([*terms, "m_retinal", "m_mean"]),
                            work,
                            family=sm.families.Binomial(),
                            missing="raise",
                        ).fit(cov_type="HC3")
                        for term, key in [
                            ("m_retinal", "retinal"),
                            ("m_mean", "mean_dnam"),
                        ]:
                            interval = old.conf_int().loc[term]
                            legacy.append(
                                {
                                    "stage": stage,
                                    "outcome": outcome,
                                    "metric": key,
                                    "n": int(old.nobs),
                                    "events": int(work[y].sum()),
                                    "effect_ratio": float(np.exp(old.params[term])),
                                    "ci_low": float(np.exp(interval.iloc[0])),
                                    "ci_high": float(np.exp(interval.iloc[1])),
                                    "p_value": float(old.pvalues[term]),
                                }
                            )
                    except Exception as e:
                        self.audit.append(
                            {
                                "stage": stage,
                                "outcome": outcome,
                                "status": "legacy_check_failed",
                                "error": str(e),
                            }
                        )
                print(
                    f"{stage}: {outcome}; matched n={len(work):,}"
                    + ("" if count else f"; events={events:,}")
                )
        if not single:
            raise RuntimeError("No clinical model passed eligibility checks")
        single = fdr(pd.DataFrame(single), ["stage"])
        single = fdr(
            single, ["stage", "definition_family"], q_column="q_definition_family"
        )
        # q_global is the default figure/significance value across ALL available definitions per stage.
        joint = fdr(pd.DataFrame(joint), ["stage"])
        contrasts = fdr(pd.DataFrame(contrasts), ["stage"])
        omnibus = fdr(pd.DataFrame(omnibus), ["stage", "hypothesis"])
        self.tables.update(
            {
                "separate_clock_associations": single,
                "mutually_adjusted_associations": joint,
                "formal_clock_contrasts": contrasts,
                "joint_three_clock_omnibus": omnibus,
                "collinearity_diagnostics": pd.DataFrame(diagnostics),
                "cohort_flow": pd.DataFrame(flow),
                "legacy_mean_model_reproduction": pd.DataFrame(legacy),
                "analysis_audit": pd.DataFrame(self.audit),
                "burden_observation_counts": self.baseline.burden_observed.value_counts()
                .rename_axis("observed_diseases")
                .reset_index(name="participants"),
            }
        )
        for name, table in self.tables.items():
            write_csv(table, self.out / "03_statistics" / (name + ".csv"))
        manifest = {
            "analysis_version": VERSION,
            "sources": self.sources,
            "baseline_participants": self.baseline_n,
            "software_versions": {
                package: importlib.metadata.version(package)
                for package in [
                    "numpy",
                    "pandas",
                    "scipy",
                    "statsmodels",
                    "patsy",
                    "matplotlib",
                    "pyarrow",
                ]
            },
            "metrics": self.scaling,
            "covariate_terms": self.covariate_terms,
            "age_center": self.age_mean,
            "age_sd": self.age_sd,
            "disease_labels": self.diseases,
            "minimum_events": self.minimum_events,
            "minimum_n": self.minimum_n,
            "age_or_retinal_model_refitted": False,
            "mean_DNAm_decomposed_from_individual_saved_values": True,
            "matching": "Identical participants, outcome and covariates for every metric/model within an outcome/stage. Standardization fixed on baseline cohort.",
            "fdr_policy": {
                "separate_clock_default": "BH over all disease × available metric tests within each stage, including failed planned fits as p=1",
                "definition_family_sensitivity": "BH over core retinal/Horvath/Hannum tests or released-definition tests within each stage; secondary, not a replacement chosen by significance",
                "joint_models": "BH over all joint-model coefficients within each stage",
                "contrasts": "BH over all pairwise formal comparisons within each stage",
                "omnibus": "BH across diseases within stage and hypothesis",
                "burden": "separate stages for original observed-disease sum and complete-observation sensitivity",
            },
            "limitations": [
                "New analysis plan is exploratory after viewing prior mean-clock results; not retrospectively prespecified.",
                "IEAA/EEAA and released residual/difference are related derived measures, not independent new absolute clocks.",
                "Separate-clock effects are covariate-adjusted, not mutually adjusted; joint-model effects are conditional and can be collinear.",
                "Formal equality tests compare coefficients in the same joint model; significance in only one separate model does not test a difference.",
                "CIs condition on saved cross-fitted accelerations; uncertainty of upstream retinal/age-residual fitting is not propagated.",
                "Follow-up table is imaging-visit selected. Incident models are fixed-visit odds, not hazards, and cannot establish population disease incidence.",
                "Sex/smoking/racial background and BMI are included only where available; saved source/covariate audit documents omissions.",
                "Original burden can have variable observed-condition count; complete-observation sensitivity is also reported.",
                "HC3 covariance does not remove confounding, selection, measurement error, or sparse-data bias.",
            ],
            "table_paths": {
                k: str(self.out / "03_statistics" / (k + ".csv")) for k in self.tables
            },
            "table_sha256": {
                k: hashlib.sha256(
                    (self.out / "03_statistics" / (k + ".csv")).read_bytes()
                ).hexdigest()
                for k in self.tables
            },
        }
        write_json(manifest, self.out / "analysis_manifest.json")
        failures = pd.DataFrame(self.audit)
        if not failures.empty and failures.status.eq("failed").any():
            print(
                "WARNING: failed planned models are recorded, counted in FDR and displayed as not estimable; inspect analysis_audit.csv."
            )
        self.summary()
        return self.tables

    def summary(self):
        d = self.tables["separate_clock_associations"]
        c = self.tables["formal_clock_contrasts"]
        rows = []
        for stage in ["prevalent", "incident", "burden", "burden_complete"]:
            w = d.loc[d.stage.eq(stage) & d.status.eq("ok")]
            v = c.loc[c.stage.eq(stage) & c.status.eq("ok")]
            rows.append(
                {
                    "stage": stage,
                    "estimable_associations": len(w),
                    "nominal_p_lt_0_05": int(w.p_value.lt(0.05).sum()),
                    "global_q_lt_0_05": int(w.q_global.lt(0.05).sum()),
                    "formal_contrasts_q_lt_0_05": int(v.q_global.lt(0.05).sum()),
                }
            )
        summary = pd.DataFrame(rows)
        write_csv(summary, self.out / "03_statistics" / "high_level_summary.csv")
        print(
            "\nHigh-level summary (global BH FDR):\n" + summary.to_string(index=False)
        )
        significant = d.loc[d.status.eq("ok") & d.q_global.lt(0.05)]
        if not significant.empty:
            print(
                "\nFDR-supported separate-clock associations:\n"
                + significant[
                    [
                        "stage",
                        "outcome_label",
                        "metric_label",
                        "n",
                        "events",
                        "effect_ratio",
                        "ci_low",
                        "ci_high",
                        "p_value",
                        "q_global",
                    ]
                ]
                .round(4)
                .to_string(index=False)
            )
        print(
            "\nDifferent separate-clock significance labels are not proof of distinct effects; use formal_clock_contrasts.csv."
        )
        return summary
