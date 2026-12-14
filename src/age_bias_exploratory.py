"""Discovery-fitted retinal age-bias diagnostics and downstream CLSA sensitivities."""

from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

from manuscript_clinical import IndividualClockAnalysis, fdr, identifiers, numeric, publish_bytes

LOCKED_FILE = "locked_discovery_validation_predictions_private.parquet"
LONGITUDINAL_FILE = "retinal_longitudinal_repeatability_private.parquet"
QUESTION_FILE = "analyzable_questionnaire_answers_private.parquet"
DISCOVERY = "Discovery grouped OOF"
VALIDATION = "Locked validation"
TOP_QUESTIONS = ("ICQ_CATRCT_COM", "BAL_BEST_COM", "VA_ETDRS_BOTH_NB_COM", "GS_EXAM_MAX_COM")
CORRECTED = ("inversion", "linear_gap", "quadratic_gap")
METHOD_LABELS = {
    "raw": "Raw head",
    "existing_calibration": "Existing spline calibration",
    "inversion": "Slope inversion",
    "linear_gap": "Linear gap correction",
    "quadratic_gap": "Quadratic gap correction",
}


def participant_table(path, columns=None):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run the main epigenetics pipeline to export this input.")
    frame = pd.read_parquet(path, columns=columns)
    frame["participant_id"] = identifiers(frame.participant_id)
    if frame.participant_id.duplicated().any():
        raise ValueError(f"Expected one baseline or paired row per participant in {path}")
    return frame


def load_locked_predictions(private_root):
    frame = participant_table(Path(private_root) / LOCKED_FILE)
    required = {"analysis_phase", "visit", "chronological_age", "retinal_age_locked",
                "retinal_age_raw_oof", "retinal_age_raw"}
    missing = required - set(frame)
    if missing:
        raise ValueError(
            f"Locked private export lacks {sorted(missing)}. Regenerate the locked predictions "
            "from the main notebook with both fresh age-head raw prediction columns."
        )
    if not frame.visit.astype("string").str.upper().eq("BL").fillna(False).all():
        raise ValueError("Expected baseline predictions in the locked comparison.")
    if set(frame.analysis_phase) != {DISCOVERY, VALIDATION}:
        raise ValueError("The original discovery and locked-validation labels are required.")
    frame["raw"] = numeric(frame["retinal_age_raw_oof"]).where(
        frame.analysis_phase.eq(DISCOVERY), numeric(frame["retinal_age_raw"]),
    )
    for field in ("chronological_age", "retinal_age_locked"):
        frame[field] = numeric(frame[field])
    if frame[["chronological_age", "raw", "retinal_age_locked"]].isna().any().any():
        raise ValueError("The locked comparison requires raw and calibrated predictions on every original row.")
    return frame.sort_values("participant_id", kind="stable")


def fit_corrections(age, predicted):
    age = np.asarray(age, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if len(age) < 3 or np.unique(age).size < 3:
        raise ValueError("At least three distinct discovery ages are required.")
    center = float(np.mean(age))
    slope, intercept = np.polyfit(age, predicted, 1)
    if not np.isfinite(slope) or slope <= 1e-8:
        raise ValueError("Discovery slope is nonpositive or too close to zero for inversion.")
    return {
        "n_discovery": len(age), "age_center": center,
        "inversion": [float(slope), float(intercept)],
        "linear_gap": np.polyfit(age - center, predicted - age, 1).tolist(),
        "quadratic_gap": np.polyfit(age - center, predicted - age, 2).tolist(),
    }


def corrected_predictions(age, estimated, parameters):
    slope, intercept = parameters["inversion"]
    centered = age - parameters["age_center"]
    return {
        "raw": estimated,
        "inversion": (estimated - intercept) / slope,
        "linear_gap": estimated - np.polyval(parameters["linear_gap"], centered),
        "quadratic_gap": estimated - np.polyval(parameters["quadratic_gap"], centered),
    }


def age_metrics(age, predicted):
    error = np.asarray(predicted) - np.asarray(age)
    slope, intercept = np.polyfit(age, predicted, 1)
    return {
        "n": len(age), "mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.mean(error**2))),
        "r2": float(1 - np.sum(error**2) / np.sum((age - np.mean(age))**2)),
        "pearson_r": float(stats.pearsonr(age, predicted).statistic),
        "calibration_slope": float(slope), "calibration_intercept": float(intercept),
        "mean_error": float(error.mean()),
        "gap_age_r": float(stats.pearsonr(age, error).statistic) if np.std(error) > 0 else np.nan,
    }


def locked_validation(frame):
    discovery = frame.loc[frame.analysis_phase.eq(DISCOVERY)]
    validation = frame.loc[frame.analysis_phase.eq(VALIDATION)]
    params = fit_corrections(discovery.chronological_age, discovery.raw)
    boundaries = np.quantile(discovery.chronological_age, np.arange(1, 10) / 10)
    params["discovery_age_decile_boundaries"] = boundaries.tolist()
    age = validation.chronological_age.to_numpy(float)
    decile = np.searchsorted(boundaries, age, side="right") + 1
    ordered_methods = ("raw", "existing_calibration", *CORRECTED)
    estimates = corrected_predictions(age, validation.raw.to_numpy(float), params)
    estimates["existing_calibration"] = validation.retinal_age_locked.to_numpy(float)
    rows, strata = [], []
    for method in ordered_methods:
        predicted = estimates[method]
        error = predicted - age
        row = {"method": method, "uses_observed_age_to_correct": method.endswith("_gap"),
               **age_metrics(age, predicted)}
        row["slope_in_plan_range"] = 0.95 <= row["calibration_slope"] <= 1.05
        groups = {
            "lower10": decile == 1,
            "central80": (decile > 1) & (decile < 10),
            "upper10": decile == 10,
        }
        for group, mask in [*groups.items(), *((f"decile_{i}", decile == i) for i in range(1, 11))]:
            values = error[mask]
            mean = float(values.mean()) if values.size else np.nan
            strata.append({"method": method, "age_group": group, "n": values.size,
                           "mean_error": mean, "sd_error": values.std(ddof=1) if values.size > 1 else np.nan})
            if group in groups:
                row[f"{group}_mean_error"] = mean
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(strata), params


def render_tail_plot(metrics, root):
    import matplotlib.pyplot as plt

    labels = ("Younger tail", "Central ages", "Older tail")
    names = ("raw", "existing_calibration", "inversion", "quadratic_gap")
    colors = ("#374151", "#2F5597", "#007A62", "#D97706")
    tail_fields = ["lower10_mean_error", "central80_mean_error", "upper10_mean_error"]
    values = metrics.set_index("method")
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(7.1, 3.6), layout="constrained")
        for i, (name, color) in enumerate(zip(names, colors)):
            ax.barh(np.arange(3) + (i - 1.5) * 0.19, values.loc[name, tail_fields].astype(float),
                    height=0.18, color=color, label=METHOD_LABELS[name],
                    hatch="//" if name == "quadratic_gap" else None)
        ax.axvline(0, color="#111827", linewidth=0.75)
        ax.set_yticks(range(3), labels)
        ax.invert_yaxis()
        ax.set_xlabel("Mean estimated minus chronological age (years)")
        ax.set_title("Locked retinal-age error by discovery age stratum")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
        for fmt in ("png", "pdf"):
            stream = BytesIO()
            fig.savefig(stream, format=fmt, dpi=300, facecolor="white")
            publish_bytes(stream.getvalue(), root / f"locked_age_tail_errors.{fmt}")
        plt.close(fig)


def fit_downstream_residuals(age, estimate, discovery_mask):
    """Fit a matched linear nuisance model separately for each transformed score."""
    age = np.asarray(age, dtype=float)
    estimate = np.asarray(estimate, dtype=float)
    discovery = np.asarray(discovery_mask, dtype=bool)
    params = fit_corrections(age[discovery], estimate[discovery])
    predictions = corrected_predictions(age, estimate, params)
    out, fits = {}, {}
    for method, predicted in predictions.items():
        fit = np.polyfit(age[discovery] - params["age_center"], predicted[discovery], 1)
        residual = predicted - np.polyval(fit, age - params["age_center"])
        scale = float(np.std(residual[discovery], ddof=1))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid discovery residual SD for {method}.")
        out[method] = residual
        fits[method] = {"linear_expected_age": fit.tolist(), "residual_sd": scale}
    raw = out["raw"]
    slope = params["inversion"][0]
    errors = {
        "linear_gap_max_abs_residual_difference": float(np.max(np.abs(out["linear_gap"] - raw))),
        "inversion_max_abs_scaled_residual_difference": float(np.max(np.abs(out["inversion"] * slope - raw))),
    }
    for error in errors.values():
        if error > 1e-7:
            raise ArithmeticError(f"Discovery-fitted linear residual invariance failed ({errors}).")
    return out, {**params, "nuisance_fits": fits, "invariance": errors}


def full_rank_ols(formula, frame):
    categorical = {
        key: values.cat.remove_unused_categories()
        for key, values in frame.items() if isinstance(values.dtype, pd.CategoricalDtype)
    }
    model = smf.ols(formula, frame.assign(**categorical))
    if np.linalg.matrix_rank(model.exog) != model.exog.shape[1]:
        raise ValueError("Rank-deficient exploratory OLS design.")
    return model


def partial_correlation(frame, x, y, terms):
    clean = frame.dropna(subset=[x, y])
    left = full_rank_ols(f"{x} ~ " + " + ".join(terms), clean).fit()
    right = full_rank_ols(f"{y} ~ " + " + ".join(terms), clean).fit()
    n = int(left.nobs)
    rank = int(left.model.rank)
    r = float(stats.pearsonr(left.resid, right.resid).statistic)
    if n <= rank + 2 or not np.isfinite(r):
        raise ValueError("Partial correlation requires nonconstant residuals and residual degrees of freedom.")
    clipped = np.clip(r, -1 + 1e-12, 1 - 1e-12)
    ci = np.tanh(np.arctanh(clipped) + np.array([-1, 1]) * 1.96 / np.sqrt(n - rank - 2))
    t = clipped * np.sqrt((n - rank - 1) / (1 - clipped**2))
    return {"estimate": r, "ci_low": ci[0], "ci_high": ci[1],
            "p_value": 2 * stats.t.sf(abs(t), n - rank - 1), "n": n,
            "estimand": "Pearson r" if terms == ["1"] else "partial Pearson r"}


def fitted_coefficient(fit, term):
    ci = fit.conf_int().loc[term]
    return {"estimate": fit.params[term], "ci_low": ci.iloc[0], "ci_high": ci.iloc[1],
            "p_value": fit.pvalues[term], "n": int(fit.nobs), "estimand": "coefficient"}


def questionnaire_association(frame, variable, kind, terms):
    work = frame.copy()
    if kind == "numeric":
        value = numeric(work[variable])
        work["answer"] = (value - value.mean()) / value.std(ddof=1)
        term = "answer"
    else:
        value = work[variable].astype("string").str.strip()
        counts = value.value_counts()
        value = value.where(value.isna() | value.isin(counts[counts >= 30].index), "Other")
        if int(value.eq("Other").sum()) < 30:
            value = value.mask(value.eq("Other"))
        work["answer"] = value.astype(object)
        term = "C(answer)"
    work = work.dropna(subset=["answer"])
    if len(work) < 100 or work.answer.nunique() < 2:
        raise ValueError("Insufficient eligible questionnaire responses.")
    base_formula = "retinal ~ " + " + ".join(terms)
    base = full_rank_ols(base_formula, work).fit()
    model = full_rank_ols(base_formula + " + " + term, work)
    full = model.fit()
    if full.df_model <= base.df_model:
        raise ValueError("Questionnaire term adds no model degrees of freedom.")
    if kind == "numeric":
        robust = model.fit(cov_type="HC3")
        return fitted_coefficient(robust, "answer")
    _, p, _ = full.compare_f_test(base)
    return {"estimate": full.rsquared - base.rsquared, "ci_low": np.nan, "ci_high": np.nan,
            "p_value": p, "n": int(full.nobs), "estimand": "omnibus incremental R2"}


def run_downstream(private_root, output_root, discovery_ids, questionnaire, question_types):
    clinical = IndividualClockAnalysis(private_root, output_root, include_bmi=False).load()
    original = clinical.baseline.sort_values("participant_id", kind="stable")
    baseline = original.copy()
    baseline["retinal_age_oof"] = numeric(baseline.retinal_age_oof)
    baseline = baseline.dropna(subset=["retinal_age_oof", *clinical.common_columns])
    baseline_residuals, baseline_params = fit_downstream_residuals(
        baseline.chronological_age, numeric(baseline.retinal_age_oof),
        baseline.participant_id.isin(discovery_ids),
    )
    baseline = baseline.drop(columns=list(set(TOP_QUESTIONS) & set(baseline.columns)))
    baseline = baseline.merge(questionnaire[["participant_id", *[c for c in TOP_QUESTIONS if c in questionnaire]]],
                              on="participant_id", how="left", validate="one_to_one")
    baseline["primary_spline"] = baseline.m_retinal
    for key, residual in baseline_residuals.items():
        baseline[key] = residual / baseline_params["nuisance_fits"][key]["residual_sd"]

    fields = ["participant_id", "followup_years", *[
        f"{prefix}_{visit}" for visit in ("bl", "f1")
        for prefix in ("chronological_age", "retinal_age", "retinal_acceleration")
    ]]
    paired = participant_table(Path(private_root) / LONGITUDINAL_FILE, fields).dropna()
    ages = pd.concat([paired.chronological_age_bl, paired.chronological_age_f1], ignore_index=True)
    scores = pd.concat([paired.retinal_age_bl, paired.retinal_age_f1], ignore_index=True)
    eligible = paired.participant_id.isin(discovery_ids)
    residuals, visit_params = fit_downstream_residuals(ages, scores, np.tile(eligible, 2))
    for key, values in {"primary_spline": np.r_[paired.retinal_acceleration_bl, paired.retinal_acceleration_f1],
                        **residuals}.items():
        paired[f"{key}_bl"], paired[f"{key}_f1"] = np.split(values, 2)
    categorical_terms = [term for term in clinical.covariate_terms if term.startswith("C(")]
    followup_covariates = [term[2:-1] for term in categorical_terms]
    epigenetic_groups = [
        ["z_epigenetic_mean_acceleration"],
        ["z_horvath_acceleration", "z_hannum_acceleration"],
        ["shared_aging_pc", "retina_vs_epigenetic_pc"],
    ]
    epigenetic_columns = [name for group in epigenetic_groups for name in group]
    paired_common = paired.merge(original[["participant_id", *followup_covariates, *epigenetic_columns]],
                                 on="participant_id", validate="one_to_one")
    visit_terms = ["chronological_age_bl"]
    if paired.followup_years.nunique() > 1:
        visit_terms.append("followup_years")
    covariates = clinical.covariate_terms
    rows = []

    def record(family, outcome, method, fit):
        row = {"analysis": family, "outcome": outcome, "method": method}
        try:
            row.update(fit(), status="ok")
        except (ValueError, KeyError, np.linalg.LinAlgError) as error:
            row.update(status="unavailable", reason=str(error))
        rows.append(row)

    def burden_association(work, stage):
        _, results = clinical.fit(
            work, "burden", ["retinal"], stage, "burden", "separate_clock", count=True,
        )
        result = results[0]
        return {"estimate": result["effect_ratio"], "ci_low": result["ci_low"],
                "ci_high": result["ci_high"], "p_value": result["p_value"],
                "n": result["n"], "estimand": "count ratio per SD"}

    for method in ("primary_spline", "raw", *CORRECTED):
        work = baseline.assign(retinal=baseline[method], m_retinal=baseline[method])
        for key in ("horvath", "hannum", "ieaa", "eeaa"):
            record("cross_clock", key, method, lambda: partial_correlation(work, "retinal", f"m_{key}", covariates))
        record("longitudinal_stability", "baseline_to_followup", method,
               lambda: partial_correlation(paired, f"{method}_bl", f"{method}_f1", ["1"]))
        stability_label = "adjusted_for_age_and_interval" if len(visit_terms) > 1 else "adjusted_for_age"
        record("longitudinal_stability", stability_label, method,
               lambda: partial_correlation(paired, f"{method}_bl", f"{method}_f1", visit_terms))
        for group in epigenetic_groups:
            terms = [f"{method}_bl", *visit_terms, *categorical_terms, *group]
            formula = f"{method}_f1 ~ " + " + ".join(terms)
            for key in group:
                record("dnam_to_followup", key, method, lambda: fitted_coefficient(
                    full_rank_ols(formula, paired_common).fit(cov_type="HC3"), key,
                ))
        for stage, cohort in (
            ("burden", work.dropna(subset=["burden"])),
            ("burden_complete", work.loc[work.burden_observed.eq(len(clinical.diseases))]),
        ):
            record("disease_burden", stage, method, lambda: burden_association(cohort, stage))
        for variable in TOP_QUESTIONS:
            record("questionnaire", variable, method, lambda: questionnaire_association(
                work, variable, question_types[variable], covariates,
            ))
    table = pd.DataFrame(rows)
    table = fdr(table, ["analysis", "method"], q_column="q")
    return table, {"baseline": baseline_params, "longitudinal": visit_params}
