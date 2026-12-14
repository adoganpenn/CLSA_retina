from pathlib import Path

import pandas as pd

OUTCOMES = {
    "z_retinal_acceleration": "Retinal acceleration",
    "z_epigenetic_mean_acceleration": "Mean DNAm acceleration",
}
DOMAINS = {
    "Internet use": {
        "INT_ACCESSHM_MCQ": "Internet access at home",
        "INT_FRQEMAIL_MCQ": "Email-use frequency",
        "INT_FRQWBSTS_MCQ": "Website-access frequency",
        "INT_FRQHLTH_MCQ": "Health-related internet-use frequency",
    },
    "ADL and function": {
        "CR2_FAM_ML_COM": "Help with meal preparation",
        "CR2_FAM_AC_COM": "Help with activities",
        "CR2_DEVC_WK_COM": "Walker use",
        "ADL_ABLDR_COM": "Ability to dress",
        "ADL_ABLWK_COM": "Ability to walk",
        "ADL_ABLBT_COM": "Ability to bathe",
    },
    "Ocular history": {
        "ICQ_CATRCT_COM": "Ever had cataracts",
        "VIS_SGHT_COM": "Self-rated eyesight",
    },
    "Physical measurement or test": {
        "BAL_BEST_COM": "Best standing-balance time",
        "GS_EXAM_MAX_COM": "Maximum grip strength across trials",
        "VA_ETDRS_BOTH_NB_COM": "Bilateral ETDRS visual acuity",
        "TON_CRF_L_COM": "Left corneal resistance factor",
        "SPR_FVC_T1_COM": "Forced vital capacity, trial 1",
        "DXA_WB_RARM_BMD_COM": "Right-arm bone mineral density",
        "HWT_DBMI_COM": "Body mass index",
    },
    "Laboratory": {
        "BLD_RBC_COM": "Red blood cell count",
        "BLD_WBC_COM": "White blood cell count",
        "BLD_Plt_COM": "Platelet count",
    },
}


def restrict_associations(tests: pd.DataFrame) -> pd.DataFrame:
    codes = pd.DataFrame(
        [
            {"variable": code, "domain": domain, "construct": label}
            for domain, variables in DOMAINS.items()
            for code, label in variables.items()
        ]
    )
    family = codes.merge(pd.DataFrame({"outcome": list(OUTCOMES)}), how="cross")
    available = tests.loc[
        tests["outcome"].isin(OUTCOMES),
        [
            "variable",
            "outcome",
            "n",
            "analysis_type",
            "manuscript_eligible",
            "incremental_r2",
            "standardized_coefficient",
            "coefficient_ci_low",
            "coefficient_ci_high",
            "p_value",
            "fdr_q_global",
        ],
    ]
    results = family.merge(
        available,
        on=["variable", "outcome"],
        how="left",
        validate="one_to_one",
    )
    results["outcome_label"] = results["outcome"].map(OUTCOMES)
    results["delta_r2_percent"] = 100 * results["incremental_r2"]
    results["status"] = "No saved model"
    fitted = results["p_value"].notna() & results["fdr_q_global"].notna()
    eligible = fitted & (
        results["manuscript_eligible"]
        .astype("string")
        .str.lower()
        .eq("true")
        .fillna(False)
    )
    results.loc[fitted, "status"] = "Fit below reporting criteria"
    results.loc[eligible, "status"] = "Eligible"
    results["significant_original_fdr"] = eligible & results["fdr_q_global"].lt(0.05)
    return results


# COMMAND ----------


def export_restricted_phenotypes(statistics_root: Path) -> Path:
    source = statistics_root / "questionnaire_phenome_scan_tests.csv"
    tests = pd.read_csv(source)
    table = restrict_associations(tests)
    if not table["status"].eq("Eligible").any():
        raise ValueError(f"No eligible models were found in {source}")
    significant = table.loc[table["significant_original_fdr"]].sort_values(
        ["outcome", "incremental_r2"],
        ascending=[True, False],
    )
    shared = significant.groupby("variable")["outcome"].nunique()
    output = statistics_root / "restricted_phenotypes"
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "all_restricted_associations.csv", index=False)
    significant.to_csv(output / "figure_03_restricted_associations.csv", index=False)
    sensitivity_source = (
        statistics_root / "epigenetic_definition_construct_robustness.csv"
    )
    sensitivity = None
    if sensitivity_source.is_file():
        saved_sensitivity = pd.read_csv(sensitivity_source)
        allowed = table[["variable", "domain", "construct"]].drop_duplicates()
        saved_sensitivity = saved_sensitivity.loc[
            ~saved_sensitivity["outcome"].eq("z_sensitivity_epigenetic_age_acceleration_difference")
        ]
        sensitivity = saved_sensitivity.merge(
            allowed, on="variable", validate="many_to_one"
        )
        sensitivity.to_csv(
            output / "figure_S10_restricted_associations.csv", index=False
        )
        primary_dnam_hits = set(
            significant.loc[
                significant["outcome"].eq("z_epigenetic_mean_acceleration"), "variable"
            ]
        )
        missing_sensitivity = primary_dnam_hits - set(sensitivity["variable"])
        if missing_sensitivity:
            print(
                "Primary DNAm findings needing sensitivity models:",
                sorted(missing_sensitivity),
            )
    print(f"Source: {source}")
    print(f"Restricted reporting universe: {table['variable'].nunique()} phenotypes")
    print(
        f"Saved scan: {tests['fdr_q_global'].notna().sum()} tests with global q values"
    )
    print("Eligible significant associations by outcome")
    print(
        significant.groupby("outcome_label")
        .size()
        .reindex(OUTCOMES.values(), fill_value=0)
    )
    print(
        "Significant for both outcomes:",
        ", ".join(shared[shared.eq(2)].index) or "None",
    )
    print(f"Saved: {output}")
    return output
