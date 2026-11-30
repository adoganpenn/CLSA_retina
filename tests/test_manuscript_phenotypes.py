from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from manuscript_phenotypes import OUTCOMES, restrict_associations  # noqa: E402


def test_restriction_uses_one_construct_per_outcome_and_retains_original_q():
    rows = [
        {
            "variable": code,
            "outcome": outcome,
            "n": 1300,
            "analysis_type": "numeric",
            "manuscript_eligible": True,
            "incremental_r2": 0.015,
            "standardized_coefficient": 0.1,
            "coefficient_ci_low": 0.01,
            "coefficient_ci_high": 0.2,
            "p_value": 0.001,
            "fdr_q_global": q,
        }
        for outcome, q in zip(OUTCOMES, (0.04, 0.06))
        for code in (
            "GS_EXAM_MAX_COM",
            "GS_TRIAL3_MAX_COM",
            "SPR_FVC_T2_COM",
            "SDC_FTLG_DE_COM",
            "GEN_OWNAG_COM",
        )
    ]
    table = restrict_associations(pd.DataFrame(rows))
    assert table.groupby("outcome")["variable"].nunique().nunique() == 1
    assert not table.duplicated(["outcome", "variable"]).any()
    assert not table["variable"].isin(["GS_TRIAL3_MAX_COM", "SPR_FVC_T2_COM", "SDC_FTLG_DE_COM", "GEN_OWNAG_COM"]).any()
    fits = table.loc[table.status.eq("Eligible")]
    assert fits.variable.tolist() == ["GS_EXAM_MAX_COM", "GS_EXAM_MAX_COM"]
    assert fits.fdr_q_global.tolist() == [0.04, 0.06]
    assert fits.significant_original_fdr.tolist() == [True, False]
