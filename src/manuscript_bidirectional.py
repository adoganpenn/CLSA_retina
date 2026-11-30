"""Scalar-age bidirectional prediction and Figure 5 A–D; original analyses preserved."""

from pathlib import Path
import importlib.metadata

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import SplineTransformer, StandardScaler

from manuscript_clinical import (
    identifiers,
    numeric,
    read_private,
    write_csv,
    write_json,
)

COMPARISONS = [
    (
        "retina_to_horvath",
        ["retinal_age_oof"],
        "epigenetic_dnam_age",
        "Retinal → Horvath",
    ),
    (
        "retina_to_hannum",
        ["retinal_age_oof"],
        "epigenetic_hannum_age",
        "Retinal → Hannum",
    ),
    (
        "horvath_to_retina",
        ["epigenetic_dnam_age"],
        "retinal_age_oof",
        "Horvath → retinal",
    ),
    (
        "hannum_to_retina",
        ["epigenetic_hannum_age"],
        "retinal_age_oof",
        "Hannum → retinal",
    ),
    (
        "both_dnam_to_retina",
        ["epigenetic_dnam_age", "epigenetic_hannum_age"],
        "retinal_age_oof",
        "Both DNAm ages → retinal",
    ),
]


def run_bidirectional_age_prediction(
    private_source, output_root, folds=5, bootstrap_repetitions=2000, seed=20260903
):
    """New fixed-protocol models of measured scalar ages, not RETFound embeddings."""
    out = Path(output_root)
    d, origin = read_private(
        private_source, "patient_three_clock_phenotypes_private.parquet", 26
    )
    columns = [
        "chronological_age",
        "retinal_age_oof",
        "epigenetic_dnam_age",
        "epigenetic_hannum_age",
    ]
    missing = {"participant_id", *columns} - set(d)
    if missing:
        raise ValueError(
            f"Bidirectional scalar-age inputs missing: {sorted(missing)}; original cell 26"
        )
    d["participant_id"] = identifiers(d.participant_id)
    if d.participant_id.duplicated().any():
        raise ValueError("Bidirectional cohort must be participant-unique")
    for c in columns:
        d[c] = numeric(d[c])
    input_n = len(d)
    d = (
        d.dropna(subset=columns)
        .sort_values("participant_id", kind="stable")
        .reset_index(drop=True)
    )
    if len(d) < 100 or folds < 2 or bootstrap_repetitions < 100:
        raise ValueError("Insufficient n or invalid validation settings")
    age = d.chronological_age.to_numpy(float)[:, None]
    splits = list(KFold(n_splits=folds, shuffle=True, random_state=seed).split(d))
    metrics, fold_rows = [], []
    for model_id, sources, target, label in COMPARISONS:
        y = d[target].to_numpy(float)
        x = d[sources].to_numpy(float)
        age_pred = np.full(len(d), np.nan)
        combined_pred = age_pred.copy()
        source_pred = age_pred.copy()
        residual_pred = age_pred.copy()
        test_residual = age_pred.copy()
        for fold, (train, test) in enumerate(splits, 1):
            # ALL preprocessing and nuisance regressions fit on training participants only.
            basis = SplineTransformer(n_knots=4, degree=3, include_bias=False)
            a_train = basis.fit_transform(age[train])
            a_test = basis.transform(age[test])
            a_scale = StandardScaler().fit(a_train)
            a_train = a_scale.transform(a_train)
            a_test = a_scale.transform(a_test)
            x_scale = StandardScaler().fit(x[train])
            x_train = x_scale.transform(x[train])
            x_test = x_scale.transform(x[test])
            base = Ridge(alpha=1.0).fit(a_train, y[train])
            combined = Ridge(alpha=1.0).fit(
                np.column_stack([a_train, x_train]), y[train]
            )
            raw = Ridge(alpha=1.0).fit(x_train, y[train])
            age_pred[test] = base.predict(a_test)
            combined_pred[test] = combined.predict(np.column_stack([a_test, x_test]))
            source_pred[test] = raw.predict(x_test)
            source_age = Ridge(alpha=1.0).fit(a_train, x_train)
            rx_train = x_train - source_age.predict(a_train).reshape(
                len(train), len(sources)
            )
            rx_test = x_test - source_age.predict(a_test).reshape(
                len(test), len(sources)
            )
            residual = Ridge(alpha=1.0).fit(rx_train, y[train] - base.predict(a_train))
            residual_pred[test] = residual.predict(rx_test)
            test_residual[test] = y[test] - age_pred[test]
            fold_rows.append(
                {
                    "model_id": model_id,
                    "fold": fold,
                    "train_n": len(train),
                    "test_n": len(test),
                    "target": target,
                    "source_columns": "|".join(sources),
                    "ridge_alpha": 1.0,
                }
            )
        if not all(
            np.isfinite(v).all()
            for v in [age_pred, combined_pred, source_pred, residual_pred]
        ):
            raise RuntimeError(f"Incomplete OOF predictions for {model_id}")
        # Same resampling seed and participant draws across all direction comparisons.
        rng = np.random.default_rng(seed + 27000)
        increments, mae_gains = [], []
        for _ in range(bootstrap_repetitions):
            sampled = rng.integers(0, len(d), len(d))
            increments.append(
                r2_score(y[sampled], combined_pred[sampled])
                - r2_score(y[sampled], age_pred[sampled])
            )
            mae_gains.append(
                mean_absolute_error(y[sampled], age_pred[sampled])
                - mean_absolute_error(y[sampled], combined_pred[sampled])
            )
        delta_ci = np.quantile(increments, [0.025, 0.975])
        mae_ci = np.quantile(mae_gains, [0.025, 0.975])
        metrics.append(
            {
                "model_id": model_id,
                "direction_label": label,
                "target": target,
                "source_columns": "|".join(sources),
                "n": len(d),
                "folds": folds,
                "source_only_oof_r2": r2_score(y, source_pred),
                "age_only_oof_r2": r2_score(y, age_pred),
                "age_plus_other_clock_oof_r2": r2_score(y, combined_pred),
                "delta_r2_beyond_age": r2_score(y, combined_pred)
                - r2_score(y, age_pred),
                "delta_r2_ci_low": delta_ci[0],
                "delta_r2_ci_high": delta_ci[1],
                "age_only_oof_mae": mean_absolute_error(y, age_pred),
                "age_plus_other_clock_oof_mae": mean_absolute_error(y, combined_pred),
                "mae_improvement_beyond_age": mean_absolute_error(y, age_pred)
                - mean_absolute_error(y, combined_pred),
                "mae_improvement_ci_low": mae_ci[0],
                "mae_improvement_ci_high": mae_ci[1],
                "residual_prediction_oof_r2": r2_score(test_residual, residual_pred),
                "bootstrap_repetitions": bootstrap_repetitions,
                "seed": seed,
            }
        )
    result = pd.DataFrame(metrics)
    write_csv(result, out / "03_statistics" / "bidirectional_scalar_age_prediction.csv")
    write_csv(
        pd.DataFrame(fold_rows),
        out / "03_statistics" / "bidirectional_prediction_fold_audit.csv",
    )
    write_json(
        {
            "source": origin,
            "input_n": input_n,
            "complete_common_n": len(d),
            "comparisons": COMPARISONS,
            "folds": folds,
            "seed": seed,
            "bootstrap_repetitions": bootstrap_repetitions,
            "ridge_alpha": 1.0,
            "age_adjustment": "4-knot cubic spline; basis and scaling fitted inside each training fold",
            "original_age_models_refitted": False,
            "RETFound_embeddings_used": False,
            "software_versions": {
                p: importlib.metadata.version(p)
                for p in ["numpy", "pandas", "scikit-learn"]
            },
            "limitations": [
                "Cross-sectional predictive reconstruction, not reverse longitudinal prediction.",
                "Raw ages can predict one another through shared chronological age. Primary question is incremental prediction beyond age.",
                "Internal five-fold validation of fixed linear/spline ridge models; not a universal impossibility claim.",
                "Paired bootstrap CIs condition on fitted OOF predictions and do not include model refitting uncertainty.",
                "Upstream retinal ages are fixed saved OOF estimates; this is not end-to-end nested retinal-model validation.",
                "No equivalence margin, clinical support threshold or post-hoc hyperparameter tuning is introduced.",
                "Exploratory extension after viewing prior results; CIs are pointwise, not simultaneous across five comparisons.",
            ],
            "participant_identifiers_exported": False,
        },
        out / "bidirectional_prediction_manifest.json",
    )
    print(
        result[
            [
                "direction_label",
                "n",
                "delta_r2_beyond_age",
                "delta_r2_ci_low",
                "delta_r2_ci_high",
                "residual_prediction_oof_r2",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )
    return result
