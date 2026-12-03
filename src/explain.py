"""Seleksi fitur: korelasi antar fitur + kontribusi fitur (SHAP, fallback permutation importance)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.features import split_xy
from src.utils import get_logger

log = get_logger("explain")


def correlation_report(df: pd.DataFrame) -> dict:
    """Korelasi numerik + cek monthly_fee vs subscription_type."""
    num = df.select_dtypes("number")
    corr = num.corr().abs()
    pairs = [
        (a, b, round(float(corr.loc[a, b]), 3))
        for i, a in enumerate(corr.columns) for b in corr.columns[i + 1:]
        if corr.loc[a, b] > 0.5
    ]
    fee_per_sub = df.groupby("subscription_type")["monthly_fee"].nunique()
    return {
        "high_corr_pairs(|r|>0.5)": pairs,
        "monthly_fee_1to1_with_subscription_type": bool((fee_per_sub == 1).all()),
    }


def feature_contributions(model, test: pd.DataFrame, cfg: dict, top: int = 10) -> dict:
    X, y = split_xy(test, cfg)
    try:
        import shap

        Xt = model.named_steps["prep"].transform(X)
        # nama kolom diambil dari langkah encode: FeatureEngineer tidak punya get_feature_names_out
        names = model.named_steps["prep"].named_steps["encode"].get_feature_names_out()
        sv = shap.TreeExplainer(model.named_steps["model"]).shap_values(Xt)
        sv = sv[1] if isinstance(sv, list) else sv
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        imp = pd.Series(np.abs(sv).mean(axis=0), index=names)
        method = "SHAP (mean |value|, fitur hasil encoding)"
    except Exception as e:
        log.warning("SHAP gagal (%s: %s), memakai permutation importance", type(e).__name__, e)
        r = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=5,
                                   random_state=cfg["seed"], n_jobs=-1)
        imp = pd.Series(r.importances_mean, index=X.columns)
        method = "Permutation importance (penurunan ROC-AUC, kolom mentah)"
    imp = imp.sort_values(ascending=False).head(top)
    log.info("Kontribusi fitur via %s", method)
    return {"method": method, "top": {k: round(float(v), 4) for k, v in imp.items()}}
