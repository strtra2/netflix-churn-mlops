"""Metrik evaluasi sesuai kriteria keberhasilan proposal."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, brier_score_loss, f1_score, precision_score,
    recall_score, roc_auc_score,
)


def compute_metrics(y_true, proba, regions: pd.Series | None = None,
                    baseline_brier: float | None = None, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true)
    pred = (proba >= threshold).astype(int)
    m = {
        "roc_auc": roc_auc_score(y_true, proba),
        "f1": f1_score(y_true, pred),
        "recall_churn": recall_score(y_true, pred),
        "precision_churn": precision_score(y_true, pred),
        "accuracy": accuracy_score(y_true, pred),
        "brier": brier_score_loss(y_true, proba),
    }
    if baseline_brier is not None:
        m["brier_baseline"] = baseline_brier
    if regions is not None:
        gaps = region_gaps(y_true, proba, regions)
        m["region_gap_max"] = max(gaps.values())
        m["region_gaps"] = gaps
    return {k: (round(float(v), 4) if not isinstance(v, dict) else v) for k, v in m.items()}


def region_gaps(y_true, proba, regions: pd.Series) -> dict:
    """|churn rate prediksi - churn rate aktual| per region (prediksi = rata-rata probabilitas)."""
    d = pd.DataFrame({"y": y_true, "p": proba, "r": regions.to_numpy()})
    g = d.groupby("r").agg(actual=("y", "mean"), pred=("p", "mean"))
    return {r: round(float(abs(row.pred - row.actual)), 4) for r, row in g.iterrows()}


def check_criteria(m: dict, crit: dict) -> dict:
    """Return dict nama_kriteria -> (lulus?)."""
    return {
        "roc_auc > %.2f" % crit["test_min_roc_auc"]: m["roc_auc"] > crit["test_min_roc_auc"],
        "recall_churn > %.2f" % crit["test_min_recall"]: m["recall_churn"] > crit["test_min_recall"],
        "f1 > %.2f" % crit["test_min_f1"]: m["f1"] > crit["test_min_f1"],
        "brier < baseline": m["brier"] < m["brier_baseline"],
        "region_gap < %.2f" % crit["max_region_gap"]: m["region_gap_max"] < crit["max_region_gap"],
    }
