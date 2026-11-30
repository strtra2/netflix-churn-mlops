import numpy as np
import pandas as pd

from src.evaluate import check_criteria, compute_metrics, region_gaps
from src.registry import challenger_wins, load_champion, promote, register


def test_region_gaps():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.1, 0.6, 0.6])
    g = region_gaps(y, p, pd.Series(["A", "A", "B", "B"]))
    assert g["A"] == 0.0          # prediksi 0.5 vs aktual 0.5
    assert g["B"] == 0.1          # prediksi 0.6 vs aktual 0.5


def test_check_criteria_pass_and_fail(cfg):
    y = np.array([0, 0, 1, 1] * 25)
    good = compute_metrics(y, np.where(y == 1, 0.95, 0.05), regions=pd.Series(["X"] * 100), baseline_brier=0.25)
    assert all(check_criteria(good, cfg["criteria"]).values())
    bad = compute_metrics(y, np.full(100, 0.5), regions=pd.Series(["X"] * 100), baseline_brier=0.25)
    assert not all(check_criteria(bad, cfg["criteria"]).values())


def test_challenger_vs_champion():
    assert challenger_wins({"roc_auc": 0.9, "f1": 0.8}, None)
    assert challenger_wins({"roc_auc": 0.95, "f1": 0.8}, {"roc_auc": 0.9, "f1": 0.9})
    assert not challenger_wins({"roc_auc": 0.9, "f1": 0.8}, {"roc_auc": 0.9, "f1": 0.85})


def test_register_and_promote(cfg):
    e1 = register({"dummy": 1}, {"status": "Approved"}, cfg)
    e2 = register({"dummy": 2}, {"status": "Rejected"}, cfg)
    assert (e1["version"], e2["version"]) == ("v001", "v002")
    assert e1["artifact"].endswith("models/v001/model.joblib")  # path portabel Windows/Linux
    promote(e1, cfg)
    assert load_champion(cfg)["version"] == "v001"
