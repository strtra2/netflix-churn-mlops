"""Tahap 4 - Training + hyperparameter tuning (pada validation set) untuk kedua model."""
from __future__ import annotations

from sklearn.model_selection import ParameterGrid

from src.evaluate import compute_metrics
from src.features import split_xy
from src.models import build_model, model_label
from src.utils import get_logger

log = get_logger("train")


def tune_and_train(name: str, train, val, cfg: dict) -> dict:
    """Grid search kecil: latih di train, pilih parameter terbaik berdasarkan F1 lalu ROC-AUC di val."""
    X_tr, y_tr = split_xy(train, cfg)
    X_val, y_val = split_xy(val, cfg)
    best = None
    for params in ParameterGrid(cfg["models"][name]["param_grid"]):
        model = build_model(name, params, cfg).fit(X_tr, y_tr)
        proba = model.predict_proba(X_val)[:, 1]
        m = compute_metrics(y_val, proba)
        log.info("%s %s -> val F1=%.4f AUC=%.4f", name, params, m["f1"], m["roc_auc"])
        key = (m["f1"], m["roc_auc"])
        if best is None or key > best["key"]:
            best = {"key": key, "model": model, "params": params, "val_metrics": m}
    best.pop("key")
    best["name"] = name
    best["label"] = model_label(name)
    log.info("Terbaik %s: %s (val F1=%.4f)", name, best["params"], best["val_metrics"]["f1"])
    return best


def train_all(train, val, cfg: dict) -> list[dict]:
    return [tune_and_train(n, train, val, cfg) for n in ("random_forest", "xgboost")]
