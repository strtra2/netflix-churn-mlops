"""Definisi Model A (Random Forest) dan Model B (XGBoost)."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.features import build_preprocessor
from src.utils import get_logger

log = get_logger("models")

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except ImportError:  # pragma: no cover
    HAS_XGBOOST = False


def make_estimator(name: str, params: dict, seed: int):
    if name == "random_forest":
        return RandomForestClassifier(random_state=seed, n_jobs=-1, **params)
    if name == "xgboost":
        if HAS_XGBOOST:
            return XGBClassifier(
                random_state=seed, n_jobs=-1, eval_metric="logloss",
                reg_lambda=1.0, **params,
            )
        # Fallback HANYA bila xgboost belum ter-install (pip install xgboost).
        from sklearn.ensemble import HistGradientBoostingClassifier

        log.warning("xgboost tidak ter-install -> memakai HistGradientBoosting sebagai pengganti")
        return HistGradientBoostingClassifier(
            random_state=seed,
            max_iter=params.get("n_estimators", 300),
            max_depth=params.get("max_depth"),
            learning_rate=params.get("learning_rate", 0.1),
            l2_regularization=1.0,
        )
    raise ValueError(f"Model tidak dikenal: {name}")


def build_model(name: str, params: dict, cfg: dict) -> Pipeline:
    """Pipeline lengkap: feature engineering + encoding + model."""
    return Pipeline([
        ("prep", build_preprocessor(cfg)),
        ("model", make_estimator(name, params, cfg["seed"])),
    ])


def model_label(name: str) -> str:
    if name == "xgboost" and not HAS_XGBOOST:
        return "xgboost (fallback: HistGradientBoosting)"
    return name
