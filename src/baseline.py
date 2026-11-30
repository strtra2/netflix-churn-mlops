"""Model pembanding sederhana. Hanya untuk laporan: tidak ikut gate, registry, atau pemilihan champion.

Logistic Regression memakai preprocessing yang sama dengan RF/XGBoost, jadi selisih
skornya menunjukkan tambahan dari model non-linear. Dua model 2 kolom menunjukkan
seberapa kuat sinyal watch_hours + last_login_days saja.
"""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.evaluate import compute_metrics
from src.features import build_preprocessor, split_xy

SIGNAL_COLS = ["watch_hours", "last_login_days"]


def run_baselines(train, test, cfg: dict) -> dict:
    """Latih tiap baseline di train (tanpa tuning), lalu ukur di test set beku."""
    X_tr, y_tr = split_xy(train, cfg)
    X_te, y_te = split_xy(test, cfg)
    seed = cfg["seed"]
    models = {
        "Logistic Regression (semua fitur)": (
            Pipeline([("prep", build_preprocessor(cfg)),
                      ("model", LogisticRegression(max_iter=1000, random_state=seed))]),
            list(X_tr.columns)),
        "Logistic Regression (2 kolom)": (
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed)),
            SIGNAL_COLS),
        "Decision Tree depth 3 (2 kolom)": (
            DecisionTreeClassifier(max_depth=3, random_state=seed), SIGNAL_COLS),
    }
    return {
        name: compute_metrics(y_te, model.fit(X_tr[cols], y_tr).predict_proba(X_te[cols])[:, 1])
        for name, (model, cols) in models.items()
    }
