"""SageMaker Processing step: bandingkan RF vs XGBoost, pilih model terbaik.

Output:
  /opt/ml/processing/evaluation/evaluation.json  -> dibaca Condition Step (F1 val >= 0.85)
  /opt/ml/processing/best/model.tar.gz           -> artefak model terbaik untuk Model Registry
"""
import json
import sys
import tarfile
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402

from src.evaluate import check_criteria, compute_metrics  # noqa: E402
from src.features import split_xy  # noqa: E402
from src.utils import load_config  # noqa: E402

BASE = Path("/opt/ml/processing")


def load_model(name: str):
    d = BASE / f"model_{name}"
    with tarfile.open(d / "model.tar.gz") as t:
        t.extractall(d / "extracted")
    return joblib.load(d / "extracted" / "model.joblib"), d / "model.tar.gz"


if __name__ == "__main__":
    cfg = load_config()
    train = pd.read_csv(BASE / "train" / "train.csv")
    val = pd.read_csv(BASE / "val" / "val.csv")
    test = pd.read_csv(BASE / "test" / "test.csv")
    X_tr, y_tr = split_xy(train, cfg)
    X_val, y_val = split_xy(val, cfg)
    X_te, y_te = split_xy(test, cfg)
    base_brier = compute_metrics(y_te, DummyClassifier(strategy="prior").fit(X_tr, y_tr).predict_proba(X_te)[:, 1])["brier"]

    results = {}
    for name in ("random_forest", "xgboost"):
        model, tar_path = load_model(name)
        results[name] = {
            "tar": tar_path,
            "val": compute_metrics(y_val, model.predict_proba(X_val)[:, 1]),
            "test": compute_metrics(y_te, model.predict_proba(X_te)[:, 1],
                                    regions=test["region"], baseline_brier=base_brier),
        }

    best = max(results, key=lambda n: (results[n]["val"]["f1"], results[n]["val"]["roc_auc"]))
    report = {
        "best_model": best,
        "val": results[best]["val"],
        "test": {k: v for k, v in results[best]["test"].items() if k != "region_gaps"},
        "success_criteria": {k: bool(v) for k, v in check_criteria(results[best]["test"], cfg["criteria"]).items()},
        "all_models": {n: {"val": r["val"], "test": {k: v for k, v in r["test"].items() if k != "region_gaps"}}
                       for n, r in results.items()},
    }
    (BASE / "evaluation").mkdir(parents=True, exist_ok=True)
    (BASE / "evaluation" / "evaluation.json").write_text(json.dumps(report, indent=2))

    (BASE / "best").mkdir(parents=True, exist_ok=True)
    (BASE / "best" / "model.tar.gz").write_bytes(results[best]["tar"].read_bytes())
    print(json.dumps(report, indent=2))
