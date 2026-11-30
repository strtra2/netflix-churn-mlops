"""SageMaker Training step: tuning + training satu model (random_forest / xgboost)."""
import argparse
import json
import os
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from src.train import tune_and_train  # noqa: E402
from src.utils import load_config  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True, choices=["random_forest", "xgboost"])
    args, _ = ap.parse_known_args()

    cfg = load_config()
    train = pd.read_csv(Path(os.environ["SM_CHANNEL_TRAIN"]) / "train.csv")
    val = pd.read_csv(Path(os.environ["SM_CHANNEL_VAL"]) / "val.csv")

    best = tune_and_train(args.model_name, train, val, cfg)

    model_dir = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    joblib.dump(best["model"], model_dir / "model.joblib")
    (model_dir / "train_info.json").write_text(json.dumps(
        {"model": best["label"], "params": best["params"], "val_metrics": best["val_metrics"]}, indent=2))
    print("Selesai:", best["label"], best["val_metrics"])
