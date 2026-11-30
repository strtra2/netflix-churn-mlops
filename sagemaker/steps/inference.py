"""Handler inferensi untuk SageMaker Endpoint (container SKLearn).

Request : JSON list of records, mis. [{"age": 30, "gender": "Male", ...}]
          (customer_id & churned opsional)
Response: {"churn_probability": [...], "churn_prediction": [...]}
"""
import json
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402


def model_fn(model_dir):
    return joblib.load(Path(model_dir) / "model.joblib")


def input_fn(body, content_type="application/json"):
    if content_type == "application/json":
        data = json.loads(body)
        df = pd.DataFrame(data if isinstance(data, list) else [data])
    elif content_type == "text/csv":
        from io import StringIO
        df = pd.read_csv(StringIO(body))
    else:
        raise ValueError(f"Content type tidak didukung: {content_type}")
    return df.drop(columns=[c for c in ("customer_id", "churned") if c in df.columns])


def predict_fn(df, model):
    return model.predict_proba(df)[:, 1]


def output_fn(proba, accept="application/json"):
    return json.dumps({
        "churn_probability": [round(float(p), 4) for p in proba],
        "churn_prediction": [int(p >= 0.5) for p in proba],
    }), "application/json"
