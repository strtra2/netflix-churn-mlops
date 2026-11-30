import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import load_config  # noqa: E402


@pytest.fixture
def cfg(tmp_path):
    """Config asli, tapi semua output (registry, test beku) diarahkan ke folder sementara."""
    c = load_config()
    c["data"]["frozen_test_ids"] = str(tmp_path / "test_ids.csv")
    c["registry_dir"] = str(tmp_path / "models")
    c["models"]["random_forest"]["param_grid"] = {"n_estimators": [30], "max_depth": [6]}
    c["models"]["xgboost"]["param_grid"] = {"n_estimators": [30], "max_depth": [3], "learning_rate": [0.1]}
    return c


@pytest.fixture
def df():
    """Sampel 600 baris dari dataset asli (cukup kecil agar test cepat)."""
    data = pd.read_csv(ROOT / "data" / "raw" / "netflix_customer_churn.csv")
    return data.sample(600, random_state=0).reset_index(drop=True)
