import joblib
import numpy as np
from xgboost.core import Booster, XGBoostError

from src.features import split_xy
from src.model_io import load_model_artifact, snapshot_model_part
from src.models import build_model

PARAMS = {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.1}


def _xgb_model(df, cfg):
    X, y = split_xy(df, cfg)
    return build_model("xgboost", PARAMS, cfg).fit(X, y), X


def test_snapshot_model_part_loads_same_trees(df, cfg):
    model, X = _xgb_model(df, cfg)
    booster = model.named_steps["model"].get_booster()
    snapshot = bytes(booster.__getstate__()["handle"])

    restored = Booster()
    restored.load_model(bytearray(snapshot_model_part(snapshot)))

    assert restored.num_boosted_rounds() == booster.num_boosted_rounds()
    assert restored.save_raw("json") == booster.save_raw("json")


def test_load_model_artifact_recovers_from_other_os(df, cfg, tmp_path, monkeypatch):
    model, X = _xgb_model(df, cfg)
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    expected = model.predict_proba(X)[:, 1]

    # Tiru XGBoost di Windows yang menolak snapshot dari Linux ("input stream corrupted")
    def reject(self, state):
        raise XGBoostError("input stream corrupted")

    monkeypatch.setattr(Booster, "__setstate__", reject)
    loaded = load_model_artifact(path)

    assert Booster.__setstate__ is reject  # patch sementara sudah dikembalikan
    assert np.array_equal(loaded.predict_proba(X)[:, 1], expected)
