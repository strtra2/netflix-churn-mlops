from src.explain import feature_contributions
from src.features import split_xy
from src.models import build_model


def test_feature_contributions_uses_shap(df, cfg):
    X, y = split_xy(df, cfg)
    model = build_model("xgboost", {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.1}, cfg).fit(X, y)
    result = feature_contributions(model, df, cfg)
    assert result["method"].startswith("SHAP")
    assert len(result["top"]) == 10
