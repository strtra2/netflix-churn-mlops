from src.split import split_data
from src.train import train_all


def test_train_both_models(df, cfg):
    train, val, _ = split_data(df, cfg)
    cands = train_all(train, val, cfg)
    assert [c["name"] for c in cands] == ["random_forest", "xgboost"]
    for c in cands:
        assert 0.5 < c["val_metrics"]["roc_auc"] <= 1.0
        proba = c["model"].predict_proba(val.drop(columns=["churned", "customer_id"]))[:, 1]
        assert ((proba >= 0) & (proba <= 1)).all()
