from src.baseline import run_baselines


def test_baselines_report_valid_metrics(df, cfg):
    result = run_baselines(df.iloc[:450], df.iloc[450:], cfg)
    assert len(result) == 3
    assert "Logistic Regression (semua fitur)" in result
    for m in result.values():
        assert 0.5 < m["roc_auc"] <= 1
        assert 0 <= m["f1"] <= 1
