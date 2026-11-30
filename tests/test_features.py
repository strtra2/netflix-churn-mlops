import numpy as np

from src.features import FeatureEngineer, build_preprocessor, split_xy


def test_engineered_columns(df):
    out = FeatureEngineer().fit(df).transform(df)
    for col in ["fee_per_profile", "watch_hours_per_dollar", "engagement_score", "age_group",
                "inactivity_bin", "is_multi_profile", "screen_size", "auto_renew"]:
        assert col in out.columns
    assert "monthly_fee" not in out.columns  # dibuang karena identik dengan subscription_type


def test_inactivity_bins(df):
    d = df.head(4).copy()
    d["last_login_days"] = [3, 10, 20, 45]
    out = FeatureEngineer().fit(df).transform(d)
    assert list(out["inactivity_bin"]) == ["<=7", "8-14", "15-30", ">30"]


def test_ablation_drops_login_info(df):
    out = FeatureEngineer(use_last_login_days=False).fit(df).transform(df)
    assert "last_login_days" not in out.columns
    assert "avg_watch_time_per_day" not in out.columns
    assert "inactivity_bin" not in out.columns


def test_preprocessor_output_numeric_no_nan(df, cfg):
    X, _ = split_xy(df, cfg)
    Xt = build_preprocessor(cfg).fit_transform(X)
    assert Xt.shape[0] == len(df)
    assert np.isfinite(np.asarray(Xt, dtype=float)).all()


def test_customer_id_not_a_feature(df, cfg):
    X, y = split_xy(df, cfg)
    assert "customer_id" not in X.columns
    assert "churned" not in X.columns
    assert len(y) == len(df)
