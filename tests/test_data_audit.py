import numpy as np
import pytest

from src.data_audit import SchemaError, audit, validate_schema


def test_schema_valid(df, cfg):
    validate_schema(df, cfg)


def test_schema_missing_column(df, cfg):
    with pytest.raises(SchemaError):
        validate_schema(df.drop(columns=["watch_hours"]), cfg)


def test_schema_wrong_type(df, cfg):
    bad = df.copy()
    bad["age"] = "tiga puluh"
    with pytest.raises(SchemaError):
        validate_schema(bad, cfg)


def test_audit_filters_improper_rows(df, cfg):
    bad = df.copy()
    bad.loc[0, "watch_hours"] = np.nan                    # null
    bad.loc[1, "customer_id"] = bad.loc[2, "customer_id"]  # duplikat ID
    bad.loc[3, "age"] = 15                                 # age < 18
    bad.loc[4, "watch_hours"] = -1                         # watch_hours < 0
    bad.loc[5, "last_login_days"] = -5                     # last_login_days < 0
    bad.loc[6, "subscription_type"] = "Gold"               # kategori tidak dikenal

    clean, rep = audit(bad, cfg)

    assert rep["dropped_null"] == 1
    assert rep["dropped_duplicate_id"] == 1
    assert rep["dropped_domain_anomaly"] >= 4
    assert clean.isna().sum().sum() == 0
    assert clean["customer_id"].is_unique
    assert (clean["age"] >= 18).all()
    assert (clean["watch_hours"] >= 0).all()
    assert set(clean["subscription_type"]) <= {"Basic", "Standard", "Premium"}


def test_audit_drops_zero_fee(df, cfg):
    # monthly_fee = 0 membuat watch_hours_per_dollar tak hingga dan training gagal
    bad = df.copy()
    bad.loc[0, "monthly_fee"] = 0.0
    clean, rep = audit(bad, cfg)
    assert rep["dropped_domain_anomaly"] >= 1
    assert (clean["monthly_fee"] > 0).all()
