"""Tahap 3 - Feature engineering sesuai proposal.

- Fitur rasio      : fee_per_profile, watch_hours_per_dollar
- Skor komposit    : engagement_score (jam tonton, rata-rata tonton harian,
                     kebalikan hari sejak login terakhir)
- Binning          : inactivity_bin (<=7, 8-14, 15-30, >30 hari), age_group
- Flag/kelompok    : is_multi_profile, screen_size (small/large), auto_renew
- Encoding         : ordinal subscription_type (Basic<Standard<Premium),
                     one-hot untuk kolom kategorikal
- Scaling          : StandardScaler untuk kolom numerik

Semua statistik (mean/std untuk engagement_score, scaler) di-fit hanya pada
training set agar tidak terjadi data leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SUB_ORDER = ["Basic", "Standard", "Premium"]
SMALL_SCREEN = {"Mobile", "Tablet"}
AUTO_RENEW = {"Credit Card", "Debit Card", "PayPal"}


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Membuat fitur turunan dari kolom mentah."""

    def __init__(self, use_last_login_days: bool = True, drop: tuple = ("monthly_fee",)):
        self.use_last_login_days = use_last_login_days
        self.drop = drop

    def _engagement_parts(self, X: pd.DataFrame) -> pd.DataFrame:
        parts = {
            "wh": np.log1p(X["watch_hours"]),
            "avg": np.log1p(X["avg_watch_time_per_day"]),
        }
        if self.use_last_login_days:
            parts["inv_login"] = 1.0 / (1.0 + X["last_login_days"])
        return pd.DataFrame(parts)

    def fit(self, X: pd.DataFrame, y=None):
        parts = self._engagement_parts(X)
        self.mean_ = parts.mean()
        self.std_ = parts.std().replace(0, 1)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        # Fitur rasio
        X["fee_per_profile"] = X["monthly_fee"] / X["number_of_profiles"]
        X["watch_hours_per_dollar"] = X["watch_hours"] / X["monthly_fee"]
        # Skor komposit (rata-rata z-score)
        z = (self._engagement_parts(X) - self.mean_) / self.std_
        X["engagement_score"] = z.mean(axis=1)
        # Binning
        X["age_group"] = pd.cut(
            X["age"], bins=[0, 24, 34, 44, 54, 200],
            labels=["18-24", "25-34", "35-44", "45-54", "55+"],
        ).astype(str)
        if self.use_last_login_days:
            X["inactivity_bin"] = pd.cut(
                X["last_login_days"], bins=[-1, 7, 14, 30, 10_000],
                labels=["<=7", "8-14", "15-30", ">30"],
            ).astype(str)
        # Flag & pengelompokan kategori
        X["is_multi_profile"] = (X["number_of_profiles"] > 1).astype(int)
        X["screen_size"] = np.where(X["device"].isin(SMALL_SCREEN), "small", "large")
        X["auto_renew"] = X["payment_method"].isin(AUTO_RENEW).astype(int)

        drop = list(self.drop)
        if not self.use_last_login_days:
            # avg_watch_time_per_day = watch_hours / (last_login_days + 1),
            # jadi ikut dibuang agar ablation benar-benar tanpa info login.
            drop += ["last_login_days", "avg_watch_time_per_day"]
        return X.drop(columns=[c for c in drop if c in X.columns])


def numeric_cols(use_last_login_days: bool) -> list[str]:
    cols = ["age", "watch_hours", "number_of_profiles", "fee_per_profile",
            "watch_hours_per_dollar", "engagement_score", "is_multi_profile", "auto_renew"]
    if use_last_login_days:
        cols += ["last_login_days", "avg_watch_time_per_day"]
    return cols


def onehot_cols(use_last_login_days: bool) -> list[str]:
    cols = ["gender", "region", "device", "payment_method", "favorite_genre",
            "age_group", "screen_size"]
    if use_last_login_days:
        cols.append("inactivity_bin")
    return cols


def build_preprocessor(cfg: dict) -> Pipeline:
    use_login = cfg["features"]["use_last_login_days"]
    ct = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric_cols(use_login)),
            ("ord", OrdinalEncoder(categories=[SUB_ORDER]), ["subscription_type"]),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             onehot_cols(use_login)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("engineer", FeatureEngineer(use_login, tuple(cfg["features"]["drop"]))),
        ("encode", ct),
    ])


def split_xy(df: pd.DataFrame, cfg: dict):
    X = df.drop(columns=[cfg["target"], cfg["id_col"]])  # customer_id dibuang dari fitur
    return X, df[cfg["target"]].to_numpy()
