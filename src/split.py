"""Tahap 2 - Pembagian data 70/15/15 (stratified) dengan test set beku.

Run pertama: test set (15%) dipilih secara stratified lalu ID-nya disimpan ke
data/splits/test_ids.csv. Run berikutnya (setelah batch baru masuk) memakai ID
yang sama, sehingga model lama (champion) dan model baru (challenger) selalu
dibandingkan pada test set yang identik. Data baru hanya masuk ke train/val.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils import ROOT, get_logger

log = get_logger("split")


def split_data(df: pd.DataFrame, cfg: dict):
    id_col, target, seed = cfg["id_col"], cfg["target"], cfg["seed"]
    s = cfg["split"]
    test_path = ROOT / cfg["data"]["frozen_test_ids"]

    if test_path.exists():
        test_ids = set(pd.read_csv(test_path)[id_col])
        is_test = df[id_col].isin(test_ids)
        test, rest = df[is_test], df[~is_test]
        log.info("Memakai test set beku (%d baris)", len(test))
    else:
        rest, test = train_test_split(
            df, test_size=s["test"], stratify=df[target], random_state=seed
        )
        test_path.parent.mkdir(parents=True, exist_ok=True)
        test[[id_col]].to_csv(test_path, index=False)
        log.info("Test set baru dibekukan -> %s (%d baris)", test_path, len(test))

    val_frac = s["val"] / (s["train"] + s["val"])
    train, val = train_test_split(
        rest, test_size=val_frac, stratify=rest[target], random_state=seed
    )
    log.info("Split: train=%d val=%d test=%d", len(train), len(val), len(test))
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )
