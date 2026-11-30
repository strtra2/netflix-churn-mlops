"""Tahap 1 - Audit data: validasi skema, filter null/duplikat, filter anomali domain."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils import ROOT, get_logger

log = get_logger("data_audit")


class SchemaError(Exception):
    pass


def load_raw(cfg: dict) -> tuple[pd.DataFrame, list[Path]]:
    """Gabungkan dataset awal + semua batch baru di data/new_batches."""
    raw = ROOT / cfg["data"]["raw_path"]
    batch_files = sorted((ROOT / cfg["data"]["batch_dir"]).glob("*.csv"))
    frames = [pd.read_csv(raw)] + [pd.read_csv(p) for p in batch_files]
    df = pd.concat(frames, ignore_index=True)
    log.info("Loaded %d baris (raw + %d batch file)", len(df), len(batch_files))
    return df, [raw, *batch_files]


def validate_schema(df: pd.DataFrame, cfg: dict) -> None:
    """Pastikan semua kolom wajib ada dan bertipe benar. Dipakai juga di CI."""
    schema = cfg["schema"]
    missing = set(schema) - set(df.columns)
    if missing:
        raise SchemaError(f"Kolom hilang: {sorted(missing)}")
    for col, kind in schema.items():
        s = df[col].dropna()
        if kind in ("int", "float") and not pd.api.types.is_numeric_dtype(s):
            raise SchemaError(f"Kolom {col} harus numerik, dapat {s.dtype}")
        if kind == "int" and len(s) and not (s % 1 == 0).all():
            raise SchemaError(f"Kolom {col} harus bilangan bulat")


def audit(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Pisahkan proper data dari improper data. Return (df_bersih, laporan)."""
    validate_schema(df, cfg)
    report = {"rows_in": len(df)}
    cols = list(cfg["schema"])
    df = df[cols].copy()

    # 1. Nilai kosong
    n = len(df)
    df = df.dropna()
    report["dropped_null"] = n - len(df)

    # 2. customer_id duplikat (simpan kemunculan pertama)
    n = len(df)
    df = df.drop_duplicates(subset=cfg["id_col"], keep="first")
    report["dropped_duplicate_id"] = n - len(df)

    # 3. Anomali domain / outlier
    mask = pd.Series(True, index=df.index)
    for col, rule in cfg["domain_rules"].items():
        if "min" in rule:
            mask &= df[col] >= rule["min"]
        if "max" in rule:
            mask &= df[col] <= rule["max"]
    for col, allowed in cfg.get("allowed_values", {}).items():
        mask &= df[col].isin(allowed)
    report["dropped_domain_anomaly"] = int((~mask).sum())
    df = df[mask].reset_index(drop=True)

    df[cfg["target"]] = df[cfg["target"]].astype(int)
    report["rows_out"] = len(df)
    report["churn_rate"] = round(float(df[cfg["target"]].mean()), 4)
    log.info("Audit selesai: %s", report)
    return df, report


if __name__ == "__main__":
    # Dipakai di CI: validasi skema saja
    from src.utils import load_config

    cfg = load_config()
    data, _ = load_raw(cfg)
    validate_schema(data, cfg)
    log.info("Skema valid (%d baris)", len(data))
