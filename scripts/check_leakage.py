"""Periksa apakah batch dari make_batch.py berasal dari pelanggan test set beku.

customer_id di batch selalu baru, jadi baris dicocokkan ke data awal lewat:
  - 9 kolom yang tidak diubah make_batch.py (harus sama persis), dan
  - age (selisih <= 2), last_login_days (<= 3), watch_hours (<= 50%).

Pemakaian:
    python scripts/check_leakage.py data/new_batches/batch_001.csv

Exit code: 0 = tidak ditemukan kebocoran, 1 = ada baris yang (mungkin) dari test set.
Pengecekan ini khusus batch simulasi, bukan detektor leakage umum.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import load_config  # noqa: E402

UNCHANGED = ["gender", "subscription_type", "region", "device", "monthly_fee", "churned",
             "payment_method", "number_of_profiles", "favorite_genre"]


def check(batch: pd.DataFrame, raw: pd.DataFrame, test_ids: set) -> dict:
    raw = raw.assign(is_test=raw["customer_id"].isin(test_ids))
    batch = batch.assign(row=range(len(batch)))
    m = batch.merge(raw, on=UNCHANGED, suffixes=("", "_raw"))
    m = m[((m["age"] - m["age_raw"]).abs() <= 2)
          & ((m["last_login_days"] - m["last_login_days_raw"]).abs() <= 3)
          & ((m["watch_hours"] - m["watch_hours_raw"]).abs() <= 0.5 * m["watch_hours_raw"] + 0.01)]
    g = m.groupby("row")["is_test"].agg(["min", "max"]).astype(bool)
    return {
        "total": len(batch),
        "cocok": len(g),
        "dari_test": int(g["min"].sum()),                  # semua kandidat ada di test set
        "ambigu": int((g["max"] & ~g["min"]).sum()),       # kandidat ada di test dan non-test
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("batch", help="path file CSV batch")
    path = ap.parse_args().batch
    cfg = load_config()
    r = check(pd.read_csv(path), pd.read_csv(ROOT / cfg["data"]["raw_path"]),
              set(pd.read_csv(ROOT / cfg["data"]["frozen_test_ids"])["customer_id"]))
    print(f"{path}\n  total baris            : {r['total']}\n  cocok dengan data awal : {r['cocok']}\n"
          f"  berasal dari test set  : {r['dari_test']}\n  ambigu                 : {r['ambigu']}")
    leak = r["dari_test"] + r["ambigu"] > 0
    print("HASIL:", "BOCOR / PERLU DICEK" if leak else "tidak ditemukan baris dari test set")
    raise SystemExit(int(leak))
