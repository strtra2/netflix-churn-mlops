"""Simulasi batch data baru (~500 baris) untuk memicu retraining.

Pelanggan di test set beku tidak dipakai sebagai sumber batch. Tanpa ini, tiruan
baris test set (dengan customer_id baru) bisa masuk ke train/val -> data leakage.

Contoh:
    python scripts/make_batch.py --n 500 --name batch_001
Lalu commit file data/new_batches/batch_001.csv -> GitHub Actions retrain otomatis.
"""
import argparse
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import load_config  # noqa: E402


def make_batch(src: pd.DataFrame, test_ids: set, n: int, seed: int | None = None) -> pd.DataFrame:
    """Buat n baris simulasi dari pelanggan yang BUKAN anggota test set beku."""
    rng = np.random.default_rng(seed)
    pool = src[~src["customer_id"].isin(test_ids)]
    b = pool.sample(n, replace=True, random_state=rng.integers(1e9)).reset_index(drop=True)
    b["customer_id"] = [str(uuid.uuid4()) for _ in range(len(b))]
    b["watch_hours"] = (b["watch_hours"] * rng.normal(1, 0.1, len(b))).clip(0).round(2)
    b["last_login_days"] = (b["last_login_days"] + rng.integers(-3, 4, len(b))).clip(0, 60)
    b["age"] = (b["age"] + rng.integers(-2, 3, len(b))).clip(18, 70)
    b["avg_watch_time_per_day"] = (b["watch_hours"] / (b["last_login_days"] + 1)).round(2)
    return b


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--name", default="batch_001")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config()
    test_path = ROOT / cfg["data"]["frozen_test_ids"]
    if not test_path.exists():
        raise SystemExit(f"{test_path} belum ada. Jalankan dulu: git pull "
                         "(atau python -m src.pipeline bila GitHub Actions belum pernah berjalan)")

    test_ids = set(pd.read_csv(test_path)["customer_id"])
    batch = make_batch(pd.read_csv(ROOT / cfg["data"]["raw_path"]), test_ids, args.n, args.seed)

    out = ROOT / cfg["data"]["batch_dir"] / f"{args.name}.csv"
    batch.to_csv(out, index=False)
    print(f"Batch {len(batch)} baris -> {out}")
