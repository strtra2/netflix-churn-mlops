"""System Validation: robustness (pulih dari kegagalan) & scalability (beban data naik).

Pemakaian:
    python scripts/system_validation.py robustness
    python scripts/system_validation.py scalability --sizes 5000 20000 50000 100000

Robustness: menyuntikkan data rusak (null, duplikat, nilai mustahil, kategori asing)
dan batch dengan skema salah, lalu menunjukkan bahwa pipeline:
  - membuang baris rusak tanpa crash,
  - menolak batch berskema salah (CI berhenti sebelum training),
  - tetap memakai champion lama bila model baru gagal gate.
Scalability: mengukur waktu audit + feature engineering + training saat data diperbesar.
"""
import argparse
import copy
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_audit import SchemaError, audit, validate_schema  # noqa: E402
from src.registry import challenger_wins  # noqa: E402
from src.split import split_data  # noqa: E402
from src.train import train_all  # noqa: E402
from src.utils import load_config  # noqa: E402

RAW = ROOT / "data" / "raw" / "netflix_customer_churn.csv"


def robustness():
    cfg = load_config()
    df = pd.read_csv(RAW)
    rng = np.random.default_rng(0)
    bad = df.sample(500, random_state=0).copy()
    bad["customer_id"] = [f"inj-{i}" for i in range(len(bad))]
    idx = bad.index.to_numpy().copy()
    rng.shuffle(idx)
    g = np.array_split(idx, 5)
    bad.loc[g[0], "watch_hours"] = np.nan
    bad.loc[g[1], "customer_id"] = df["customer_id"].iloc[0]
    bad.loc[g[2], "age"] = -3
    bad.loc[g[3], "avg_watch_time_per_day"] = 99
    bad.loc[g[4], "subscription_type"] = "Ultra"

    print("== 1. Data rusak disuntikkan (500 baris) ==")
    clean, rep = audit(pd.concat([df, bad], ignore_index=True), cfg)
    print(f"   masuk {rep['rows_in']} -> bersih {rep['rows_out']} | null={rep['dropped_null']} "
          f"dup={rep['dropped_duplicate_id']} anomali={rep['dropped_domain_anomaly']}")

    print("== 2. Batch dengan skema salah ==")
    try:
        validate_schema(df.drop(columns=["watch_hours"]), cfg)
        print("   [X] tidak terdeteksi")
    except SchemaError as e:
        print(f"   [OK] ditolak: {e}  -> job CI gagal, training tidak jalan")

    print("== 3. Model baru lebih buruk dari champion ==")
    champ = {"roc_auc": 0.99, "f1": 0.97}
    weak = {"roc_auc": 0.80, "f1": 0.70}
    print(f"   challenger_wins={challenger_wins(weak, champ)} -> champion lama tetap dipakai")


def scalability(sizes):
    cfg = load_config()
    cfg["models"]["random_forest"]["param_grid"] = {"n_estimators": [200], "max_depth": [12]}
    cfg["models"]["xgboost"]["param_grid"] = {"n_estimators": [200], "max_depth": [5], "learning_rate": [0.1]}
    base = pd.read_csv(RAW)
    print(f"{'baris':>8} | {'audit (s)':>9} | {'train 2 model (s)':>17} | {'total (s)':>9}")
    for n in sizes:
        d = base.sample(n, replace=True, random_state=n).reset_index(drop=True)
        d["customer_id"] = [f"c{i}" for i in range(n)]
        c = copy.deepcopy(cfg)
        c["data"]["frozen_test_ids"] = str(Path(tempfile.gettempdir()) / f"scal_test_ids_{n}.csv")
        Path(c["data"]["frozen_test_ids"]).unlink(missing_ok=True)
        t0 = time.time()
        clean, _ = audit(d, c)
        tr, va, _ = split_data(clean, c)
        t1 = time.time()
        train_all(tr, va, c)
        t2 = time.time()
        print(f"{n:>8} | {t1 - t0:>9.2f} | {t2 - t1:>17.2f} | {t2 - t0:>9.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["robustness", "scalability"])
    ap.add_argument("--sizes", type=int, nargs="+", default=[5000, 20000, 50000])
    a = ap.parse_args()
    import logging
    logging.disable(logging.INFO)
    robustness() if a.mode == "robustness" else scalability(a.sizes)
