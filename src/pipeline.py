"""Pipeline end-to-end (dijalankan oleh GitHub Actions di setiap commit data/kode).

Alur: audit data -> split (test beku) -> feature engineering + training RF & XGBoost
-> evaluasi -> deploy gate (F1 val >= 0.85) -> champion vs challenger -> registry.

Pemakaian:
    python -m src.pipeline                 # run normal
    python -m src.pipeline --ablation      # + eksperimen tanpa last_login_days
"""
from __future__ import annotations

import argparse
import copy
import json
import time

from sklearn.dummy import DummyClassifier

from src.baseline import run_baselines
from src.data_audit import audit, load_raw
from src.evaluate import check_criteria, compute_metrics
from src.explain import correlation_report, feature_contributions
from src.features import split_xy
from src.registry import challenger_wins, load_champion_model, promote, register
from src.split import split_data
from src.train import train_all
from src.utils import ROOT, dict_hash, file_hash, get_logger, git_commit, load_config

log = get_logger("pipeline")


def evaluate_on_test(model, train, test, cfg) -> dict:
    X_tr, y_tr = split_xy(train, cfg)
    X_te, y_te = split_xy(test, cfg)
    base = DummyClassifier(strategy="prior").fit(X_tr, y_tr)
    base_brier = compute_metrics(y_te, base.predict_proba(X_te)[:, 1])["brier"]
    return compute_metrics(y_te, model.predict_proba(X_te)[:, 1],
                           regions=test["region"], baseline_brier=base_brier)


def run_ablation(train, val, test, cfg) -> dict:
    out = {}
    for use_login in (True, False):
        c = copy.deepcopy(cfg)
        c["features"]["use_last_login_days"] = use_login
        for cand in train_all(train, val, c):
            m = evaluate_on_test(cand["model"], train, test, c)
            # jangan pakai "|" di nama: terbaca sebagai pemisah kolom di tabel markdown
            out[f"{cand['name']} (last_login_days={'ya' if use_login else 'tidak'})"] = {
                k: m[k] for k in ("roc_auc", "f1", "recall_churn")
            }
    return out


def main(ablation: bool = False) -> dict:
    t0 = time.time()
    cfg = load_config()
    crit = cfg["criteria"]

    # 1. Audit data
    raw, data_files = load_raw(cfg)
    df, audit_report = audit(raw, cfg)

    # 2. Split dengan test set beku
    train, val, test = split_data(df, cfg)

    # 3-4. Feature engineering + training kedua model (tuning di val)
    candidates = train_all(train, val, cfg)

    # 5. Pilih challenger terbaik berdasarkan validation set
    best = max(candidates, key=lambda c: (c["val_metrics"]["f1"], c["val_metrics"]["roc_auc"]))
    for c in candidates:
        c["test_metrics"] = evaluate_on_test(c["model"], train, test, cfg)
    test_m = best["test_metrics"]
    criteria = check_criteria(test_m, crit)

    # 6. Deploy gate (Condition Step): F1 val >= 0.85
    gate_ok = best["val_metrics"]["f1"] >= crit["deploy_min_f1_val"]

    # 7. Champion vs challenger (champion di-skor ulang pada test set beku yang sama)
    champ_info, champ_model = load_champion_model(cfg)
    champ_m = evaluate_on_test(champ_model, train, test, cfg) if champ_model else None
    wins = challenger_wins(test_m, champ_m)

    entry_meta = {
        "model": best["label"],
        "params": best["params"],
        "data_hash": file_hash(data_files),
        "config_hash": dict_hash(cfg),
        "git_commit": git_commit(),
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "val_metrics": best["val_metrics"],
        "test_metrics": {k: v for k, v in test_m.items() if k != "region_gaps"},
    }
    if gate_ok:
        entry = register(best["model"], {**entry_meta, "status": "Approved" if wins else "Rejected"}, cfg)
        if wins:
            promote(entry, cfg)
            decision = f"DEPLOY: {entry['version']} menjadi champion baru"
        else:
            decision = f"TETAP: champion {champ_info['version']} lebih baik, {entry['version']} disimpan sebagai Rejected"
    else:
        decision = "GAGAL GATE: F1 validation < %.2f, model tidak didaftarkan" % crit["deploy_min_f1_val"]
    log.info(decision)

    minutes = (time.time() - t0) / 60
    report = {
        "decision": decision,
        "audit": audit_report,
        "split": {"train": len(train), "val": len(val), "test": len(test)},
        "candidates": {
            c["label"]: {"params": c["params"], "val": c["val_metrics"],
                         "test": {k: v for k, v in c["test_metrics"].items() if k != "region_gaps"}}
            for c in candidates
        },
        "baselines": run_baselines(train, test, cfg),  # pembanding saja, tidak ikut gate
        "challenger": best["label"],
        "challenger_test_metrics": test_m,
        "success_criteria": criteria,
        "champion_before": {"version": champ_info["version"], "test_metrics": champ_m} if champ_info else None,
        "feature_selection": correlation_report(df),
        "feature_contributions": feature_contributions(best["model"], test, cfg),
        "pipeline_minutes": round(minutes, 2),
        "pipeline_under_limit": minutes < crit["max_pipeline_minutes"],
        "traceability": {k: entry_meta[k] for k in ("data_hash", "config_hash", "git_commit")},
    }
    if ablation:
        report["ablation_last_login_days"] = run_ablation(train, val, test, cfg)

    out = ROOT / cfg["reports_dir"]
    out.mkdir(exist_ok=True)
    # encoding eksplisit: default Windows (cp1252) tidak bisa menulis emoji di ringkasan
    (out / "run_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (out / "summary.md").write_text(to_markdown(report), encoding="utf-8")
    log.info("Selesai dalam %.2f menit. Laporan: reports/summary.md", minutes)
    return report


def to_markdown(r: dict) -> str:
    L = ["# Laporan Pipeline Netflix Churn", "", f"**Keputusan:** {r['decision']}", ""]
    a = r["audit"]
    L += ["## Audit data", f"- Baris masuk: {a['rows_in']}, baris bersih: {a['rows_out']}",
          f"- Dibuang: null={a['dropped_null']}, duplikat ID={a['dropped_duplicate_id']}, "
          f"anomali domain={a['dropped_domain_anomaly']}", f"- Churn rate: {a['churn_rate']}",
          f"- Split: {r['split']}", ""]
    L += ["## Perbandingan model (test set beku)", "",
          "| Model | ROC-AUC | F1 | Recall churn | Brier | Region gap max |", "|---|---|---|---|---|---|"]
    for name, c in r["candidates"].items():
        t = c["test"]
        L.append(f"| {name} | {t['roc_auc']} | {t['f1']} | {t['recall_churn']} | {t['brier']} | {t['region_gap_max']} |")
    if "baselines" in r:
        L += ["", "## Baseline sederhana (test set beku, tidak ikut pemilihan champion)", "",
              "| Model | ROC-AUC | F1 | Recall churn | Brier |", "|---|---|---|---|---|"]
        L += [f"| {k} | {v['roc_auc']} | {v['f1']} | {v['recall_churn']} | {v['brier']} |"
              for k, v in r["baselines"].items()]
        L += ["", "2 kolom = watch_hours dan last_login_days."]
    L += ["", f"Challenger (terbaik di validation): **{r['challenger']}**", "", "## Kriteria keberhasilan", ""]
    L += [f"- {'✅' if ok else '❌'} {k}" for k, ok in r["success_criteria"].items()]
    L.append(f"- {'✅' if r['pipeline_under_limit'] else '❌'} durasi pipeline < 15 menit ({r['pipeline_minutes']} menit)")
    fc = r["feature_contributions"]
    L += ["", f"## Kontribusi fitur ({fc['method']})", ""] + [f"- {k}: {v}" for k, v in fc["top"].items()]
    if "ablation_last_login_days" in r:
        L += ["", "## Ablation last_login_days", "", "| Run | ROC-AUC | F1 | Recall |", "|---|---|---|---|"]
        L += [f"| {k} | {v['roc_auc']} | {v['f1']} | {v['recall_churn']} |"
              for k, v in r["ablation_last_login_days"].items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", action="store_true")
    main(ablation=ap.parse_args().ablation)
