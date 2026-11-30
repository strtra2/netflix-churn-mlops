# Laporan Pipeline Netflix Churn

**Keputusan:** DEPLOY: v001 menjadi champion baru

## Audit data
- Baris masuk: 5000, baris bersih: 4990
- Dibuang: null=0, duplikat ID=0, anomali domain=10
- Churn rate: 0.504
- Split: {'train': 3492, 'val': 749, 'test': 749}

## Perbandingan model (test set beku)

| Model | ROC-AUC | F1 | Recall churn | Brier | Region gap max |
|---|---|---|---|---|---|
| random_forest | 0.9991 | 0.9798 | 0.9603 | 0.0216 | 0.0148 |
| xgboost | 0.9999 | 0.9934 | 0.9894 | 0.005 | 0.0188 |

## Baseline sederhana (test set beku, tidak ikut pemilihan champion)

| Model | ROC-AUC | F1 | Recall churn | Brier |
|---|---|---|---|---|
| Logistic Regression (semua fitur) | 0.9737 | 0.9113 | 0.8968 | 0.065 |
| Logistic Regression (2 kolom) | 0.9283 | 0.8465 | 0.8386 | 0.1074 |
| Decision Tree depth 3 (2 kolom) | 0.9336 | 0.8963 | 0.9259 | 0.0898 |

2 kolom = watch_hours dan last_login_days.

Challenger (terbaik di validation): **xgboost**

## Kriteria keberhasilan

- ✅ roc_auc > 0.90
- ✅ recall_churn > 0.85
- ✅ f1 > 0.85
- ✅ brier < baseline
- ✅ region_gap < 0.03
- ✅ durasi pipeline < 15 menit (0.05 menit)

## Kontribusi fitur (Permutation importance (penurunan ROC-AUC, kolom mentah))

- watch_hours: 0.1326
- last_login_days: 0.0889
- avg_watch_time_per_day: 0.0686
- number_of_profiles: 0.0418
- subscription_type: 0.0268
- payment_method: 0.0212
- monthly_fee: 0.0006
- region: 0.0
- gender: 0.0
- device: 0.0

## Ablation last_login_days

| Run | ROC-AUC | F1 | Recall |
|---|---|---|---|
| random_forest (last_login_days=ya) | 0.9991 | 0.9798 | 0.9603 |
| xgboost (last_login_days=ya) | 0.9999 | 0.9934 | 0.9894 |
| random_forest (last_login_days=tidak) | 0.9665 | 0.9063 | 0.9339 |
| xgboost (last_login_days=tidak) | 0.9939 | 0.958 | 0.9656 |
