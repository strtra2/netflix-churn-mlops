# Laporan Pipeline Netflix Churn

**Keputusan:** TETAP: champion v001 lebih baik, v002 disimpan sebagai Rejected

## Audit data
- Baris masuk: 5000, baris bersih: 4990
- Dibuang: null=0, duplikat ID=0, anomali domain=10
- Churn rate: 0.504
- Split: {'train': 3492, 'val': 749, 'test': 749}

## Perbandingan model (test set beku)

| Model | ROC-AUC | F1 | Recall churn | Brier | Region gap max |
|---|---|---|---|---|---|
| random_forest | 0.9982 | 0.9785 | 0.963 | 0.0228 | 0.0138 |
| xgboost | 0.9999 | 0.9933 | 0.9868 | 0.0063 | 0.0173 |

## Baseline sederhana (test set beku, tidak ikut pemilihan champion)

| Model | ROC-AUC | F1 | Recall churn | Brier |
|---|---|---|---|---|
| Logistic Regression (semua fitur) | 0.9737 | 0.9111 | 0.8942 | 0.0656 |
| Logistic Regression (2 kolom) | 0.9276 | 0.8507 | 0.8439 | 0.1074 |
| Decision Tree depth 3 (2 kolom) | 0.9309 | 0.9001 | 0.9418 | 0.0892 |

2 kolom = watch_hours dan last_login_days.

Challenger (terbaik di validation): **xgboost**

## Kriteria keberhasilan

- ✅ roc_auc > 0.90
- ✅ recall_churn > 0.85
- ✅ f1 > 0.85
- ✅ brier < baseline
- ✅ region_gap < 0.03
- ✅ durasi pipeline < 15 menit (0.04 menit)

## Kontribusi fitur (SHAP (mean |value|, fitur hasil encoding))

- last_login_days: 2.22
- avg_watch_time_per_day: 2.1066
- watch_hours: 2.0489
- subscription_type: 1.6622
- number_of_profiles: 1.403
- auto_renew: 1.2597
- engagement_score: 0.6824
- fee_per_profile: 0.6072
- inactivity_bin_15-30: 0.1299
- watch_hours_per_dollar: 0.092

## Ablation last_login_days

| Run | ROC-AUC | F1 | Recall |
|---|---|---|---|
| random_forest (last_login_days=ya) | 0.9982 | 0.9785 | 0.963 |
| xgboost (last_login_days=ya) | 0.9999 | 0.9933 | 0.9868 |
| random_forest (last_login_days=tidak) | 0.9657 | 0.8923 | 0.9312 |
| xgboost (last_login_days=tidak) | 0.9953 | 0.9596 | 0.9735 |
