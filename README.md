# Netflix Customer Churn Prediction System (MLOps)

Prediksi churn pelanggan Netflix dengan **Random Forest** dan **XGBoost**, dijalankan sebagai pipeline MLOps end-to-end. Setiap kali ada commit data/kode, GitHub Actions otomatis menjalankan audit data, feature engineering, retraining, evaluasi, dan gate champion vs challenger.

Dataset: *Netflix Customer Churn and Engagement Analytics* (Kaggle), 5.000 baris, 14 kolom.

## Struktur

```
configs/config.yaml        # semua parameter: skema, aturan audit, split, grid tuning, kriteria
data/raw/                  # dataset awal
data/new_batches/          # batch data baru (~500 baris) -> commit untuk memicu retrain
data/splits/test_ids.csv   # ID test set beku (dibuat otomatis pada run pertama)
src/
  data_audit.py            # validasi skema, filter null / duplikat / anomali domain
  split.py                 # split 70/15/15 stratified, test set dibekukan
  features.py              # feature engineering + encoding + scaling
  models.py                # Model A (Random Forest), Model B (XGBoost)
  train.py                 # tuning hyperparameter pada validation set
  baseline.py              # Logistic Regression & model 2 kolom (pembanding di laporan)
  evaluate.py              # ROC-AUC, F1, recall, Brier, selisih churn rate per region
  explain.py               # korelasi fitur + SHAP / permutation importance
  registry.py              # model registry lokal + champion vs challenger
  pipeline.py              # menjalankan semua tahap di atas
scripts/make_batch.py      # membuat batch data simulasi
scripts/check_leakage.py   # cek apakah batch simulasi berasal dari test set
scripts/run_demo.py        # menjalankan semua demo test -> hasil_demo/
tests/                     # unit test (dijalankan di CI)
sagemaker/                 # versi AWS: SageMaker Pipelines + deploy endpoint
.github/workflows/mlops.yml
```

## Menjalankan secara lokal

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt -c requirements-lock.txt   # Python 3.13, versi sama dengan CI

pytest                                  # unit test
python -m src.data_audit                # validasi skema
python -m src.pipeline                  # pipeline penuh
python -m src.pipeline --ablation       # + eksperimen tanpa last_login_days
```

Hasilnya ada di `reports/summary.md` (ringkasan), `reports/run_report.json` (detail), dan `models/registry.json` (riwayat semua versi model).

## Alur pipeline

1. **Audit data**: menggabungkan `data/raw` dengan semua file di `data/new_batches`, validasi skema, lalu membuang baris null, `customer_id` duplikat, dan nilai di luar batas logis (age < 18, watch_hours < 0, avg_watch_time_per_day > 24, dst.).
2. **Split**: 70/15/15 stratified. Test set dibekukan sejak run pertama, sehingga data baru hanya masuk ke train/val dan semua model dibandingkan pada test set yang sama.
3. **Feature engineering**: `fee_per_profile`, `watch_hours_per_dollar`, `engagement_score`, binning `last_login_days` & `age`, `is_multi_profile`, `screen_size`, `auto_renew`, ordinal encoding `subscription_type`, one-hot encoding, StandardScaler. `monthly_fee` dibuang setelah dipakai untuk fitur rasio karena identik 1:1 dengan `subscription_type`.
4. **Training**: Random Forest dan XGBoost, masing-masing dengan grid search kecil yang dinilai pada validation set.
5. **Evaluasi**: kedua model diuji pada test set beku, lalu dicek terhadap kriteria keberhasilan.
6. **Gate**: model terbaik harus punya F1 validation ≥ 0,85. Setelah itu dibandingkan dengan champion aktif (ROC-AUC test, lalu F1). Kalau lebih baik, model menjadi champion baru. Kalau tidak, model tetap dicatat di registry sebagai `Rejected`.

## Keterbatasan

- **Dataset kemungkinan besar sintetis.** Hanya dengan `watch_hours` dan `last_login_days`, Logistic Regression mencapai ROC-AUC 0,930 dan decision tree kedalaman 3 mencapai 0,940 (5-fold CV pada 4.990 baris data awal yang sudah diaudit). Pola ini menunjukkan sinyal engagement yang sangat kuat, tetapi tidak membuktikan cara label dibuat. Performa serupa tidak bisa diharapkan pada data produksi nyata.
- **Batch baru adalah simulasi** dari data awal, bukan pelanggan baru. Pelanggan test set dikecualikan, tetapi baris yang mirip masih bisa terbagi antara train dan validation, sehingga skor validation bisa terlalu optimistis.
- **Test set beku juga dipakai untuk memilih champion**, sehingga skor champion bisa sedikit terlalu optimistis.

## Memicu retrain dengan batch baru

```bash
python scripts/make_batch.py --n 500 --name batch_002
git add data/new_batches/batch_002.csv
git commit -m "data: tambah batch_002"
git push
```

## Setup GitHub Actions

1. Buat repo, lalu push isi folder ini ke branch `main`.
2. Buka **Settings → Actions → General → Workflow permissions**, lalu pilih **Read and write permissions**. Ini diperlukan agar workflow bisa meng-commit registry model dan laporan kembali ke repo.
3. Setiap push akan menjalankan:
   - **ci**: `ruff` lint, `pytest`, dan validasi skema. Kalau gagal, training tidak dijalankan.
   - **train**: pipeline lengkap. Ringkasan muncul di halaman run (Summary), laporan diunggah sebagai artifact, dan `models/` + `reports/` di-commit balik dengan pesan `[skip ci]` supaya tidak terjadi loop.

## Opsional: Amazon SageMaker

Job `sagemaker` di workflow hanya jalan kalau repository variable `USE_SAGEMAKER` bernilai `true`. Isinya:

- `sagemaker/run_pipeline.py`: SageMaker Pipeline dengan urutan Processing (audit + split) → Training RF & XGBoost secara paralel → Evaluation → Condition (F1 val ≥ 0,85) → Register ke Model Registry dengan status Approved.
- `sagemaker/deploy.py`: membandingkan model Approved terbaru (challenger) dengan model yang sedang dipakai endpoint (champion). Kalau challenger lebih baik, endpoint di-update tanpa downtime.

Yang perlu disiapkan di AWS / GitHub:

| Jenis | Nama | Isi |
|---|---|---|
| Variable | `USE_SAGEMAKER` | `true` |
| Variable | `AWS_REGION` | mis. `ap-southeast-1` |
| Secret | `AWS_ROLE_ARN` | IAM Role yang bisa di-assume GitHub via OIDC (trust ke `token.actions.githubusercontent.com`) |
| Secret | `SAGEMAKER_EXEC_ROLE_ARN` | IAM Role eksekusi SageMaker (akses S3 + SageMaker) |

Catatan: endpoint SageMaker dikenakan biaya selama aktif. Hapus endpoint setelah demo selesai.

## Demo test (semua hasil dalam satu folder)

```bash
python scripts/run_demo.py          # tambahkan --zip untuk membuat file .zip
```

Menjalankan unit test, audit data, robustness, scalability, dan pipeline + ablation, lalu menyimpan semua hasilnya di `hasil_demo/demo_YYYY-MM-DD_HH-MM-SS/`. Mulai dari `00_ringkasan.md`. Demo berjalan di salinan sementara, jadi registry, laporan, dan data asli tidak berubah. Folder `hasil_demo/` tidak ikut di-commit.

## System Validation (robustness & scalability)

```bash
python scripts/system_validation.py robustness
python scripts/system_validation.py scalability --sizes 5000 20000 50000 100000
```

- **Robustness**: data rusak (null, ID duplikat, nilai mustahil, kategori asing) dibuang otomatis tanpa membuat pipeline crash. Batch dengan skema salah ditolak di CI sehingga training tidak jalan. Model baru yang lebih buruk tidak menggantikan champion.
- **Scalability**: mengukur waktu audit dan training saat jumlah data diperbesar.
