# Netflix Customer Churn Prediction System (MLOps)

Proyek ini memprediksi pelanggan Netflix yang akan berhenti berlangganan (churn) dengan **Random Forest** dan **XGBoost**, dijalankan sebagai pipeline MLOps end-to-end. Setiap push data atau kode ke GitHub otomatis menjalankan audit data, training ulang, evaluasi, dan pemilihan model terbaik (champion vs challenger).

- **Dataset:** *Netflix Customer Churn and Engagement Analytics* (Kaggle), 5.000 baris, 14 kolom, churn rate sekitar 50%.
- **Hasil terakhir:** champion v001 (XGBoost) mencapai ROC-AUC 0,9999 dan F1 0,9934 di test set. Angka setinggi ini kemungkinan besar karena dataset sintetis; lihat [Keterbatasan](#keterbatasan).

## Daftar isi

1. [Persyaratan](#persyaratan)
2. [Instalasi pertama kali](#instalasi-pertama-kali)
3. [Setiap kali mulai bekerja](#setiap-kali-mulai-bekerja)
4. [Menjalankan demo](#menjalankan-demo)
5. [Perintah lain](#perintah-lain)
6. [Struktur proyek](#struktur-proyek)
7. [Alur pipeline](#alur-pipeline)
8. [Alur MLOps di GitHub](#alur-mlops-di-github)
9. [Retraining dengan batch baru](#retraining-dengan-batch-baru)
10. [Model registry dan traceability](#model-registry-dan-traceability)
11. [Keterbatasan](#keterbatasan)
12. [Mengatasi masalah](#mengatasi-masalah)
13. [Opsional: Amazon SageMaker](#opsional-amazon-sagemaker)
14. [Penggunaan AI](#penggunaan-ai)

## Persyaratan

- **Python 3.13.** Versi library dikunci di `requirements-lock.txt` untuk Python 3.13, sama dengan GitHub Actions.
- **Git**, untuk mengambil hasil training dari GitHub.
- **Windows 10/11, Linux, atau macOS.** Panduan di bawah memakai PowerShell di Windows; perintah Linux/macOS ditulis terpisah bila berbeda.

## Instalasi pertama kali

Cukup sekali per komputer. Jalankan dari folder proyek, yaitu folder yang berisi `README.md` ini.

**Windows (PowerShell):**

```powershell
git clone https://github.com/strtra2/netflix-churn-mlops.git
cd netflix-churn-mlops
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt -c requirements-lock.txt
pytest
```

**Linux/macOS:**

```bash
git clone https://github.com/strtra2/netflix-churn-mlops.git
cd netflix-churn-mlops
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt -c requirements-lock.txt
pytest
```

Instalasi berhasil bila `pytest` menampilkan semua tes lulus (`passed`).

Jika PowerShell menolak aktivasi dengan pesan `running scripts is disabled on this system`, jalankan perintah berikut, lalu ulangi aktivasinya. Izin ini hanya berlaku di terminal yang sedang dibuka.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Setiap kali mulai bekerja

1. Buka terminal di folder proyek dan aktifkan `.venv`:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   Pastikan `(.venv)` muncul di awal baris terminal. **Tanpa `.venv`, Python global dipakai**, dan versi library-nya bisa tidak cocok dengan model yang tersimpan.

2. Ambil hasil training terbaru dari GitHub:

   ```powershell
   git pull
   ```

   GitHub Actions meng-commit model dan laporan baru setiap kali selesai training. Tanpa `git pull`, salinan lokal tertinggal dari GitHub.

Untuk keluar dari `.venv`, ketik `deactivate`. Untuk menghentikan program yang sedang berjalan, tekan **Ctrl + C**.

## Menjalankan demo

Untuk demo atau presentasi, cukup satu perintah:

```powershell
python scripts/run_demo.py --zip
```

Perintah ini menjalankan lima uji secara berurutan, lalu menyimpan hasilnya di `hasil_demo/demo_YYYY-MM-DD_HH-MM-SS/`. Waktunya sekitar 1 menit. Opsi `--zip` juga membuat file ZIP siap kirim.

```text
hasil_demo/demo_2026-12-03_19-28-47/
├── 00_ringkasan.md        status tiap uji, commit Git, versi Python
├── 01_unit_test.txt
├── 02_audit_data.txt
├── 03_robustness.txt
├── 04_scalability.txt     (5.000, 20.000, dan 50.000 baris)
├── 05_pipeline.txt
├── laporan/               summary.md, run_report.json
├── registry_demo/         registry.json, champion.json
└── data_uji/              test_ids.csv
```

- **Aman untuk proyek:** demo berjalan di salinan sementara, jadi model, laporan, dan data asli tidak berubah.
- **Folder baru setiap kali:** hasil demo lama tidak ditimpa. Folder `hasil_demo/` tidak ikut di-commit.
- **Arti `LULUS` pada pipeline:** prosesnya selesai tanpa error. Untuk menilai modelnya, buka `laporan/summary.md`.
- **Batch ikut dipakai:** semua file di `data/new_batches/` ikut diuji.

Untuk membuka folder hasil di Windows: `explorer hasil_demo`.

## Perintah lain

| Tujuan | Perintah | Mengubah proyek? |
| --- | --- | --- |
| Semua demo test | `python scripts/run_demo.py --zip` | Tidak |
| Unit test | `pytest` | Tidak |
| Lint (seperti di CI) | `ruff check src tests scripts sagemaker` | Tidak |
| Validasi skema data | `python -m src.data_audit` | Tidak |
| Uji robustness | `python scripts/system_validation.py robustness` | Tidak |
| Uji scalability | `python scripts/system_validation.py scalability --sizes 5000 20000 50000` | Tidak |
| Cek batch dari kebocoran data | `python scripts/check_leakage.py data/new_batches/NAMA.csv` | Tidak |
| Membuat batch simulasi | `python scripts/make_batch.py --n 500 --name NAMA` | **Ya**: menambah data training |
| Pipeline penuh | `python -m src.pipeline --ablation` | **Ya**: menambah model ke registry dan menimpa laporan |

**Jangan jalankan `python -m src.pipeline` di salinan lokal untuk demo.** Training resmi dilakukan oleh GitHub Actions; perubahan lokal pada `models/` dan `reports/` akan bertabrakan dengan hasil dari GitHub. Pakai `run_demo.py` untuk demo.

## Struktur proyek

```text
configs/config.yaml          semua parameter: skema, aturan audit, split, grid tuning, kriteria
data/raw/                    dataset awal
data/new_batches/            batch data baru (~500 baris); push untuk memicu training ulang
data/splits/test_ids.csv     ID test set beku (dibuat otomatis pada run pertama)
models/                      registry model (diisi oleh GitHub Actions)
reports/                     laporan run terakhir (diisi oleh GitHub Actions)
src/
  data_audit.py              validasi skema, filter null, duplikat, dan anomali
  split.py                   split 70/15/15 stratified dengan test set beku
  features.py                feature engineering, encoding, scaling
  models.py                  Model A (Random Forest), Model B (XGBoost)
  train.py                   tuning hyperparameter di validation set
  baseline.py                Logistic Regression dan model 2 kolom (hanya pembanding)
  evaluate.py                ROC-AUC, F1, recall, Brier, selisih churn rate per region
  explain.py                 korelasi fitur dan kontribusi fitur (SHAP)
  registry.py                model registry dan gate champion vs challenger
  model_io.py                memuat model yang dibuat di sistem operasi lain
  pipeline.py                menjalankan semua tahap di atas
scripts/
  run_demo.py                menjalankan semua demo test ke hasil_demo/
  make_batch.py              membuat batch data simulasi tanpa pelanggan test set
  check_leakage.py           memeriksa apakah batch berasal dari test set
  system_validation.py       uji robustness dan scalability
tests/                       unit test (dijalankan di CI)
sagemaker/                   versi AWS: SageMaker Pipelines dan deploy endpoint
docs/                        catatan penggunaan AI
.github/workflows/mlops.yml  workflow GitHub Actions
```

## Alur pipeline

1. **Audit data:** menggabungkan `data/raw` dengan semua file di `data/new_batches`, memvalidasi skema, lalu membuang baris kosong, `customer_id` duplikat, dan nilai di luar batas logis. Contohnya umur di bawah 18, `watch_hours` negatif, `avg_watch_time_per_day` di atas 24 jam, `monthly_fee` 0, dan jenis langganan yang tidak dikenal.
2. **Split:** 70/15/15 stratified. Test set dibekukan sejak run pertama, sehingga data baru hanya masuk ke train/validation dan semua model dinilai dengan test set yang sama.
3. **Feature engineering:** `fee_per_profile`, `watch_hours_per_dollar`, `engagement_score`, binning `last_login_days` dan `age`, `is_multi_profile`, `screen_size`, `auto_renew`, ordinal encoding `subscription_type`, one-hot encoding, dan StandardScaler. `monthly_fee` dibuang setelah dipakai untuk fitur rasio karena identik 1:1 dengan `subscription_type`.
4. **Training:** Random Forest dan XGBoost, masing-masing dengan grid search kecil yang dinilai di validation set.
5. **Evaluasi:** kedua model diuji di test set beku, lalu dicek terhadap kriteria keberhasilan. Tiga model sederhana ikut dilatih sebagai pembanding, tetapi tidak ikut pemilihan champion.
6. **Gate:** model terbaik harus mencapai F1 validation ≥ 0,85. Setelah itu model dibandingkan dengan champion aktif: ROC-AUC test lebih tinggi menang, dan bila sama, F1 yang menentukan. Model yang kalah tetap dicatat di registry sebagai `Rejected`.

Kriteria keberhasilan (dari `configs/config.yaml`):

| Kriteria | Ambang | Diukur di |
| --- | --- | --- |
| F1 (syarat registrasi model) | ≥ 0,85 | Validation set |
| ROC-AUC | > 0,90 | Test set |
| Recall kelas churn | > 0,85 | Test set |
| F1 | > 0,85 | Test set |
| Brier score | Lebih kecil dari baseline yang selalu menebak churn rate | Test set |
| Selisih churn rate per region | < 0,03 | Test set |
| Durasi pipeline | < 15 menit | Per run |

## Alur MLOps di GitHub

Setiap push ke `main` yang mengubah data, kode, konfigurasi, tes, atau requirements menjalankan workflow `.github/workflows/mlops.yml`:

1. **ci:** `ruff`, `pytest`, dan validasi skema data. Kalau gagal, training tidak dijalankan.
2. **train:** pipeline lengkap dengan ablation. Ringkasan muncul di halaman run (Summary), laporan diunggah sebagai artifact, lalu `models/`, `reports/`, dan `data/splits/` di-commit balik oleh `github-actions[bot]` dengan pesan `[skip ci]` agar tidak terjadi loop.
3. **sagemaker:** hanya berjalan bila variabel `USE_SAGEMAKER` bernilai `true`.

Setelah run selesai, jalankan `git pull` agar salinan lokal mendapat model dan laporan terbaru.

**GitHub Actions berjalan di Linux** (`ubuntu-latest`), sedangkan pengembangan lokal bisa di Windows. XGBoost menyimpan satu nilai konfigurasi secara berbeda di kedua sistem, sehingga model buatan Linux tidak bisa dibuka biasa di Windows. `src/model_io.py` menangani ini otomatis: model dari sistem mana pun dimuat dengan pohon keputusan dan prediksi yang identik, tanpa mengubah file modelnya.

Pengaturan repo yang diperlukan: **Settings → Actions → General → Workflow permissions → Read and write permissions**, agar workflow bisa meng-commit hasil training.

## Retraining dengan batch baru

Batch simulasi dibuat dari data awal **tanpa pelanggan test set**, lalu diperiksa sebelum di-push:

```powershell
python scripts/make_batch.py --n 500 --name batch_002
python scripts/check_leakage.py data/new_batches/batch_002.csv
git add data/new_batches/batch_002.csv
git commit -m "data: tambah batch_002"
git push
```

- **Pada hasil pengecekan, baris `berasal dari test set` harus bernilai 0.** Jangan push batch yang gagal pengecekan.
- **Selalu pakai nama baru** (`batch_002`, `batch_003`, dan seterusnya). Nama yang sudah ada ditimpa tanpa peringatan.
- **Batch untuk uji lokal** (misalnya `batch_uji.csv`) harus dihapus sebelum commit, karena semua file di `data/new_batches/` ikut dipakai training di GitHub.
- `make_batch.py` butuh `data/splits/test_ids.csv`. Jika file itu belum ada, jalankan `git pull` dulu.

## Model registry dan traceability

| File | Isi |
| --- | --- |
| `models/registry.json` | Riwayat semua versi model beserta metrik dan asal-usulnya |
| `models/champion.json` | Model yang sedang dipakai (champion) |
| `models/vXXX/model.joblib` | File model tiap versi |
| `reports/summary.md` | Ringkasan run terakhir, mudah dibaca |
| `reports/run_report.json` | Detail run terakhir |

Status model di registry:

- **`Approved`**: lolos syarat F1 validation dan mengalahkan champion sebelumnya.
- **`Rejected`**: lolos syarat F1 validation, tetapi tidak mengalahkan champion.
- **`Invalid`**: ditandai manual karena masalah data (tidak diberikan otomatis oleh pipeline).

Setiap versi mencatat `git_commit` (kode), `data_hash` (isi file data), dan `config_hash` (konfigurasi), sehingga setiap model bisa dilacak ke kode dan data yang membuatnya. Model yang dilatih sebelum proyek menjadi repo Git tercatat `unknown`. `.gitattributes` menjaga isi file CSV agar `data_hash` sama di Windows dan Linux.

## Keterbatasan

- **Dataset kemungkinan besar sintetis.** Hanya dengan `watch_hours` dan `last_login_days`, Logistic Regression mencapai ROC-AUC 0,930 dan decision tree kedalaman 3 mencapai 0,940 (5-fold cross-validation pada 4.990 baris data awal yang sudah diaudit). Pola ini menunjukkan sinyal engagement yang sangat kuat, tetapi tidak membuktikan cara label dibuat. Performa serupa tidak bisa diharapkan pada data produksi nyata.
- **Batch baru adalah simulasi** dari data awal, bukan pelanggan baru. Pelanggan test set dikecualikan, tetapi baris yang mirip masih bisa terbagi antara train dan validation, sehingga skor validation bisa terlalu optimistis.
- **Test set beku juga dipakai untuk memilih champion**, sehingga skor champion bisa sedikit terlalu optimistis.
- **Bagian SageMaker belum pernah dijalankan.**

## Mengatasi masalah

| Gejala | Penyebab | Solusi |
| --- | --- | --- |
| `NameError: name 'scripts' is not defined`, dengan tanda `>>>` di terminal | Perintah diketik di dalam Python interaktif | Keluar dengan `exit()`, lalu jalankan dari PowerShell dengan `python` di depannya |
| `running scripts is disabled on this system` saat aktivasi | Kebijakan keamanan PowerShell | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, lalu aktifkan ulang |
| `NotImplementedError` dari pandas, atau path error berisi `Python313\Lib\site-packages` | `.venv` tidak aktif, jadi Python global dengan library lama dipakai | Aktifkan `.venv` dan pastikan `(.venv)` muncul |
| `ModuleNotFoundError: No module named 'src'` | Perintah dijalankan dari folder lain | Pindah ke folder proyek (yang berisi `README.md`) |
| `XGBoostError: input stream corrupted` | Kode lokal versi lama tanpa `src/model_io.py` | `git pull` untuk mengambil versi terbaru |
| `test_ids.csv belum ada` saat membuat batch | Test set belum diambil dari GitHub | `git pull` |
| `git pull` gagal karena ada perubahan lokal di `models/` atau `reports/` | Pipeline sempat dijalankan di salinan lokal | `git restore models reports data/splits`, lalu `git pull` |
| `deactivate is not recognized` | `.venv` memang tidak aktif | Tidak perlu tindakan |

Jika error lain muncul saat demo, lihat file log tahap yang gagal di folder `hasil_demo` terbaru, misalnya `05_pipeline.txt`.

## Opsional: Amazon SageMaker

Job `sagemaker` di workflow hanya berjalan bila repository variable `USE_SAGEMAKER` bernilai `true`. Isinya:

- `sagemaker/run_pipeline.py`: SageMaker Pipeline dengan urutan Processing (audit dan split), Training RF dan XGBoost secara paralel, Evaluation, Condition (F1 validation ≥ 0,85), lalu Register ke Model Registry dengan status Approved.
- `sagemaker/deploy.py`: membandingkan model Approved terbaru (challenger) dengan model yang sedang dipakai endpoint (champion). Bila challenger lebih baik, endpoint diperbarui tanpa downtime.

Yang perlu disiapkan di AWS dan GitHub:

| Jenis | Nama | Isi |
| --- | --- | --- |
| Variable | `USE_SAGEMAKER` | `true` |
| Variable | `AWS_REGION` | mis. `ap-southeast-1` |
| Secret | `AWS_ROLE_ARN` | IAM Role yang bisa di-assume GitHub via OIDC (trust ke `token.actions.githubusercontent.com`) |
| Secret | `SAGEMAKER_EXEC_ROLE_ARN` | IAM Role eksekusi SageMaker (akses S3 dan SageMaker) |

Endpoint SageMaker dikenakan biaya selama aktif. Hapus endpoint setelah demo selesai.

## Penggunaan AI

Sebagian perbaikan, pengujian, dan dokumentasi dibuat dengan bantuan Claude Code. Rinciannya ada di [`docs/ai_usage_claude_code.md`](docs/ai_usage_claude_code.md).
