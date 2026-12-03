# AI Usage Appendix: Claude Code

Draf ini hanya mencakup pekerjaan Claude Code (model Claude Opus 5.5) di VS Code pada 30 November 2026. Penggunaan alat AI lain, termasuk untuk membuat versi awal proyek, perlu dicatat terpisah oleh tim.

## Perubahan yang dibuat

| Bagian | Perubahan | Alasan |
| --- | --- | --- |
| `src/pipeline.py` | Laporan ditulis dalam UTF-8; nama run ablation diperbaiki | Emoji membuat pipeline berhenti di Windows; tanda `\|` merusak tabel |
| `src/registry.py`, `tests/test_evaluate_registry.py` | Path model selalu memakai `/`, disertai pengecekan | Path Windows tidak terbaca di Linux (GitHub Actions) |
| `models/champion.json`, `models/registry.json` | Path v001 diperbaiki | Menyesuaikan format baru |
| `requirements-lock.txt`, `.github/workflows/mlops.yml` | Versi library dikunci; job `ci` dan `train` memakai Python 3.13 | Model tersimpan bisa gagal dimuat dengan versi library lain |
| `scripts/run_demo.py` | Skrip baru: menjalankan semua demo test dan mengumpulkan hasilnya, dengan opsi ZIP | Hasil demo tersimpan rapi tanpa mengubah model, data, dan laporan asli |
| `scripts/system_validation.py` | Memakai folder sementara bawaan sistem | `/tmp` bukan folder sementara standar di Windows |
| `scripts/make_batch.py`, `tests/test_make_batch.py` | Pelanggan test set dikecualikan, disertai tes | Mencegah kebocoran data ke test set |
| `scripts/check_leakage.py` | Skrip baru untuk memeriksa batch simulasi | Agar bukti kebocoran bisa diperiksa ulang |
| `data/new_batches/batch_001.csv` | Diganti dengan batch baru (`--seed 42`) | Batch lama mengandung kebocoran data |
| `models/` (registry dan champion) | v003 ditandai `Invalid`, v001 dipulihkan sebagai champion, v004 ditambahkan lewat training ulang | Lihat bagian "Mengapa v003 tidak valid" |
| `reports/` | `summary.md` sempat dibuat ulang dari laporan yang ada; kedua laporan lalu diperbarui oleh training v004 | Ringkasan sebelumnya kosong; laporan lalu memakai batch bersih |
| `src/baseline.py`, `tests/test_baseline.py`, `src/pipeline.py` | Model pembanding sederhana ditambahkan ke laporan | Mengukur peningkatan RF dan XGBoost; tidak ikut pemilihan champion |
| `src/utils.py`, `scripts/run_demo.py`, `.gitattributes` | Commit diteruskan ke demo; isi CSV dijaga tetap sama oleh Git | Mendukung traceability di Windows dan Linux |
| `README.md`, `.gitignore` | Panduan dan keterbatasan ditambahkan; hasil demo dan cadangan dikecualikan dari Git | Dokumentasi dan kerapian repo |
| `src/model_io.py`, `src/registry.py`, `tests/test_model_io.py` (3 Desember 2026) | Model champion dimuat dengan loader yang tetap bisa membaca model XGBoost dari sistem operasi lain | Model v001 buatan GitHub Actions (Linux) gagal dimuat di Windows ("input stream corrupted"), sehingga pipeline dan demo gagal |
| `src/explain.py`, `tests/test_explain.py` (3 Desember 2026) | Nama fitur diambil dari langkah encoding; kegagalan SHAP dicatat di log | SHAP selalu gagal tanpa pesan, sehingga laporan selalu memakai permutation importance |
| `configs/config.yaml`, `tests/test_data_audit.py` (3 Desember 2026) | Batas minimum `monthly_fee` menjadi 0,01 | Biaya 0 lolos audit, lalu membuat training gagal karena pembagian dengan nol |

## Mengapa v003 tidak valid

1. v003 dilatih setelah `batch_001.csv` versi lama ditambahkan. Training ini tidak dijalankan oleh Claude Code.
2. `make_batch.py` versi lama mengambil sampel dari seluruh data awal, termasuk test set. Setiap baris diberi `customer_id` baru, sehingga pemisahan berdasarkan ID tidak mengenalinya. Label churn tidak berubah.
3. Tiap baris batch dicocokkan dengan data awal: 9 kolom harus sama persis, sedangkan selisih `age` maksimal 2, `last_login_days` maksimal 3, dan `watch_hours` maksimal 50% (ditambah toleransi pembulatan 0,01). Semua 500 baris cocok dengan tepat satu pelanggan, dan **54 baris (10,8%) berasal dari test set**.
4. Baris tersebut masuk ke data train/validation, sehingga skor test v003 tidak lagi independen. v003 sempat menggantikan v001 dengan ROC-AUC yang sama (0,9999) dan F1 yang sedikit lebih tinggi (0,9947 dibanding 0,9934). Besarnya pengaruh kebocoran terhadap skor tidak diukur.

Status `Invalid` dan alasannya (`invalid_reason`) ditulis langsung ke `registry.json` lewat **skrip sekali pakai**, setelah disetujui pengguna. Data v001 di registry lalu disalin ke `champion.json`. **Pipeline tidak memberi status `Invalid` secara otomatis.** Pipeline hanya memberi status `Approved` atau `Rejected`, dan champion aktif ditentukan oleh `champion.json`.

Cek batch yang dipakai sekarang (hasilnya harus 0 baris dari test set):

```bash
python scripts/check_leakage.py data/new_batches/batch_001.csv
```

Cek batch lama (hasilnya harus 54 baris). Cadangan ini hanya ada di komputer tempat perbaikan dilakukan, tidak di GitHub:

```bash
python scripts/check_leakage.py backup/sebelum_perbaikan_2026-11-30_08-55-00/data/new_batches/batch_001.csv
```

## Verifikasi

- Perubahan diperiksa dengan `ruff`, 19 unit test, dan demo lengkap di Windows. Semuanya lolos.
- Pencatatan commit dan isi CSV di Git diperiksa di repo sementara.
- GitHub Actions dan SageMaker belum pernah dijalankan.

## Diisi oleh tim

- Alat AI lain dan penggunaannya: ...
- Pemeriksaan manusia (siapa, bagian apa, dan hasilnya): ...
