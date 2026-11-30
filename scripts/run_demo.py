"""Jalankan semua demo test dan simpan hasilnya dalam satu folder bertanda waktu.

Pemakaian:
    python scripts/run_demo.py
    python scripts/run_demo.py --zip                      # + file .zip yang siap dibagikan
    python scripts/run_demo.py --sizes 5000 20000 50000   # ukuran data uji scalability

Hasil: hasil_demo/demo_YYYY-MM-DD_HH-MM-SS/
Semua test dijalankan di salinan sementara, jadi models/, reports/, dan data/
milik project tidak berubah.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import git_commit  # noqa: E402

# reports/ sengaja tidak disalin agar laporan lama tidak ikut terkumpul bila pipeline gagal
COPY_DIRS = ["configs", "data", "models", "scripts", "src", "tests"]

# (file di salinan, lokasi di folder hasil)
OUTPUTS = [
    ("reports/summary.md", "laporan/summary.md"),
    ("reports/run_report.json", "laporan/run_report.json"),
    ("models/registry.json", "registry_demo/registry.json"),
    ("models/champion.json", "registry_demo/champion.json"),
    ("data/splits/test_ids.csv", "data_uji/test_ids.csv"),
]


def run_step(cmd: list[str], log_path: Path, cwd: Path, fail_texts: tuple = ()) -> tuple[bool, float]:
    """Jalankan satu test, simpan output ke log_path. Return (lulus?, durasi detik)."""
    env = {**os.environ, "PYTHONUTF8": "1", "CHURN_GIT_COMMIT": git_commit()}
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as f:
        code = subprocess.run([sys.executable, *cmd], cwd=cwd, env=env,
                              stdout=f, stderr=subprocess.STDOUT).returncode
    text = log_path.read_text(encoding="utf-8", errors="replace")
    return code == 0 and not any(t in text for t in fail_texts), time.time() - t0


def main(sizes: list[int], make_zip: bool) -> int:
    started = datetime.now()
    out = ROOT / "hasil_demo" / f"demo_{started:%Y-%m-%d_%H-%M-%S}"
    out.mkdir(parents=True)

    # (nama, file log, perintah, teks yang berarti gagal walau exit code 0)
    steps = [
        ("Unit test", "01_unit_test.txt", ["-m", "pytest", "-v"], ()),
        ("Audit data", "02_audit_data.txt", ["-m", "src.data_audit"], ()),
        ("Robustness", "03_robustness.txt", ["scripts/system_validation.py", "robustness"],
         ("[X]", "challenger_wins=True")),
        ("Scalability", "04_scalability.txt",
         ["scripts/system_validation.py", "scalability", "--sizes", *map(str, sizes)], ()),
        ("Pipeline + ablation", "05_pipeline.txt", ["-m", "src.pipeline", "--ablation"], ()),
    ]

    results = []
    with tempfile.TemporaryDirectory(prefix="churn_demo_", ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        for d in COPY_DIRS:
            shutil.copytree(ROOT / d, work / d, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy2(ROOT / "pyproject.toml", work)

        for i, (name, log_name, cmd, fail_texts) in enumerate(steps, 1):
            print(f"[{i}/{len(steps)}] {name} ...", flush=True)
            ok, sec = run_step(cmd, out / log_name, work, fail_texts)
            print(f"      {'LULUS' if ok else 'GAGAL'} ({sec:.1f} detik)", flush=True)
            results.append((name, ok, sec, log_name))

        for src, dst in OUTPUTS:
            if (work / src).exists():
                (out / dst).parent.mkdir(exist_ok=True)
                shutil.copy2(work / src, out / dst)

    all_ok = all(ok for _, ok, _, _ in results)
    lines = [
        "# Hasil Demo Test Netflix Churn", "",
        f"- Waktu mulai: {started:%Y-%m-%d %H:%M:%S}",
        f"- Status: **{'SEMUA LULUS' if all_ok else 'ADA YANG GAGAL'}**",
        f"- Git commit: {git_commit()}",
        f"- Python: {sys.version.split()[0]}", "",
        "| Test | Status | Durasi (detik) | File output |", "|---|---|---|---|",
        *[f"| {n} | {'LULUS' if ok else 'GAGAL'} | {sec:.1f} | {log} |" for n, ok, sec, log in results], "",
        "Catatan: status pipeline berarti proses selesai tanpa error. Nilai model dan kriterianya",
        "ada di `laporan/summary.md`. Isi `registry_demo/` berasal dari salinan sementara, bukan",
        "registry asli project.",
    ]
    (out / "00_ringkasan.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n{'SEMUA LULUS' if all_ok else 'ADA YANG GAGAL'}. Hasil: {out}")
    if make_zip:
        print("ZIP  :", shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name))
    return 0 if all_ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[5000, 20000, 50000])
    ap.add_argument("--zip", action="store_true", help="buat juga file .zip dari folder hasil")
    a = ap.parse_args()
    raise SystemExit(main(a.sizes, a.zip))
