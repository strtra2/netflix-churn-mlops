"""Model registry lokal + gate champion vs challenger.

Struktur:
  models/registry.json          -> riwayat semua versi model (traceability)
  models/vXXX/model.joblib      -> artefak tiap versi
  models/champion.json          -> pointer ke versi champion yang sedang aktif
Di AWS, peran ini diambil alih oleh SageMaker Model Registry (lihat folder sagemaker/).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib

from src.model_io import load_model_artifact
from src.utils import ROOT


def _dir(cfg):
    d = ROOT / cfg["registry_dir"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_registry(cfg) -> list[dict]:
    p = _dir(cfg) / "registry.json"
    return json.loads(p.read_text()) if p.exists() else []


def load_champion(cfg) -> dict | None:
    p = _dir(cfg) / "champion.json"
    return json.loads(p.read_text()) if p.exists() else None


def load_champion_model(cfg):
    champ = load_champion(cfg)
    if champ is None:
        return None, None
    # bukan joblib.load biasa: champion bisa dibuat di OS lain (lihat src/model_io.py)
    return champ, load_model_artifact(ROOT / champ["artifact"])


def register(model, entry: dict, cfg) -> dict:
    reg = load_registry(cfg)
    version = f"v{len(reg) + 1:03d}"
    vdir = _dir(cfg) / version
    vdir.mkdir(exist_ok=True)
    artifact = vdir / "model.joblib"
    joblib.dump(model, artifact)
    entry = {
        "version": version,
        "registered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        # selalu pakai "/" agar registry dari Windows tetap terbaca di Linux (GitHub Actions)
        "artifact": (artifact.relative_to(ROOT) if artifact.is_relative_to(ROOT) else artifact).as_posix(),
        **entry,
    }
    reg.append(entry)
    (_dir(cfg) / "registry.json").write_text(json.dumps(reg, indent=2))
    return entry


def promote(entry: dict, cfg) -> None:
    (_dir(cfg) / "champion.json").write_text(json.dumps(entry, indent=2))


def challenger_wins(challenger: dict, champion: dict | None) -> bool:
    """Challenger menang jika ROC-AUC test lebih tinggi; bila sama, F1 yang menentukan."""
    if champion is None:
        return True
    c, k = challenger, champion
    return (c["roc_auc"], c["f1"]) > (k["roc_auc"], k["f1"])
