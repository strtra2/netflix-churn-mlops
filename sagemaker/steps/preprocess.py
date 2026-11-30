"""SageMaker Processing step: audit data + split (train/val/test) -> disimpan ke S3."""
import json
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))

from src.data_audit import audit, load_raw  # noqa: E402
from src.split import split_data  # noqa: E402
from src.utils import load_config  # noqa: E402

OUT = Path("/opt/ml/processing")

if __name__ == "__main__":
    cfg = load_config()
    raw, _ = load_raw(cfg)
    df, report = audit(raw, cfg)
    train, val, test = split_data(df, cfg)
    for name, part in {"train": train, "val": val, "test": test}.items():
        (OUT / name).mkdir(parents=True, exist_ok=True)
        part.to_csv(OUT / name / f"{name}.csv", index=False)
    (OUT / "audit").mkdir(parents=True, exist_ok=True)
    (OUT / "audit" / "audit_report.json").write_text(json.dumps(report, indent=2))
    print("Audit:", report)
