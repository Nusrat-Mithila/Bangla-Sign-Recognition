"""Train YOLOv8 to detect signboards.

Re-runnable: rebuilds dataset from current annotations, trains from base weights,
saves to runs/train_<ts>/ with config + split manifest + metrics.

Usage:
    python training/stage1_yolo_signboard/train.py
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import yaml

STAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = STAGE_DIR.parent.parent
sys.path.insert(0, str(REPO_ROOT / "training"))

from common.seed import seed_everything  # noqa: E402
import prepare_dataset  # noqa: E402


def _load_config() -> dict:
    return yaml.safe_load((STAGE_DIR / "config.yaml").read_text(encoding="utf-8"))


def _best_metrics_from_results_csv(csv_path: Path) -> dict:
    if not csv_path.exists():
        return {}
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}

    def to_float(v: str) -> float | None:
        try:
            return float(v)
        except (ValueError, TypeError):
            return None

    # Pick the row with highest val mAP50-95 if present, else last.
    key = None
    for candidate in ("metrics/mAP50-95(B)", "metrics/mAP50(B)"):
        if candidate in rows[0]:
            key = candidate
            break
    if key:
        best = max(rows, key=lambda r: to_float(r.get(key, "")) or -1.0)
    else:
        best = rows[-1]
    out = {k.strip(): to_float(v) if to_float(v) is not None else v for k, v in best.items()}
    return out


def main() -> None:
    cfg = _load_config()
    seed_everything(cfg["seed"])

    prep = prepare_dataset.prepare(cfg)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    runs_dir = STAGE_DIR / "runs"
    run_dir = runs_dir / f"train_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Persist inputs for this run.
    shutil.copyfile(STAGE_DIR / "config.yaml", run_dir / "config.yaml")
    (run_dir / "split_manifest.json").write_text(
        json.dumps(
            {"splits": prep["splits"], "manifest": prep["manifest"]},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Import ultralytics lazily so prepare-only runs don't require torch.
    from ultralytics import YOLO

    model = YOLO(cfg["model"]["base"])
    model.train(
        data=str(prep["data_yaml"]),
        imgsz=cfg["model"]["image_size"],
        epochs=cfg["model"]["epochs"],
        batch=cfg["model"]["batch"],
        patience=cfg["model"]["patience"],
        project=str(runs_dir),
        name=run_dir.name,
        exist_ok=True,
        seed=cfg["seed"],
        deterministic=True,
        verbose=True,
    )

    metrics = _best_metrics_from_results_csv(run_dir / "results.csv")
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(f"\nRun directory: {run_dir}")
    print(f"Best metrics: {metrics}")


if __name__ == "__main__":
    main()
