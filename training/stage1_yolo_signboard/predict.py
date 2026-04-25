"""Run the trained YOLOv8 signboard detector on one or more images.

By default, picks the weights from the most recent runs/train_*/weights/best.pt.
Saves annotated images to runs/predict_<ts>/ and prints detections.

Usage examples:
    # Run on the held-out test split produced by prepare_dataset.py:
    python training/stage1_yolo_signboard/predict.py

    # Run on specific images or a directory:
    python training/stage1_yolo_signboard/predict.py path/to/img.jpg
    python training/stage1_yolo_signboard/predict.py shop-image-download/a-selected/
    python training/stage1_yolo_signboard/predict.py img1.jpg img2.jpg --conf 0.25

    # Use a specific weights file:
    python training/stage1_yolo_signboard/predict.py --weights runs/train_20260424_231530/weights/best.pt
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

STAGE_DIR = Path(__file__).resolve().parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _latest_best_weights() -> Path | None:
    runs = sorted((STAGE_DIR / "runs").glob("train_*/weights/best.pt"))
    return runs[-1] if runs else None


def _collect_sources(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                    out.append(f)
        elif p.is_file():
            out.append(p)
        else:
            print(f"  skip (not found): {raw}")
    return out


def _default_sources() -> list[Path]:
    """Prefer the held-out test split; fall back to val."""
    for split in ("test", "val"):
        split_dir = STAGE_DIR / "dataset" / "images" / split
        if split_dir.exists():
            imgs = [p for p in split_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
            if imgs:
                return sorted(imgs)
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sources", nargs="*", help="Image files and/or directories.")
    parser.add_argument("--weights", type=Path, default=None, help="Path to .pt weights.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default 0.25).")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (default 640).")
    args = parser.parse_args()

    weights = args.weights or _latest_best_weights()
    if not weights or not Path(weights).exists():
        print("No weights found. Train the model first: python training/stage1_yolo_signboard/train.py")
        sys.exit(1)

    sources = _collect_sources(args.sources) if args.sources else _default_sources()
    if not sources:
        print("No images to predict on. Pass image paths or a directory.")
        sys.exit(1)

    from ultralytics import YOLO

    model = YOLO(str(weights))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = STAGE_DIR / "runs" / f"predict_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Weights: {weights}")
    print(f"Images:  {len(sources)}")
    print(f"Output:  {out_dir}\n")

    results = model.predict(
        source=[str(s) for s in sources],
        conf=args.conf,
        imgsz=args.imgsz,
        save=True,
        project=str(out_dir.parent),
        name=out_dir.name,
        exist_ok=True,
        verbose=False,
    )

    # Text summary per image.
    for src, res in zip(sources, results):
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            print(f"  {src.name}: no detections")
            continue
        print(f"  {src.name}: {len(boxes)} detection(s)")
        for i, (xyxy, conf, cls) in enumerate(zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())):
            x1, y1, x2, y2 = (round(v, 1) for v in xyxy)
            name = model.names[int(cls)]
            print(f"    [{i}] {name}  conf={conf:.3f}  box=({x1},{y1})-({x2},{y2})")

    print(f"\nAnnotated images saved under: {out_dir}")


if __name__ == "__main__":
    main()
