"""Convert Label Studio annotations into a YOLOv8-Detect dataset.

Idempotent: wipes `dataset/` and rebuilds from the current `annotations_latest.json`.

Usage:
    python training/stage1_yolo_signboard/prepare_dataset.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import yaml

STAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = STAGE_DIR.parent.parent
sys.path.insert(0, str(REPO_ROOT / "training"))

from common.annotations import (  # noqa: E402
    AnnotatedTask,
    clip_percent,
    load_annotated_tasks,
    resolve_image_path,
    rotated_rect_aabb,
)
from common.seed import seed_everything  # noqa: E402
from common.splits import assign_split  # noqa: E402


def _load_config() -> dict:
    return yaml.safe_load((STAGE_DIR / "config.yaml").read_text(encoding="utf-8"))


def _reset_dataset_dir(dataset_dir: Path) -> None:
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    for split in ("train", "val", "test"):
        (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)


def _yolo_line_from_region(region, class_id: int) -> str:
    """Percent AABB of rotated rect -> normalized YOLO 'cls cx cy w h'."""
    xmin, ymin, xmax, ymax = rotated_rect_aabb(region)
    xmin, ymin = clip_percent(xmin), clip_percent(ymin)
    xmax, ymax = clip_percent(xmax), clip_percent(ymax)
    cx = (xmin + xmax) / 2.0 / 100.0
    cy = (ymin + ymax) / 2.0 / 100.0
    w = (xmax - xmin) / 100.0
    h = (ymax - ymin) / 100.0
    return f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def _write_data_yaml(dataset_dir: Path, class_map: dict[str, int]) -> None:
    # Sort by class id to keep names aligned with indices.
    names = [name for name, _ in sorted(class_map.items(), key=lambda kv: kv[1])]
    payload = {
        "path": str(dataset_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": names,
    }
    (dataset_dir / "data.yaml").write_text(
        yaml.safe_dump(payload, sort_keys=False), encoding="utf-8"
    )


def prepare(config: dict | None = None) -> dict:
    cfg = config or _load_config()
    seed_everything(cfg["seed"])

    annotations_json = (STAGE_DIR / cfg["data"]["annotations_json"]).resolve()
    images_dir = (STAGE_DIR / cfg["data"]["images_dir"]).resolve()
    dataset_dir = STAGE_DIR / "dataset"

    tasks: list[AnnotatedTask] = load_annotated_tasks(annotations_json)
    tasks_with_signboard = [t for t in tasks if t.signboards]

    n = len(tasks_with_signboard)
    print(f"Annotated tasks with >=1 signboard region: {n}")
    min_req = cfg.get("min_annotations", 0)
    if n == 0:
        print("No annotations with signboard regions found. Aborting.")
        sys.exit(1)
    if n < min_req:
        print(
            f"WARNING: only {n} annotations (< min_annotations={min_req}). "
            f"Dataset will still be written for inspection, but training is likely to be unstable."
        )

    _reset_dataset_dir(dataset_dir)
    class_map = cfg["class_map"]
    signboard_cls = class_map["signboard"]

    # Pre-compute assignments so we can rebalance before writing files.
    resolved: list[tuple[AnnotatedTask, Path, str]] = []
    for task in tasks_with_signboard:
        try:
            src_img = resolve_image_path(task.file_upload, images_dir)
        except FileNotFoundError as exc:
            print(f"  skip task {task.task_id}: {exc}")
            continue
        split = assign_split(task.original_filename, cfg["seed"], cfg["split"])
        resolved.append((task, src_img, split))

    # Small-N rebalance: ensure val (and test) are non-empty whenever ratios are.
    # Move the lexicographically smallest train task to the empty split — deterministic.
    ratios = cfg["split"]
    by_split = {"train": [], "val": [], "test": []}
    for item in resolved:
        by_split[item[2]].append(item)
    for target in ("val", "test"):
        if ratios.get(target, 0) > 0 and not by_split[target] and len(by_split["train"]) >= 2:
            by_split["train"].sort(key=lambda it: it[0].original_filename)
            moved = by_split["train"].pop(0)
            by_split[target].append((moved[0], moved[1], target))
            print(f"  rebalance: moved {moved[0].original_filename} train -> {target}")

    split_counts = {"train": 0, "val": 0, "test": 0}
    manifest: list[dict] = []
    for split_name, items in by_split.items():
        for task, src_img, _ in items:
            dst_img = dataset_dir / "images" / split_name / task.original_filename
            shutil.copyfile(src_img, dst_img)
            label_lines = [_yolo_line_from_region(r, signboard_cls) for r in task.signboards]
            (dataset_dir / "labels" / split_name / f"{Path(task.original_filename).stem}.txt").write_text(
                "\n".join(label_lines) + "\n", encoding="utf-8"
            )
            split_counts[split_name] += 1
            manifest.append(
                {
                    "task_id": task.task_id,
                    "filename": task.original_filename,
                    "split": split_name,
                    "num_signboards": len(task.signboards),
                }
            )

    _write_data_yaml(dataset_dir, class_map)
    print(f"  train={split_counts['train']}  val={split_counts['val']}  test={split_counts['test']}")
    return {
        "dataset_dir": dataset_dir,
        "data_yaml": dataset_dir / "data.yaml",
        "splits": split_counts,
        "manifest": manifest,
    }


if __name__ == "__main__":
    prepare()
