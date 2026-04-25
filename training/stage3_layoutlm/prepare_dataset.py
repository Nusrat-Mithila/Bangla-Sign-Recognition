"""Build a LayoutLMv3 token-classification dataset from Label Studio annotations.

One example per signboard. Each example has:
  image     : path to the signboard crop (saved to dataset/crops/)
  words     : list of whitespace-split tokens from text-region transcriptions
  bboxes    : 0..1000 LayoutLMv3 boxes, relative to the crop
  labels    : per-word role (same for all words in a text region)

Output: dataset/{train,val,test}.jsonl + dataset/crops/.

Usage:
    python training/stage3_layoutlm/prepare_dataset.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import yaml
from PIL import Image

STAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = STAGE_DIR.parent.parent
sys.path.insert(0, str(REPO_ROOT / "training"))

from common.annotations import (  # noqa: E402
    Region,
    clip_percent,
    load_annotated_tasks,
    resolve_image_path,
    rotated_rect_aabb,
)
from common.seed import seed_everything  # noqa: E402
from common.splits import assign_split  # noqa: E402


def _load_config() -> dict:
    return yaml.safe_load((STAGE_DIR / "config.yaml").read_text(encoding="utf-8"))


def _aabb_pixels(region: Region, w: int, h: int) -> tuple[int, int, int, int]:
    xmin, ymin, xmax, ymax = rotated_rect_aabb(region)
    xmin, xmax = clip_percent(xmin), clip_percent(xmax)
    ymin, ymax = clip_percent(ymin), clip_percent(ymax)
    return (
        int(round(xmin / 100.0 * w)),
        int(round(ymin / 100.0 * h)),
        int(round(xmax / 100.0 * w)),
        int(round(ymax / 100.0 * h)),
    )


def _region_center_percent(region: Region) -> tuple[float, float]:
    xmin, ymin, xmax, ymax = rotated_rect_aabb(region)
    return (xmin + xmax) / 2.0, (ymin + ymax) / 2.0


def _to_layoutlm_box(px_box: tuple[int, int, int, int], crop_w: int, crop_h: int) -> list[int]:
    x1, y1, x2, y2 = px_box
    if crop_w <= 0 or crop_h <= 0:
        return [0, 0, 0, 0]
    nx1 = max(0, min(1000, int(round(x1 / crop_w * 1000))))
    ny1 = max(0, min(1000, int(round(y1 / crop_h * 1000))))
    nx2 = max(0, min(1000, int(round(x2 / crop_w * 1000))))
    ny2 = max(0, min(1000, int(round(y2 / crop_h * 1000))))
    if nx2 <= nx1:
        nx2 = min(1000, nx1 + 1)
    if ny2 <= ny1:
        ny2 = min(1000, ny1 + 1)
    return [nx1, ny1, nx2, ny2]


def _reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def prepare(config: dict | None = None) -> dict:
    cfg = config or _load_config()
    seed_everything(cfg["seed"])
    labels = cfg["labels"]
    assert labels[0] == "O", "Label list must start with 'O' (background)."
    valid_roles = set(labels[1:])

    annotations_json = (STAGE_DIR / cfg["data"]["annotations_json"]).resolve()
    images_dir = (STAGE_DIR / cfg["data"]["images_dir"]).resolve()
    dataset_dir = STAGE_DIR / "dataset"
    crops_dir = dataset_dir / "crops"

    tasks = load_annotated_tasks(annotations_json)
    tasks = [t for t in tasks if t.signboards]
    n = len(tasks)
    print(f"Annotated tasks with >=1 signboard: {n}")
    min_req = cfg.get("min_annotations", 0)
    if n == 0:
        print("No annotations. Aborting.")
        sys.exit(1)
    if n < min_req:
        print(
            f"WARNING: only {n} annotations (< min_annotations={min_req}). "
            f"Dataset will be written but training is unlikely to converge."
        )

    _reset_dir(dataset_dir)
    crops_dir.mkdir(parents=True, exist_ok=True)

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}

    for task in tasks:
        try:
            img_path = resolve_image_path(task.file_upload, images_dir)
        except FileNotFoundError as exc:
            print(f"  skip {task.task_id}: {exc}")
            continue

        with Image.open(img_path) as im:
            im = im.convert("RGB")
            W, H = im.size
            for sb_idx, sb in enumerate(task.signboards):
                sx1, sy1, sx2, sy2 = _aabb_pixels(sb, W, H)
                if sx2 <= sx1 or sy2 <= sy1:
                    continue
                crop = im.crop((sx1, sy1, sx2, sy2))
                crop_w, crop_h = crop.size
                crop_name = f"{Path(task.original_filename).stem}_sb{sb_idx}.jpg"
                crop.save(crops_dir / crop_name, "JPEG", quality=95)

                words: list[str] = []
                bboxes: list[list[int]] = []
                word_labels: list[str] = []
                for tr in task.text_regions:
                    # Only take text regions whose center lies inside this signboard.
                    cx_p, cy_p = _region_center_percent(tr)
                    sxmin_p, symin_p, sxmax_p, symax_p = rotated_rect_aabb(sb)
                    if not (sxmin_p <= cx_p <= sxmax_p and symin_p <= cy_p <= symax_p):
                        continue
                    role = tr.role if tr.role in valid_roles else "other_text"
                    tr_x1, tr_y1, tr_x2, tr_y2 = _aabb_pixels(tr, W, H)
                    # Shift into crop coordinates.
                    crop_box = (
                        tr_x1 - sx1,
                        tr_y1 - sy1,
                        tr_x2 - sx1,
                        tr_y2 - sy1,
                    )
                    lm_box = _to_layoutlm_box(crop_box, crop_w, crop_h)
                    toks = (tr.transcription or "").split()
                    if not toks:
                        continue
                    for t in toks:
                        words.append(t)
                        bboxes.append(lm_box)
                        word_labels.append(role)

                if not words:
                    continue

                example = {
                    "task_id": task.task_id,
                    "signboard_idx": sb_idx,
                    "filename": task.original_filename,
                    "image": str((crops_dir / crop_name).resolve()),
                    "words": words,
                    "bboxes": bboxes,
                    "labels": word_labels,
                }
                split = assign_split(task.original_filename, cfg["seed"], cfg["split"])
                splits[split].append(example)

    for split, rows in splits.items():
        out_path = dataset_dir / f"{split}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  {split}: {len(rows)} examples -> {out_path.name}")

    return {
        "dataset_dir": dataset_dir,
        "splits": {k: len(v) for k, v in splits.items()},
        "labels": labels,
    }


if __name__ == "__main__":
    prepare()
