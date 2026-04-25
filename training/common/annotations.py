"""Load Label Studio annotations and resolve image paths."""

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path


LOCALAPPDATA = os.environ.get("LOCALAPPDATA", "")
LS_MEDIA_FALLBACK = (
    Path(LOCALAPPDATA) / "label-studio" / "label-studio" / "media" / "upload" / "1"
    if LOCALAPPDATA
    else None
)


@dataclass
class Region:
    """A single annotated region (signboard or text region)."""
    region_id: str
    role: str                     # "signboard" | semantic role | ""
    # Percent-based box from Label Studio (0..100), top-left origin, with rotation (deg).
    x: float
    y: float
    width: float
    height: float
    rotation: float
    transcription: str = ""
    script: str = ""


@dataclass
class AnnotatedTask:
    task_id: int
    original_filename: str        # e.g. "0Ky4EbNsCPaR8ow5MfdZ.jpg"
    file_upload: str              # e.g. "0f071525-0Ky4EbNsCPaR8ow5MfdZ.jpg"
    image_width: int              # original image width (px)
    image_height: int             # original image height (px)
    signboards: list[Region] = field(default_factory=list)
    text_regions: list[Region] = field(default_factory=list)


def _strip_ls_prefix(file_upload: str) -> str:
    """Label Studio prepends e.g. '0f071525-' to uploaded files; strip it.

    If there is no dash (unlikely), returns the string unchanged.
    """
    dash = file_upload.find("-")
    if dash == -1:
        return file_upload
    return file_upload[dash + 1 :]


def resolve_image_path(file_upload: str, images_dir: Path) -> Path:
    """Return a real path to the image bytes for a task's file_upload.

    Prefers `images_dir/<stripped>` (the repo's a-selected/ source of truth).
    Falls back to Label Studio's media directory if not found.
    """
    stripped = _strip_ls_prefix(file_upload)
    primary = images_dir / stripped
    if primary.exists():
        return primary
    if LS_MEDIA_FALLBACK and (LS_MEDIA_FALLBACK / file_upload).exists():
        return LS_MEDIA_FALLBACK / file_upload
    raise FileNotFoundError(
        f"Image not found for file_upload={file_upload!r}. "
        f"Tried: {primary} and {LS_MEDIA_FALLBACK / file_upload if LS_MEDIA_FALLBACK else '<no LOCALAPPDATA>'}"
    )


def _parse_result(result: list[dict]) -> tuple[list[Region], list[Region], tuple[int, int]]:
    """Parse a single annotation's result[] into (signboards, text_regions, (W,H)).

    Label Studio groups entries by a per-region id: the rectangle comes with
    `from_name=="label"` or `"text_regions"`, the transcription as a textarea,
    the script as a choices entry. All share the same `id`.
    """
    rectangles: dict[str, dict] = {}
    transcriptions: dict[str, str] = {}
    scripts: dict[str, str] = {}
    image_wh: tuple[int, int] = (0, 0)

    for r in result:
        fn = r.get("from_name")
        v = r.get("value", {})
        rid = r.get("id", "")
        if image_wh == (0, 0):
            image_wh = (r.get("original_width", 0), r.get("original_height", 0))

        if fn == "label" and "rectanglelabels" in v:
            role = (v["rectanglelabels"] or [""])[0]
            rectangles[rid] = {**v, "_role": role, "_group": "signboard"}
        elif fn == "text_regions" and "rectanglelabels" in v:
            role = (v["rectanglelabels"] or [""])[0]
            rectangles[rid] = {**v, "_role": role, "_group": "text"}
        elif fn == "transcription" and "text" in v:
            transcriptions[rid] = (v["text"] or [""])[0]
        elif fn == "script" and "choices" in v:
            scripts[rid] = (v["choices"] or [""])[0]

    signboards: list[Region] = []
    text_regions: list[Region] = []
    for rid, box in rectangles.items():
        region = Region(
            region_id=rid,
            role=box["_role"],
            x=box["x"],
            y=box["y"],
            width=box["width"],
            height=box["height"],
            rotation=box.get("rotation", 0.0),
            transcription=transcriptions.get(rid, ""),
            script=scripts.get(rid, ""),
        )
        if box["_group"] == "signboard":
            signboards.append(region)
        else:
            text_regions.append(region)

    return signboards, text_regions, image_wh


def load_annotated_tasks(annotations_json: Path) -> list[AnnotatedTask]:
    """Load exported annotations JSON; return tasks that have at least one submitted annotation.

    If multiple annotations exist per task, the most recently updated one wins.
    """
    data = json.loads(Path(annotations_json).read_text(encoding="utf-8"))
    tasks: list[AnnotatedTask] = []
    for t in data:
        anns = t.get("annotations", []) or []
        anns = [a for a in anns if not a.get("was_cancelled")]
        if not anns:
            continue
        ann = max(anns, key=lambda a: a.get("updated_at", ""))
        signboards, text_regions, (w, h) = _parse_result(ann.get("result", []))
        if not (signboards or text_regions):
            continue
        file_upload = t.get("file_upload", "")
        tasks.append(
            AnnotatedTask(
                task_id=t["id"],
                original_filename=_strip_ls_prefix(file_upload),
                file_upload=file_upload,
                image_width=w,
                image_height=h,
                signboards=signboards,
                text_regions=text_regions,
            )
        )
    return tasks


def rotated_rect_aabb(region: Region) -> tuple[float, float, float, float]:
    """Return axis-aligned envelope of a rotated LS rectangle, in the same
    percent space as the input.

    Returns (x_min, y_min, x_max, y_max) in percent (0..100).
    """
    theta = math.radians(region.rotation)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    # Label Studio rotates around the rectangle's top-left corner.
    x0, y0 = region.x, region.y
    w, h = region.width, region.height
    corners_local = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]
    xs, ys = [], []
    for lx, ly in corners_local:
        xs.append(x0 + lx * cos_t - ly * sin_t)
        ys.append(y0 + lx * sin_t + ly * cos_t)
    return min(xs), min(ys), max(xs), max(ys)


def clip_percent(value: float) -> float:
    return max(0.0, min(100.0, value))
