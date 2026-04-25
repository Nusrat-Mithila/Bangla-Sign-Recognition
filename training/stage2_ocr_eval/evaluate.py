"""Benchmark multiple stock OCR engines on annotated signboard crops.

Currently runs PaddleOCR, EasyOCR, and Tesseract on the same crops with the
same ground truth (concatenated transcriptions of text regions inside the
signboard). Metrics via jiwer: corpus CER + WER, plus per-script breakdown.

Engines are opt-in via config.yaml. Unavailable engines (e.g. Tesseract binary
not installed) are skipped with a clear reason; others still run.

Usage:
    python training/stage2_ocr_eval/evaluate.py
"""

from __future__ import annotations

import json
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Protocol

import numpy as np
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


# -----------------------------------------------------------------------------
# Helpers (engine-agnostic)
# -----------------------------------------------------------------------------

def _load_config() -> dict:
    return yaml.safe_load((STAGE_DIR / "config.yaml").read_text(encoding="utf-8"))


def _percent_aabb_to_pixels(region: Region, w: int, h: int) -> tuple[int, int, int, int]:
    xmin_p, ymin_p, xmax_p, ymax_p = rotated_rect_aabb(region)
    xmin_p, xmax_p = clip_percent(xmin_p), clip_percent(xmax_p)
    ymin_p, ymax_p = clip_percent(ymin_p), clip_percent(ymax_p)
    return (
        int(round(xmin_p / 100.0 * w)),
        int(round(ymin_p / 100.0 * h)),
        int(round(xmax_p / 100.0 * w)),
        int(round(ymax_p / 100.0 * h)),
    )


def _region_center_percent(region: Region) -> tuple[float, float]:
    xmin, ymin, xmax, ymax = rotated_rect_aabb(region)
    return (xmin + xmax) / 2.0, (ymin + ymax) / 2.0


def _center_in_signboard(text_region: Region, signboard: Region) -> bool:
    cx, cy = _region_center_percent(text_region)
    sxmin, symin, sxmax, symax = rotated_rect_aabb(signboard)
    return sxmin <= cx <= sxmax and symin <= cy <= symax


def _join(strings: list[str]) -> str:
    return " ".join(s.strip() for s in strings if s and s.strip())


def _safe_metrics(refs: list[str], hyps: list[str]) -> dict:
    import jiwer

    if not refs:
        return {"cer": None, "wer": None, "n": 0}
    return {
        "cer": jiwer.cer(refs, hyps),
        "wer": jiwer.wer(refs, hyps),
        "n": len(refs),
    }


# -----------------------------------------------------------------------------
# Engine adapters
# -----------------------------------------------------------------------------

class OcrEngine(Protocol):
    name: str
    def available(self) -> tuple[bool, str]: ...
    def read(self, image_rgb: np.ndarray) -> list[str]: ...


class PaddleEngine:
    name = "paddleocr"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._ocr = None
        self._err: str | None = None

    def available(self) -> tuple[bool, str]:
        try:
            from paddleocr import PaddleOCR
        except Exception as exc:
            return False, f"paddleocr import failed: {exc}"
        try:
            # Eagerly construct to surface unsupported-lang errors early.
            self._ocr = PaddleOCR(
                lang=self.cfg["lang"],
                use_angle_cls=self.cfg["use_angle_cls"],
                show_log=False,
            )
            return True, ""
        except AssertionError as exc:
            return False, f"paddleocr lang '{self.cfg['lang']}' not supported: {exc}"
        except Exception as exc:
            return False, f"paddleocr init failed: {exc}"

    def _init(self):
        if self._ocr is not None:
            return
        from paddleocr import PaddleOCR
        self._ocr = PaddleOCR(
            lang=self.cfg["lang"],
            use_angle_cls=self.cfg["use_angle_cls"],
            show_log=False,
        )

    def read(self, image_rgb: np.ndarray) -> list[str]:
        self._init()
        result = self._ocr.ocr(image_rgb, cls=self.cfg["use_angle_cls"])
        texts: list[str] = []
        if result and result[0]:
            for line in result[0]:
                text = line[1][0] if line and len(line) > 1 else ""
                if text:
                    texts.append(text)
        return texts


class EasyOcrEngine:
    name = "easyocr"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._reader = None

    def available(self) -> tuple[bool, str]:
        try:
            import easyocr  # noqa: F401
            return True, ""
        except Exception as exc:
            return False, f"easyocr import failed: {exc}"

    def _init(self):
        if self._reader is not None:
            return
        import easyocr
        print(f"  [easyocr] initializing reader (downloads model weights on first run)...")
        self._reader = easyocr.Reader(
            self.cfg["lang_list"],
            gpu=bool(self.cfg.get("gpu", False)),
            verbose=False,
        )

    def read(self, image_rgb: np.ndarray) -> list[str]:
        self._init()
        # easyocr returns list of (bbox, text, confidence)
        result = self._reader.readtext(image_rgb)
        return [text for _, text, _ in result if text]


class TesseractEngine:
    name = "tesseract"

    _COMMON_PATHS = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._cmd_path: str | None = None

    def _locate_binary(self) -> str | None:
        explicit = self.cfg.get("cmd_path")
        if explicit and Path(explicit).exists():
            return explicit
        found = shutil.which("tesseract")
        if found:
            return found
        for p in self._COMMON_PATHS:
            if Path(p).exists():
                return p
        return None

    def available(self) -> tuple[bool, str]:
        try:
            import pytesseract  # noqa: F401
        except Exception as exc:
            return False, f"pytesseract import failed: {exc}"
        path = self._locate_binary()
        if not path:
            return False, (
                "tesseract binary not found. Install: "
                "winget install UB-Mannheim.TesseractOCR (tick 'Bengali' language during install)"
            )
        self._cmd_path = path
        return True, ""

    def read(self, image_rgb: np.ndarray) -> list[str]:
        import pytesseract
        if self._cmd_path:
            pytesseract.pytesseract.tesseract_cmd = self._cmd_path
        pil = Image.fromarray(image_rgb)
        text = pytesseract.image_to_string(
            pil,
            lang=self.cfg["lang"],
            config=f"--psm {self.cfg.get('psm', 6)}",
        )
        return [line for line in text.splitlines() if line.strip()]


class PaddleVlEngine:
    """PaddleOCR-VL-1.5 — a 0.9B-parameter vision-language model that supports
    Bangla (the only Paddle-family option that does, as of 2026-04). Loads via
    transformers' native PaddleOCRVL class (added in transformers v5.4+), runs
    prompt-driven OCR per image. CPU-only here; works but slow.

    NOTE: Do NOT pass trust_remote_code=True. The remote modeling_paddleocr_vl.py
    in the model repo imports from `transformers.modeling_rope_utils` symbols
    that no longer exist in transformers v5+ — the native class handles this.
    """
    name = "paddleocr_vl"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._model = None
        self._processor = None
        self._device = None

    def available(self) -> tuple[bool, str]:
        try:
            from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: F401
        except Exception as exc:
            return False, f"transformers AutoModelForImageTextToText unavailable: {exc}"
        try:
            import torch  # noqa: F401
        except Exception as exc:
            return False, f"torch unavailable: {exc}"
        return True, ""

    def _init(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        model_id = self.cfg["model_id"]
        device_pref = self.cfg.get("device", "auto")
        if device_pref == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = device_pref
        # bfloat16 on CPU often falls back to slow software paths; default to float32 on CPU.
        dtype_name = self.cfg.get("dtype") or ("bfloat16" if device == "cuda" else "float32")
        dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype_name]

        print(f"  [paddleocr_vl] loading {model_id} on {device}/{dtype_name} (first run downloads ~1GB)...")
        self._processor = AutoProcessor.from_pretrained(model_id)
        self._model = (
            AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype).to(device).eval()
        )
        self._device = device

    def read(self, image_rgb: np.ndarray) -> list[str]:
        self._init()
        import torch

        prompt = self.cfg.get("prompt", "OCR:")
        max_new_tokens = int(self.cfg.get("max_new_tokens", 256))
        max_side = int(self.cfg.get("max_image_side", 0))
        image = Image.fromarray(image_rgb)
        # CPU inference scales ~quadratically with pixel count via the visual encoder;
        # cap longest side so a 40-signboard eval finishes in tens of minutes, not hours.
        if max_side > 0 and max(image.size) > max_side:
            scale = max_side / max(image.size)
            image = image.resize(
                (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                Image.LANCZOS,
            )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        inputs = self._processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self._device)
        with torch.inference_mode():
            outputs = self._model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        # Slice off the input prompt tokens; final EOS too.
        gen = outputs[0][inputs["input_ids"].shape[-1]:-1]
        text = self._processor.decode(gen, skip_special_tokens=True).strip()
        return [text] if text else []


ENGINE_CLASSES = {
    "paddleocr": PaddleEngine,
    "paddleocr_vl": PaddleVlEngine,
    "easyocr": EasyOcrEngine,
    "tesseract": TesseractEngine,
}


# -----------------------------------------------------------------------------
# Comparison markdown writer
# -----------------------------------------------------------------------------

def _fmt(x) -> str:
    if x is None:
        return "   –  "
    return f"{x:.3f}"


def _write_comparison_md(
    run_dir: Path,
    ts: str,
    n_signboards: int,
    engines_metrics: dict[str, dict],
    engine_unavailable: dict[str, str],
    script_order: list[str],
) -> None:
    lines = [
        f"# OCR engine comparison — run {ts}",
        "",
        f"N annotated signboards with GT: **{n_signboards}**",
        "",
        "> **Note on Paddle engines:** PaddleOCR's mainline CRNN-style multilingual rec models do not include Bangla — there is no `bangla_PP-OCRv3_rec` shipped or on the community ONNX mirror, and Bangla support is tracked as a future task by the maintainers (PaddleOCR discussion #17776). The `paddleocr` row below uses `lang='en'`, which is a known-bad placebo on Bangla; it is kept as a sanity check, not a fair Bangla baseline. The Paddle-family option that DOES support Bangla today is **PaddleOCR-VL-1.5** (a 0.9B vision-language model released 2026-01-29), shown as `paddleocr_vl`.",
        "",
    ]
    header_scripts = " | ".join(f"{s.capitalize()} CER" for s in script_order)
    lines.append(f"| Engine | Overall CER | Overall WER | N | {header_scripts} |")
    lines.append("|---" * (4 + len(script_order)) + "|")

    # Available engines first, in config order.
    for name, metrics in engines_metrics.items():
        ov = metrics["overall"]
        cells = [
            name,
            _fmt(ov["cer"]),
            _fmt(ov["wer"]),
            str(ov["n"]),
        ]
        for s in script_order:
            s_m = metrics["by_script"].get(s, {})
            cells.append(_fmt(s_m.get("cer")))
        lines.append("| " + " | ".join(cells) + " |")

    for name, reason in engine_unavailable.items():
        cells = [name, f"n/a — {reason}"] + ["—"] * (2 + len(script_order))
        lines.append("| " + " | ".join(cells) + " |")

    (run_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    cfg = _load_config()
    seed_everything(cfg["seed"])

    annotations_json = (STAGE_DIR / cfg["data"]["annotations_json"]).resolve()
    images_dir = (STAGE_DIR / cfg["data"]["images_dir"]).resolve()
    tasks = load_annotated_tasks(annotations_json)
    tasks = [t for t in tasks if t.signboards]
    n = len(tasks)
    print(f"Annotated tasks with >=1 signboard: {n}")
    if n < cfg.get("min_annotations", 1):
        print("Not enough annotations. Aborting.")
        sys.exit(1)

    # Build enabled engines, filter out unavailable.
    engines: list[OcrEngine] = []
    unavailable: dict[str, str] = {}
    for engine_name, ecfg in cfg["engines"].items():
        if not ecfg.get("enabled", False):
            continue
        cls = ENGINE_CLASSES.get(engine_name)
        if not cls:
            print(f"  [{engine_name}] unknown engine, skipping")
            continue
        engine = cls(ecfg)
        ok, reason = engine.available()
        if ok:
            print(f"  [{engine_name}] available")
            engines.append(engine)
        else:
            print(f"  [{engine_name}] NOT available: {reason}")
            unavailable[engine_name] = reason
    if not engines:
        print("No engines available. Aborting.")
        sys.exit(1)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = STAGE_DIR / "runs" / f"eval_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)

    predictions_path = run_dir / "predictions.jsonl"
    per_image_path = run_dir / "per_image.jsonl"

    # engine_name -> list[gt], list[pred]
    engine_gts: dict[str, list[str]] = defaultdict(list)
    engine_preds: dict[str, list[str]] = defaultdict(list)
    # engine_name -> script -> {"gt": [...], "pred": [...]}
    engine_by_script: dict[str, dict[str, dict[str, list[str]]]] = defaultdict(
        lambda: defaultdict(lambda: {"gt": [], "pred": []})
    )
    scripts_seen: set[str] = set()
    n_signboards_with_gt = 0

    with predictions_path.open("w", encoding="utf-8") as fp_pred, per_image_path.open(
        "w", encoding="utf-8"
    ) as fp_img:
        for task in tasks:
            try:
                img_path = resolve_image_path(task.file_upload, images_dir)
            except FileNotFoundError as exc:
                print(f"  skip {task.task_id}: {exc}")
                continue
            with Image.open(img_path) as im:
                im = im.convert("RGB")
                w, h = im.size
                for sb_idx, sb in enumerate(task.signboards):
                    x1, y1, x2, y2 = _percent_aabb_to_pixels(sb, w, h)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    crop = im.crop((x1, y1, x2, y2))
                    crop_np = np.array(crop)

                    gt_texts, dominant_script = [], ""
                    for tr in task.text_regions:
                        if _center_in_signboard(tr, sb) and tr.transcription:
                            gt_texts.append(tr.transcription)
                            if not dominant_script:
                                dominant_script = tr.script or ""
                    gt = _join(gt_texts)
                    if gt:
                        n_signboards_with_gt += 1
                        if dominant_script:
                            scripts_seen.add(dominant_script)

                    for engine in engines:
                        error = ""
                        try:
                            pred_texts = engine.read(crop_np)
                        except Exception as exc:
                            pred_texts, error = [], str(exc)
                            print(f"  [{engine.name}] error on task {task.task_id} sb {sb_idx}: {exc}")
                        pred = _join(pred_texts)

                        fp_pred.write(
                            json.dumps(
                                {
                                    "task_id": task.task_id,
                                    "filename": task.original_filename,
                                    "signboard_idx": sb_idx,
                                    "engine": engine.name,
                                    "gt": gt,
                                    "pred": pred,
                                    "script": dominant_script,
                                    "error": error,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

                        if gt:
                            engine_gts[engine.name].append(gt)
                            engine_preds[engine.name].append(pred)
                            if dominant_script:
                                engine_by_script[engine.name][dominant_script]["gt"].append(gt)
                                engine_by_script[engine.name][dominant_script]["pred"].append(pred)

            fp_img.write(
                json.dumps(
                    {
                        "task_id": task.task_id,
                        "filename": task.original_filename,
                        "num_signboards": len(task.signboards),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # Aggregate metrics per engine.
    engines_metrics: dict[str, dict] = {}
    for engine in engines:
        engines_metrics[engine.name] = {
            "overall": _safe_metrics(engine_gts[engine.name], engine_preds[engine.name]),
            "by_script": {
                s: _safe_metrics(v["gt"], v["pred"])
                for s, v in engine_by_script[engine.name].items()
            },
        }

    out = {
        "n_signboards_with_gt": n_signboards_with_gt,
        "engines": engines_metrics,
        "unavailable": unavailable,
        "config": cfg,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    script_order = sorted(scripts_seen) or ["bangla", "english", "numeric"]
    _write_comparison_md(run_dir, ts, n_signboards_with_gt, engines_metrics, unavailable, script_order)

    print(f"\nRun directory: {run_dir}")
    print(f"N signboards with GT: {n_signboards_with_gt}")
    for name, metrics in engines_metrics.items():
        ov = metrics["overall"]
        print(f"  {name:10s}  CER={_fmt(ov['cer'])}  WER={_fmt(ov['wer'])}  n={ov['n']}")
    for name, reason in unavailable.items():
        print(f"  {name:10s}  n/a — {reason}")


if __name__ == "__main__":
    main()
