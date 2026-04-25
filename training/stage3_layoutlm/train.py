"""Fine-tune a LayoutLM-family model for semantic-role token classification.

Default backbone is microsoft/layoutlmv3-base. Uses AutoProcessor /
AutoModelForTokenClassification so the same file works for any compatible
LayoutLM checkpoint if the base is swapped in config.yaml.

Re-runnable: rebuilds dataset from current annotations, fine-tunes from base.

Usage:
    python training/stage3_layoutlm/train.py
"""

from __future__ import annotations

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


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    cfg = _load_config()
    seed_everything(cfg["seed"])

    prep = prepare_dataset.prepare(cfg)
    labels: list[str] = prep["labels"]
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = STAGE_DIR / "runs" / f"train_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(STAGE_DIR / "config.yaml", run_dir / "config.yaml")

    dataset_dir = prep["dataset_dir"]
    train_rows = _read_jsonl(dataset_dir / "train.jsonl")
    val_rows = _read_jsonl(dataset_dir / "val.jsonl")
    if not train_rows:
        print("Empty training split. Add more annotations and re-run.")
        sys.exit(1)

    # Lazy heavy imports.
    from PIL import Image
    from transformers import (
        AutoProcessor,
        AutoModelForTokenClassification,
        Trainer,
        TrainingArguments,
    )
    import torch
    from torch.utils.data import Dataset

    processor = AutoProcessor.from_pretrained(cfg["model"]["base"], apply_ocr=False)

    class SignDataset(Dataset):
        def __init__(self, rows: list[dict]):
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, i: int):
            row = self.rows[i]
            with Image.open(row["image"]) as im:
                image = im.convert("RGB").copy()
            encoded = processor(
                image,
                row["words"],
                boxes=row["bboxes"],
                word_labels=[label2id[l] for l in row["labels"]],
                padding="max_length",
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            return {k: v.squeeze(0) for k, v in encoded.items()}

    train_ds = SignDataset(train_rows)
    val_ds = SignDataset(val_rows) if val_rows else None

    model = AutoModelForTokenClassification.from_pretrained(
        cfg["model"]["base"],
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )

    args = TrainingArguments(
        output_dir=str(run_dir / "hf"),
        num_train_epochs=cfg["model"]["epochs"],
        per_device_train_batch_size=cfg["model"]["batch"],
        per_device_eval_batch_size=cfg["model"]["batch"],
        gradient_accumulation_steps=int(cfg["model"].get("grad_accum_steps", 1)),
        learning_rate=float(cfg["model"]["learning_rate"]),
        eval_strategy="epoch" if val_ds else "no",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=bool(val_ds),
        metric_for_best_model="eval_loss" if val_ds else None,
        greater_is_better=False,
        seed=cfg["seed"],
        report_to=[],
        logging_steps=10,
    )

    def compute_metrics(p):
        import numpy as np
        from seqeval.metrics import classification_report, f1_score, precision_score, recall_score

        preds = np.argmax(p.predictions, axis=2)
        labels_arr = p.label_ids
        true_seqs, pred_seqs = [], []
        for pred_row, label_row in zip(preds, labels_arr):
            t_row, p_row = [], []
            for pi, li in zip(pred_row, label_row):
                if li == -100:
                    continue
                t_row.append(id2label[int(li)])
                p_row.append(id2label[int(pi)])
            true_seqs.append(t_row)
            pred_seqs.append(p_row)
        return {
            "precision": precision_score(true_seqs, pred_seqs, zero_division=0),
            "recall": recall_score(true_seqs, pred_seqs, zero_division=0),
            "f1": f1_score(true_seqs, pred_seqs, zero_division=0),
        }

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics if val_ds else None,
    )
    trainer.train()

    model.save_pretrained(run_dir / "model")
    processor.save_pretrained(run_dir / "model")

    metrics = trainer.evaluate() if val_ds else {}
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nRun directory: {run_dir}")
    print(f"Metrics: {metrics}")


if __name__ == "__main__":
    main()
