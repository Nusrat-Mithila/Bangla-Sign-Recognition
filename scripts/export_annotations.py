"""Export annotations from Label Studio to the repo.

Reads directly from the local Label Studio SQLite DB (under %LOCALAPPDATA%)
because LS 1.23.0 disables both legacy token and session auth on /api/* —
making the HTTP export endpoint unusable from a script. The DB is local and
authoritative; bypassing the API is reliable and avoids the auth dance.

Output shape mirrors what the LS UI's "Export → JSON" button produces, so
downstream code (training/common/annotations.py) is unchanged.

Usage:
    python scripts/export_annotations.py
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ID = 1
REPO_ROOT = Path(__file__).resolve().parent.parent
EXPORT_DIR = REPO_ROOT / "data" / "annotations"


def _ls_db_path() -> Path:
    """Locate the Label Studio sqlite on Windows.

    Default: %LOCALAPPDATA%/label-studio/label-studio/label_studio.sqlite3
    Override with LS_DB env var if non-standard install.
    """
    explicit = os.environ.get("LS_DB")
    if explicit:
        return Path(explicit)
    local = os.environ.get("LOCALAPPDATA", "")
    if not local:
        raise RuntimeError("LOCALAPPDATA not set; pass LS_DB=<path-to-sqlite> env var")
    return Path(local) / "label-studio" / "label-studio" / "label_studio.sqlite3"


def _strip_filename(file_path: str) -> str:
    """data_import_fileupload.file is e.g. 'upload/1/0f071525-foo.jpg' — return basename."""
    return Path(file_path).name


def export_from_db(db_path: Path) -> tuple[list[dict], str]:
    if not db_path.exists():
        raise FileNotFoundError(f"Label Studio DB not found at {db_path}")
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    try:
        # Project label config (so callers can verify the schema matches what they expect).
        proj_row = con.execute(
            "SELECT label_config FROM project WHERE id = ?", (PROJECT_ID,)
        ).fetchone()
        if proj_row is None:
            raise RuntimeError(f"Project {PROJECT_ID} not found in {db_path}")
        label_config = proj_row["label_config"] or ""

        task_rows = con.execute(
            """
            SELECT t.id AS task_id, t.data AS data_json, fu.file AS file_path
            FROM task t
            LEFT JOIN data_import_fileupload fu ON fu.id = t.file_upload_id
            WHERE t.project_id = ?
            ORDER BY t.id
            """,
            (PROJECT_ID,),
        ).fetchall()

        out: list[dict] = []
        for t in task_rows:
            ann_rows = con.execute(
                """
                SELECT id, result, was_cancelled, created_at, updated_at, lead_time
                FROM task_completion
                WHERE task_id = ?
                ORDER BY updated_at
                """,
                (t["task_id"],),
            ).fetchall()
            annotations = []
            for a in ann_rows:
                try:
                    result = json.loads(a["result"]) if a["result"] else []
                except json.JSONDecodeError:
                    result = []
                annotations.append(
                    {
                        "id": a["id"],
                        "result": result,
                        "was_cancelled": bool(a["was_cancelled"]),
                        "created_at": a["created_at"],
                        "updated_at": a["updated_at"],
                        "lead_time": a["lead_time"],
                    }
                )
            file_upload = _strip_filename(t["file_path"]) if t["file_path"] else ""
            try:
                data = json.loads(t["data_json"]) if t["data_json"] else {}
            except json.JSONDecodeError:
                data = {}
            out.append(
                {
                    "id": t["task_id"],
                    "data": data,
                    "file_upload": file_upload,
                    "annotations": annotations,
                }
            )
        return out, label_config
    finally:
        con.close()


def main() -> int:
    try:
        db_path = _ls_db_path()
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return 1
    print(f"Reading: {db_path}")

    try:
        data, label_config = export_from_db(db_path)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        return 1

    total = len(data)
    annotated = sum(
        1 for t in data if any(not a["was_cancelled"] for a in t["annotations"])
    )
    print(f"Total tasks: {total}, Annotated (>=1 non-cancelled): {annotated}")

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    latest_path = EXPORT_DIR / "annotations_latest.json"
    latest_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {latest_path}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_path = EXPORT_DIR / f"annotations_{ts}.json"
    checkpoint_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {checkpoint_path}")

    config_path = EXPORT_DIR / "label_config.xml"
    config_path.write_text(label_config, encoding="utf-8")
    print(f"Saved: {config_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
