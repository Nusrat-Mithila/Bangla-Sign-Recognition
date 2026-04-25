"""
Import annotations (or fresh images) into a Label Studio instance on a new PC.

This script:
1. Creates the BanglaSignNet project with the correct label config
2. If annotations_latest.json exists -> imports tasks + annotations from it
   Otherwise -> uploads every image in shop-image-download/a-selected/ as a fresh task

Usage:
    python scripts/import_annotations.py

Requires:
    - Label Studio running at localhost:8080 with an account already created
    - Images in shop-image-download/a-selected/
    - data/annotations/label_config.xml
    - (Optional) data/annotations/annotations_latest.json if resuming annotations
"""

import json
import mimetypes
import http.cookiejar
import urllib.request
import urllib.parse
import uuid
from pathlib import Path

BASE_URL = "http://localhost:8080"
REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = REPO_ROOT / "shop-image-download" / "a-selected"
ANNOTATIONS_FILE = REPO_ROOT / "data" / "annotations" / "annotations_latest.json"
LABEL_CONFIG_FILE = REPO_ROOT / "data" / "annotations" / "label_config.xml"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def get_session(email: str, password: str):
    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))

    opener.open(f"{BASE_URL}/user/login")
    csrf = None
    for cookie in cj:
        if cookie.name == "csrftoken":
            csrf = cookie.value
            break

    data = urllib.parse.urlencode({
        "email": email,
        "password": password,
        "csrfmiddlewaretoken": csrf,
    }).encode()
    req = urllib.request.Request(
        f"{BASE_URL}/user/login",
        data=data,
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Referer": f"{BASE_URL}/user/login",
            "X-CSRFToken": csrf,
        },
    )
    opener.open(req)
    return cj, opener


def get_csrf(cj):
    for cookie in cj:
        if cookie.name == "csrftoken":
            return cookie.value
    return ""


def create_project(cj, opener) -> int:
    if not LABEL_CONFIG_FILE.exists():
        raise SystemExit(f"Missing {LABEL_CONFIG_FILE}. Cannot create project without a label config.")
    label_config = LABEL_CONFIG_FILE.read_text(encoding="utf-8")

    csrf = get_csrf(cj)
    body = json.dumps({
        "title": "BanglaSignNet",
        "description": "Bangla-English storefront signboard annotation",
        "label_config": label_config,
        "is_published": True,
    }).encode()

    req = urllib.request.Request(
        f"{BASE_URL}/api/projects",
        data=body,
        headers={
            "Content-Type": "application/json",
            "X-CSRFToken": csrf,
            "Referer": f"{BASE_URL}/",
        },
    )
    resp = opener.open(req)
    project = json.loads(resp.read())
    print(f"Created project ID: {project['id']}")
    return project["id"]


def import_existing_annotations(cj, opener, project_id: int):
    annotations_data = json.loads(ANNOTATIONS_FILE.read_text(encoding="utf-8"))
    print(f"Loaded {len(annotations_data)} tasks from export file.")

    csrf = get_csrf(cj)
    body = json.dumps(annotations_data).encode()
    req = urllib.request.Request(
        f"{BASE_URL}/api/projects/{project_id}/import",
        data=body,
        headers={
            "Content-Type": "application/json",
            "X-CSRFToken": csrf,
            "Referer": f"{BASE_URL}/",
        },
    )
    resp = opener.open(req)
    result = json.loads(resp.read())
    print(f"Import result: {result}")


def _multipart_upload(cj, opener, project_id: int, image_paths: list[Path]):
    """Upload a batch of local images as fresh tasks via multipart/form-data."""
    boundary = "----LSBoundary" + uuid.uuid4().hex
    body = bytearray()

    for p in image_paths:
        mime, _ = mimetypes.guess_type(p.name)
        mime = mime or "application/octet-stream"
        body += f"--{boundary}\r\n".encode()
        body += f'Content-Disposition: form-data; name="{p.name}"; filename="{p.name}"\r\n'.encode()
        body += f"Content-Type: {mime}\r\n\r\n".encode()
        body += p.read_bytes()
        body += b"\r\n"
    body += f"--{boundary}--\r\n".encode()

    csrf = get_csrf(cj)
    req = urllib.request.Request(
        f"{BASE_URL}/api/projects/{project_id}/import",
        data=bytes(body),
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "X-CSRFToken": csrf,
            "Referer": f"{BASE_URL}/",
        },
    )
    resp = opener.open(req)
    return json.loads(resp.read())


def upload_images_as_tasks(cj, opener, project_id: int, batch_size: int = 20):
    images = sorted([p for p in IMAGE_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTS])
    if not images:
        raise SystemExit(f"No images found in {IMAGE_DIR}")
    print(f"Uploading {len(images)} images in batches of {batch_size}...")

    uploaded = 0
    for i in range(0, len(images), batch_size):
        batch = images[i:i + batch_size]
        result = _multipart_upload(cj, opener, project_id, batch)
        uploaded += len(batch)
        print(f"  batch {i // batch_size + 1}: {len(batch)} files  (total {uploaded}/{len(images)})  -> {result}")
    print(f"Uploaded {uploaded} images as tasks.")


def main():
    email = input("Label Studio email [fringecore.team@gmail.com]: ").strip() or "fringecore.team@gmail.com"
    password = input("Label Studio password: ").strip()

    print("Logging in...")
    cj, opener = get_session(email, password)
    print("Logged in.")

    print("Creating project...")
    project_id = create_project(cj, opener)

    if ANNOTATIONS_FILE.exists():
        print(f"Found {ANNOTATIONS_FILE.name} -> importing existing annotations.")
        import_existing_annotations(cj, opener, project_id)
    else:
        print(f"No annotations file found -> uploading fresh images from {IMAGE_DIR.name}/.")
        upload_images_as_tasks(cj, opener, project_id)

    print(f"\nDone. Open http://localhost:8080/projects/{project_id} to continue annotating.")


if __name__ == "__main__":
    main()
