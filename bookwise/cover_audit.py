"""Streaming URL audit for the cover notebook. No images are saved or committed."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
import time
from typing import Iterator

import requests
from PIL import Image

from .covers import SIZES, checked_url, hosts, image_key, source_fields

FIELDS = (
    "isbn",
    "size",
    "url",
    "status",
    "original_status",
    "resolved_url",
    "width",
    "height",
    "checked_utc",
)
MAX_BYTES = 3_000_000


def sources(path: Path, sizes=SIZES) -> Iterator[tuple[str, str, str]]:
    """Stream the raw CSV, including every edition and any missing slots."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            links = source_fields(row)
            for size in sizes:
                yield image_key(row["ISBN"]), size, links[size]


def inspect_image(session, url: str) -> tuple[str, int, int]:
    """Validate the image bytes. A successful HTTP response can contain a 1px GIF."""
    try:
        with session.get(
            url, stream=True, timeout=(8, 14), allow_redirects=False
        ) as response:
            if response.status_code != 200:
                return f"http_{response.status_code}", 0, 0
            if (
                not response.headers.get("Content-Type", "")
                .lower()
                .startswith("image/")
            ):
                return "not_image", 0, 0
            payload = bytearray()
            for block in response.iter_content(chunk_size=32768):
                payload.extend(block)
                if len(payload) > MAX_BYTES:
                    return "too_large", 0, 0
        with Image.open(BytesIO(payload)) as image:
            w, h = image.size
            if min(w, h) < 10:
                return "placeholder", w, h
            if w * h > 8_000_000:
                return "too_large", w, h
            image.load()
            return "ok", w, h
    except requests.Timeout:
        return "timeout", 0, 0
    except requests.RequestException:
        return "network_error", 0, 0
    except (OSError, ValueError, Image.DecompressionBombError):
        return "invalid_image", 0, 0


def check_link(session, isbn: str, size: str, raw: str, delay: float = 0.0) -> dict:
    url = checked_url(raw, isbn, size)
    status = "invalid_url" if raw else "missing"
    original = status
    resolved = ""
    width = height = 0
    if url:
        for i, candidate in enumerate(hosts(url)):
            if delay:
                time.sleep(delay)
            status, width, height = inspect_image(session, candidate)
            if i == 0:
                original = status
            if status == "ok":
                resolved = candidate
                break
            if status in ("http_429", "http_503"):
                break
    return dict(
        zip(
            FIELDS,
            (
                isbn,
                size,
                raw,
                status,
                original,
                resolved,
                width,
                height,
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
            ),
            strict=True,
        )
    )


def audit(
    path: Path,
    output: Path,
    *,
    sizes=SIZES,
    limit: int | None = 50,
    delay: float = 0.5,
    retry_failed: bool = False,
) -> int:
    """Append and flush after every check. Re-running skips previously tested URLs."""
    if limit is not None and limit < 0:
        raise ValueError("Use a non-negative limit or None.")
    if delay < 0 or not sizes or any(k not in SIZES for k in sizes):
        raise ValueError("Choose S, M or L, and a non-negative delay.")
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    if output.exists() and output.stat().st_size:
        with output.open(encoding="utf8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != list(FIELDS):
                raise ValueError("Choose an empty file or a compatible audit CSV.")
            for r in reader:
                if (
                    r["checked_utc"]
                    and r["status"] not in ("http_429", "http_503")
                    and (not retry_failed or r["status"] == "ok")
                ):
                    seen.add((r["isbn"], r["size"], r["url"]))
    count = 0
    failures = 0
    with (
        requests.Session() as session,
        output.open("a", encoding="utf8", newline="") as f,
    ):
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not f.tell():
            writer.writeheader()
        for entry in sources(path, sizes):
            if limit is not None and count >= limit:
                break
            if entry in seen:
                continue
            row = check_link(session, *entry, delay=delay)
            writer.writerow(row)
            f.flush()
            count += 1
            seen.add(entry)
            if count % 100 == 0:
                print(f"Checked {count:,} more links", flush=True)
            failures = (
                failures + 1
                if row["status"] in ("timeout", "network_error", "http_403")
                else 0
            )
            if failures >= 5 or row["status"] in ("http_429", "http_503"):
                print("Paused after repeated failures or rate limiting. Resume later.")
                break
    return count
