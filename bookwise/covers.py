"""Read edition-specific Amazon URLs from Book-Crossing without guessing missing paths."""

from __future__ import annotations

import csv
import json
import logging
import re
from dataclasses import dataclass
from functools import lru_cache

from .config import ROOT

SIZES = ("S", "M", "L")
TOKENS = {"S": "THUMBZZZ", "M": "MZZZZZZZ", "L": "LZZZZZZZ"}
ORIGIN = "https://images.amazon.com"
MEDIA = "https://m.media-amazon.com"
# These three ISBN cells have trailing debris in the source CSV. Only the
# corresponding exact image identifiers are accepted for them.
FIX = {
    "3518365479<90": "3518365479",
    "3442248027  3": "3442248027",
    "0385722206  0": "0385722206",
}


def image_key(raw: str) -> str:
    key = raw.strip().upper().replace("-", "")
    return FIX.get(key, key)


def source_fields(row: dict) -> dict[str, str]:
    """Restore the three shifted image columns found in the supplied CSV."""
    urls = [(row.get("Image-URL-" + size) or "").strip() for size in SIZES]
    pub = (row.get("Publisher") or "").strip()
    if (
        not urls[2]
        and pub.endswith(".01.THUMBZZZ.jpg")
        and urls[0].endswith(".01.MZZZZZZZ.jpg")
        and urls[1].endswith(".01.LZZZZZZZ.jpg")
    ):
        urls = [pub, *urls[:2]]
    return dict(zip(SIZES, urls, strict=True))


def checked_url(raw: str, isbn: str, size: str) -> str:
    """Allow only the dataset host, path, exact edition ID and expected format."""
    if not raw:
        return ""
    match = re.fullmatch(
        r"https?://images[.]amazon[.]com/images/P/([a-zA-Z0-9]+)[.]01[.]([A-Z]+)[.]jpg",
        raw,
    )
    if not match or match[1].upper() != image_key(isbn) or match[2] != TOKENS[size]:
        return ""
    return raw.replace("http://", "https://", 1)


def hosts(url: str) -> tuple[str, str]:
    """Keep the CSV path on both Amazon hosts, including the original size code."""
    return url, url.replace(ORIGIN, MEDIA, 1)


@dataclass(frozen=True)
class Edition:
    isbn: str
    year: int
    publisher: str
    urls: dict[str, str]

    @classmethod
    def from_row(cls, row: dict, year: int, publisher: str) -> Edition:
        isbn = image_key(row["ISBN"])
        urls = {k: checked_url(v, isbn, k) for k, v in source_fields(row).items()}
        return cls(isbn, year, publisher, {k: u for k, u in urls.items() if u})

    def encode(self) -> str:
        return json.dumps(
            [self.isbn, self.year, self.publisher, self.urls],
            ensure_ascii=False,
            separators=(",", ":"),
        )


def editions(book) -> list[Edition]:
    """A work may have many ISBNs. Never combine an image and another edition's details."""
    return [
        Edition(*json.loads(line)) for line in book.cover_editions.split("\n") if line
    ]


@lru_cache(maxsize=1)
def verified_hosts() -> dict[str, str]:
    """Keep one host flag per positive result. The CSV can never redirect a request."""
    hints = {}
    for path in (
        ROOT / "docs/cover-sample.csv",
        ROOT / ".artifacts/cover-audit/checks.csv",
    ):
        if not path.is_file():
            continue
        try:
            with path.open(encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    if row.get("status") != "ok" or row.get("size") not in SIZES:
                        continue
                    isbn = row.get("isbn") or ""
                    size = row["size"]
                    url = checked_url(row.get("url") or "", isbn, size)
                    if url and row.get("resolved_url") in hosts(url):
                        hints[isbn + size] = (
                            MEDIA if row["resolved_url"] != url else ORIGIN
                        )
        except (OSError, UnicodeError, csv.Error):
            logging.warning(
                "Cannot read cover hints in %s. Using dataset URLs.", path.name
            )
    return hints


def preferred(book) -> Edition:
    """Prefer a verified edition, preserving catalog order within each group."""
    choices = editions(book)
    hints = verified_hosts()
    for sizes in (("M", "L"), ("S",)):
        for ed in choices:
            if any(k in ed.urls and ed.isbn + k in hints for k in sizes):
                return ed
    return next((ed for ed in choices if ed.urls), choices[0])


def candidates(ed: Edition, size: str) -> list[str]:
    """Use the requested size first. A cached success may avoid an extra failed request."""
    order = {"L": "LMS", "M": "MLS", "S": "SML"}[size]
    result = []
    for key in order:
        url = checked_url(ed.urls.get(key, ""), ed.isbn, key)
        if url:
            pair = hosts(url)
            if verified_hosts().get(ed.isbn + key) == MEDIA:
                pair = pair[::-1]
            result.extend(pair)
    return result
