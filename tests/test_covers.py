"""Edition mapping and offline tests of the resumable Amazon URL checker."""

import csv
from io import BytesIO
from unittest.mock import MagicMock, Mock

import pytest
from PIL import Image

from bookwise import artifacts, covers
from bookwise.cover_audit import audit, check_link, inspect_image
from bookwise.covers import (
    MEDIA,
    ORIGIN,
    TOKENS,
    Edition,
    candidates,
    checked_url,
    editions,
    preferred,
    source_fields,
)
from bookwise.data import read_books


def link(isbn, size, origin=ORIGIN):
    return f"{origin}/images/P/{isbn}.01.{TOKENS[size]}.jpg"


def test_exact_image_match():
    raw = link("123x", "S", "http://images.amazon.com")
    assert checked_url(raw, "123X", "S") == link("123x", "S")
    assert not checked_url(raw, "123Y", "S")
    assert not checked_url(raw, "123X", "L")
    assert not checked_url(raw + "?bad", "123X", "S")
    assert not checked_url(raw.replace(".com/", ".com.example/"), "123X", "S")
    assert not checked_url(raw.replace("http:", "file:"), "123X", "S")


def test_shifted_image_columns_and_isbn_suffix():
    urls = {k: link("3442248027", k) for k in TOKENS}
    row = {
        "ISBN": "3442248027  3",
        "Publisher": urls["S"],
        "Image-URL-S": urls["M"],
        "Image-URL-M": urls["L"],
        "Image-URL-L": "",
    }
    assert source_fields(row) == urls
    ed = Edition.from_row(row, 1995, "Ink")
    assert ed.isbn == "3442248027" and ed.urls == urls
    assert row["Image-URL-L"] == ""


def test_same_work_keeps_separate_editions_and_local_hints(tmp_path, monkeypatch):
    raw = tmp_path / "books.csv"
    raw.write_text(
        "ISBN,Book-Title,Book-Author,Year-Of-Publication,Publisher,Image-URL-M\n"
        f"001,Night Garden,A Writer,1999,Dark,{link('001', 'M')}\n"
        f"002,Night Garden (Paperback),A Writer,2003,Light,{link('002', 'M')}\n"
    )
    catalog, ids = read_books(raw)
    assert ids == {"001": 0, "002": 0}
    work = catalog.iloc[0]
    a, b = editions(work)
    assert (a.year, a.publisher, b.year, b.publisher) == (1999, "Dark", 2003, "Light")
    assert preferred(work) == a
    monkeypatch.setattr(covers, "ROOT", tmp_path)
    log = tmp_path / ".artifacts/cover-audit/checks.csv"
    log.parent.mkdir(parents=True)
    log.write_text(
        "isbn,size,url,status,resolved_url\n"
        f"001,M,{link('001', 'M')},ok,https://example.org/wrong.jpg\n"
        f"002,M,{link('002', 'M')},ok,{link('002', 'M', MEDIA)}\n"
    )
    covers.verified_hosts.cache_clear()
    try:
        assert preferred(work) == b
        assert candidates(a, "M") == [link("001", "M"), link("001", "M", MEDIA)]
        assert candidates(b, "L") == [link("002", "M", MEDIA), link("002", "M")]
    finally:
        covers.verified_hosts.cache_clear()


def test_editions_survive_cache(model, tmp_path):
    path = tmp_path / "test.zip"
    artifacts.save(model, "key", path)
    work = artifacts.load("key", path).catalog.iloc[0]
    assert [ed.isbn for ed in editions(work)] == ["000X", "001"]


def response(code=200, width=24, mime="image/png"):
    buffer = BytesIO()
    Image.new("RGB", (width, width)).save(buffer, format="PNG")
    item = MagicMock()
    item.__enter__.return_value = item
    item.headers = {"Content-Type": mime}
    item.status_code = code
    item.iter_content.return_value = [buffer.getvalue()]
    return item


@pytest.mark.parametrize(
    "code,width,mime,status",
    [
        (200, 1, "image/gif", "placeholder"),
        (200, 24, "text/html", "not_image"),
        (404, 24, "text/html", "http_404"),
        (200, 24, "image/png", "ok"),
    ],
)
def test_image_validation(code, width, mime, status):
    session = Mock()
    session.get.return_value = response(code, width, mime)
    assert inspect_image(session, link("123", "M"))[0] == status


def test_original_then_media_only():
    session = Mock()
    session.get.side_effect = [response(403), response()]
    result = check_link(session, "001", "S", link("001", "S"))
    assert result["status"] == "ok" and result["original_status"] == "http_403"
    assert result["resolved_url"] == link("001", "S", MEDIA)
    assert result["width"] == 24
    assert check_link(session, "001", "M", link("002", "M"))["status"] == "invalid_url"
    assert check_link(session, "001", "S", "")["status"] == "missing"
    assert session.get.call_count == 2


def test_rate_limit_resume_and_retry(tmp_path, monkeypatch):
    raw = tmp_path / "books.csv"
    raw.write_text(
        "ISBN,Image-URL-M\n" + "".join(f"{i},{link(i, 'M')}\n" for i in range(3))
    )
    checkpoint = tmp_path / "audit/checks.csv"
    get = Mock(
        side_effect=[
            response(429),
            response(),
            response(404),
            response(404),
            response(),
            response(),
        ]
    )
    monkeypatch.setattr("requests.Session.get", get)
    options = dict(sizes=("M",), delay=0)
    assert audit(raw, checkpoint, **options) == 1
    assert audit(raw, checkpoint, limit=1, **options) == 1
    assert audit(raw, checkpoint, **options) == 2
    assert audit(raw, checkpoint, **options) == 0
    assert audit(raw, checkpoint, retry_failed=True, **options) == 1
    with checkpoint.open(newline="") as f:
        assert [r["status"] for r in csv.DictReader(f)] == [
            "http_429",
            "ok",
            "http_404",
            "ok",
            "ok",
        ]
    assert get.call_count == 6
