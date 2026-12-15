"""Validate the Book-Crossing export and resolve ISBNs before any split."""

import csv
import re
import unicodedata
from html import unescape
from pathlib import Path

import pandas as pd

from .config import DATA
from .covers import Edition

# ISBN corrections from the exploratory notebook. Only fill absent fields.
REPAIRS = {
    "0751352497": ("DK", "Dorling Kindersley Publishers Ltd"),
    "9627982032": ("Larissa Anne Downe", "Edinburgh Financial Publishing"),
    "193169656X": ("Elaine Corvidae", "NovelBooks, Inc."),
    "1931696993": ("Linnea Sinclair", "Novelbooks, Incorporated"),
}
# Strip edition labels, never blanket-strip numbers or arbitrary subtitles.
EDITION = re.compile(
    r"\s*(?:[,:-]?\s*\b(?:a novel|a memoir|a thriller|a fairy story|paperback|hardcover|large print|"
    r"mass market paperback|audio cd|unabridged|\d+(?:st|nd|rd|th) edition)\b|"
    r"\((?:a novel|large print|paperback|hardcover|audio[^()]*|unabridged|"
    r"[^()]*\((?:paperback|hardcover)\))\))\s*$",
    re.I,
)
NONWORD = re.compile(r"[\W_]+", re.UNICODE)
ACCENTS = dict.fromkeys(range(0x300, 0x370))


def normalize(text: str) -> str:
    """Match case, accents, punctuation and spacing across queries and metadata."""
    flat = unicodedata.normalize("NFKD", text.casefold()).translate(ACCENTS)
    return NONWORD.sub(" ", flat.replace("’", "").replace("'", "")).strip()


def clean(value: str) -> str:
    text = " ".join(unescape(value or "").split())
    if "Ã" in text:
        try:
            return text.replace("Ã?Â", "Ã").encode("latin1").decode("utf8")
        except UnicodeError:
            pass
    return text


def isbn_key(value: str) -> str:
    return value.replace("-", "").strip().upper()


LABEL = re.compile(
    r"\s+\((?=[^\n]*(?:classics?|library|editions?|backlist|paperback|hardcover|"
    r"large print|best reading|wordsworth collection|movie art cover|dune chronicles|"
    r"the lord of the rings, part|alex awards|reissue|study texts|bbc series|"
    r"gemstar|everyman s[.]|audio cassette|thorndike|large type|book club|"
    r"signet|perennial|penguin|paperbacks|recorded books))"
    r"(?:[^()]|\([^()]*\))*\)$",
    re.I,
)
# A few alternate titles observed in this export, scoped by author.
ALIASES = {
    "jrrtolkien": (
        r"(?:(?:the |el |der |der kleine |bilbo,? le |lo hobbit / the )?hobbit)(?:[: ,]+(?:or,? there and back again|the enchanting prelude to the lord of the rings)| \(lord of the rings \(audio\)\)| oder hin und zurück|\. sonderausgabe)?[.]?",
        "The Hobbit",
    ),
    "janeausten": (
        r"pride (?:and |& )?prejudice(?:: an authoritative text.*)?",
        "Pride and Prejudice",
    ),
    "fscottfitzgerald": (
        r"(?:der grobe gatsby/)?(?:the )?great gatsby(?: cd| authorized text| [(]great gatsby hre[)])?",
        "The Great Gatsby",
    ),
    "antoinedesaintexupery": (
        r"(?:the little prince(?:: paperback picturebook)?|le petit prince(?: [(]the little prince[)] in french)?|el principito(?: / the little prince)?|maly ksiaze: little prince)",
        "The Little Prince",
    ),
    "georgeorwell": (
        r"(?:nineteen eighty[- ]four|(?:george orwell's )?1984(?: [(] neunzehnhundertvierundachtzig[)].*)?)[.]?",
        "1984",
    ),
    "paulocoelho": (
        r"(?:the )?(?:illustrated )?alchemist(?:, the|: a fable about following your dream)?",
        "The Alchemist",
    ),
    "harperlee": (
        r"(?:new windmills: )?to kill a mockingbird(?: \(new windmills\)| - hhp edt| : the 40th anniversary edition.*)?",
        "To Kill a Mockingbird",
    ),
    "jkrowling": (
        r"harry potter (?:&|and) (?:philosopher|sorcerer)'?s stone(?: \(.*)?",
        "Harry Potter and the Sorcerer's Stone",
    ),
    "frankherbert": (
        r"(?:illustrated )?dune(?: \(remembering tomorrow\)| aus special promo)?",
        "Dune",
    ),
}


def canonical(title: str, author_id: str) -> tuple[str, str]:
    """Remove known format/series labels, retaining distinct volume numbers."""
    stem = EDITION.sub("", LABEL.sub("", title)).strip(" :-,") or title
    if author_id == "jkrowling":
        stem = re.sub(r"\s+\((?:Harry Potter|Book \d).*?$", "", stem, flags=re.I)
    if author_id in ALIASES:
        pattern, label = ALIASES[author_id]
        if re.fullmatch(pattern, stem, flags=re.I):
            stem = label
    stem = re.sub(
        r"(?i)(?:, (?:third|second) edition| : student edition|: with a memoir of .+| : cha riv \*nr\*)$",
        "",
        stem,
    )
    if author_id == "danbrown" and stem.endswith(" / The Da Vinci Code"):
        stem = "The Da Vinci Code"
    # Many exports include an imprint or an alternative format after a colon.
    stem = (
        re.sub(
            r"(?i)\s*:\s*(?:a novel of.*|an authoritative text.*|a memoir|a thriller|a fairy story)$",
            "",
            stem,
        )
        or title
    )
    key = normalize(stem.replace("&", " and "))
    key = re.sub(r"^the | the$", "", key) or key
    return stem, key


def read_books(path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Choose the first metadata record per work independently of reader activity."""
    works, by_isbn, records = {}, {}, []
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        fields = [
            "ISBN",
            "Book-Title",
            "Book-Author",
            "Year-Of-Publication",
            "Publisher",
        ]
        if not set(fields).issubset(rows.fieldnames or []):
            raise ValueError(f"{path.name} lacks required columns: {fields}")
        for row in rows:
            isbn, title, author, year, publisher = (clean(row[f]) for f in fields)
            isbn = isbn_key(isbn)
            if not isbn or not title or isbn in by_isbn:
                continue
            # Three records in this export have an escaped quote and shifted fields.
            if '";' in title and author.isdigit() and not year.isdigit():
                title, raw_author = title.rsplit('";', 1)
                title = title.rstrip(chr(92))
                publisher, year, author = year, author, raw_author.strip('" ')
            fill_author, fill_pub = REPAIRS.get(isbn, ("", ""))
            author, publisher = author or fill_author, publisher or fill_pub
            if publisher.casefold() in {"not avail", "not available", "unknown"}:
                publisher = ""
            if author.casefold() in {
                "unknown",
                "anonymous",
                "various",
                "not available",
                "not avail",
            }:
                author = ""
            if author.isupper() and len(author) > 4:
                author = author.title()
            year = (
                int(year)
                if year.isascii() and year.isdigit() and 1000 <= int(year) <= 2005
                else 0
            )
            author_id = normalize(author).replace(" ", "")
            stem, title_id = canonical(title, author_id)
            key = (title_id or isbn, author_id or isbn)
            edition = Edition.from_row(row, year, publisher).encode()
            if key not in works:
                works[key] = len(records)
                records.append([isbn, stem, author, year, publisher, 1, edition])
            else:
                record = records[works[key]]
                record[5] += 1
                record[6] += "\n" + edition
                if normalize(stem) == "the " + normalize(record[1]):
                    record[1] = stem
            by_isbn[isbn] = works[key]
    if not records:
        raise ValueError("Books.csv has no usable titles.")
    frame = pd.DataFrame(
        records,
        columns=[
            "isbn",
            "title",
            "author",
            "year",
            "publisher",
            "editions",
            "cover_editions",
        ],
    )
    return frame, by_isbn


def load_data(folder: Path = DATA) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep explicit scores 1–10. Average repeated reader/work pairs across editions."""
    catalog, ids = read_books(folder / "Books.csv")
    parts = []
    for chunk in pd.read_csv(
        folder / "Ratings.csv",
        dtype=str,
        keep_default_na=False,
        usecols=["User-ID", "ISBN", "Book-Rating"],
        chunksize=100_000,
    ):
        score = pd.to_numeric(chunk["Book-Rating"], errors="coerce")
        reader = pd.to_numeric(chunk["User-ID"], errors="coerce")
        valid = score.isin(range(1, 11)) & (reader > 0) & (reader % 1 == 0)
        work = chunk.loc[valid, "ISBN"].map(lambda x: ids.get(isbn_key(x)))
        frame = pd.DataFrame(
            {"reader": reader[valid], "work": work, "score": score[valid]}
        )
        parts.append(
            frame.dropna().astype(
                {"reader": "int64", "work": "int32", "score": "float32"}
            )
        )
    if not parts or not any(len(part) for part in parts):
        raise ValueError(
            "Ratings.csv contains no valid explicit ratings for this catalog."
        )
    ratings = pd.concat(parts, ignore_index=True)
    return catalog, ratings.groupby(["reader", "work"], as_index=False)["score"].mean()
