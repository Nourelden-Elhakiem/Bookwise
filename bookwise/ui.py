"""Streamlit controls and escaped HTML for the responsive bookshelf."""

import base64
import json
import re
from html import escape
from pathlib import Path
from urllib.parse import urlencode

import streamlit as st

from .config import ASSETS, MODES, REPORT
from .engine import Engine, Pick
from .covers import Edition, candidates, editions, preferred

SHELF = (
    "0395177111",
    "055321215X",
    "0151008116",
    "185326041X",
    "0441172660",
    "0156528207",
)
NAV = {"discover": "Discover", "popular": "Popular books", "behind": "How it works"}


def uri(path: Path) -> str:
    fmt = {"svg": "image/svg+xml", "ttf": "font/ttf", "webp": "image/webp"}[
        path.suffix[1:]
    ]
    return f"data:{fmt};base64," + base64.b64encode(path.read_bytes()).decode()


@st.cache_data(show_spinner=False)
def stylesheet() -> str:
    css = (ASSETS / "style.css").read_text(encoding="utf8")
    return re.sub(r"asset\(([^)]+)\)", lambda m: "url(" + uri(ASSETS / m[1]) + ")", css)


def header(page: str) -> None:
    st.html(f"<style>{stylesheet()}</style>")
    # Only this fixed local script runs as JavaScript. Catalog markup stays sanitized.
    if page != "behind":
        script = (ASSETS / "covers.js").read_text(encoding="utf8")
        st.html(f"<script>{script}</script>", unsafe_allow_javascript=True)
    links = "".join(
        f'<a href="?page={key}" target="_self" aria-current="{"page" if key == page else "false"}">{label}</a>'
        for key, label in NAV.items()
    )
    st.html(
        f'''<div class="mast"><a href="?page=discover" target="_self" class="brand"><img alt="Bookwise" src="{uri(ASSETS / "brand/horizontal-on-light.svg")}"></a><nav aria-label="Main">{links}</nav></div>'''
    )


def footer() -> None:
    st.html(
        f'''<div class="end"><img alt="" src="{uri(ASSETS / "brand/mark-on-light.svg")}"><span>Bookwise &nbsp; · &nbsp; The Art of Discovery.</span><a href="?page=behind" target="_self">About the catalog</a></div>'''
    )


def jacket(book, edition: Edition, size: str = "M") -> str:
    """Project the edition photo onto a CSS hardback, with a neutral missing state."""
    links = candidates(edition, size)
    label = escape(f"{book.title} — ISBN {edition.isbn}")
    photo = ""
    if links:
        rest = escape("|".join(links[1:]))
        photo = (
            f'<img class="cover-photo" alt="{label}" src="{escape(links[0])}" '
            f'data-next="{rest}" referrerpolicy="no-referrer" loading="lazy" decoding="async">'
        )
    state = "loading" if links else "unavailable"
    return f'''<div class="jacket" data-isbn="{escape(edition.isbn)}" data-state="{state}">
        <div class="volume">
            <div class="back"></div><div class="pages"></div><div class="page-top"></div>
            <div class="binding"></div>
            <div class="front"><span class="unavailable">Cover unavailable</span>{photo}</div>
        </div></div>'''


def gallery(
    model: Engine,
    picks: list[Pick],
    section: str,
    mode: str = "Hybrid",
    k: int = 6,
) -> None:
    cards = []
    for n, pick in enumerate(picks, 1):
        book = model.catalog.iloc[pick.work]
        edition = preferred(book)
        params = urlencode(
            {"book": book.isbn, "edition": edition.isbn, "mode": mode, "k": k}
        )
        title, author = escape(book.title), escape(book.author or "Author unknown")
        detail = ""
        if section == "ranking":
            detail = f'<span class="rating">{book.ratings:,} ratings &nbsp; · &nbsp; {book["mean"]:.1f}/10</span>'
        if section == "matches":
            score = (
                f"{pick.score:.3f} similarity"
                if pick.score is not None
                else "Popular pick"
            )
            detail = f'<span class="rating">{score}</span><span class="why">{escape(pick.reason)}</span>'
        rank = f'<span class="rank">{n:02d}</span>' if section == "ranking" else ""
        year = f" · {edition.year}" if edition.year and section != "shelf" else ""
        cards.append(f'''<a class="card" href="?{escape(params)}" target="_self" title="{title} — {author}">
            {rank}{jacket(book, edition, "L" if section == "shelf" else "M")}<span class="name">{title}</span>
            <span class="author">{author}{year}</span>{detail}</a>''')
    if cards:
        st.html(f'<div class="shelves {section}">{"".join(cards)}</div>')
    else:
        st.info("No other titles are available for this selection.")


def starters(model: Engine) -> None:
    st.html("""<div class="shelf-head"><h2>From the bookshelf</h2>
    <a href="?page=popular" target="_self">View popular books &nbsp; →</a></div>
    <p class="note">Choose a familiar cover to find your next read.</p>""")
    index = {isbn: i for i, isbn in enumerate(model.catalog.isbn) if isbn in SHELF}
    works = [index[isbn] for isbn in SHELF if isbn in index] or model.popular[:6]
    gallery(model, [Pick(int(i), "Shelf", None, "") for i in works], "shelf")


def discover(model: Engine) -> None:
    direct = st.query_params.get("book", "")
    with st.container(key="hero", gap=None):
        st.html("""<div class="lead"><h1>The Art of <em>Discovery.</em></h1>
        <p>Start with a book you love. Find one you haven’t met.</p></div>""")
        with st.form("find", border=False):
            with st.container(
                horizontal=True, vertical_alignment="center", gap="small"
            ):
                query = st.text_input(
                    "Search by title or author",
                    placeholder="Search by title or author",
                    icon=":material/search:",
                    label_visibility="collapsed",
                    max_chars=150,
                )
                submitted = st.form_submit_button("Search", type="primary")
    term = query.strip()
    if submitted and not term:
        st.session_state["clear_book"] = True
        st.info("Type a title or an author, or choose a cover below.")
    if term:
        with st.spinner("Looking through the shelves…"):
            matches = model.search(term)
        if not matches:
            st.info("No titles found. Try a shorter title or the author’s surname.")
            starters(model)
            return

        def label(i: int) -> str:
            book = model.catalog.iloc[i]
            return f"{book.title}  —  {book.author or 'Author unknown'}  ·  {preferred(book).isbn}"

        seed = st.selectbox(
            "Matching books", matches, format_func=label, key=f"selection_{term}"
        )
    elif direct and not st.session_state.get("clear_book"):
        found = model.catalog.index[model.catalog.isbn == direct]
        if found.empty:
            st.warning(
                "That edition isn’t in this catalog. Search by title or author instead."
            )
            starters(model)
            return
        seed = int(found[0])
    else:
        starters(model)
        return
    book = model.catalog.iloc[seed]
    mode_default = st.query_params.get("mode", "Hybrid")
    counts = [4, 6, 8, 10, 12]
    count_default = st.query_params.get("k", "6")
    with st.container(key="selectionbar"):
        left, right = st.columns([1.2, 1], vertical_alignment="center")
        with right:
            with st.container(horizontal=True, gap="small"):
                mode = st.selectbox(
                    "Recommendation method",
                    MODES,
                    index=MODES.index(mode_default) if mode_default in MODES else 0,
                )
                k = st.selectbox(
                    "Books",
                    counts,
                    index=counts.index(int(count_default))
                    if count_default in map(str, counts)
                    else 1,
                    width=94,
                )
            choices = editions(book)
            default = preferred(book)
            pinned = st.query_params.get("edition", "") if not term else ""
            edition = next((e for e in choices if e.isbn == pinned), default)
            if len(choices) > 1:
                pick = st.selectbox(
                    "Edition",
                    list(range(len(choices))),
                    index=choices.index(edition),
                    key=f"edition_{seed}",
                    format_func=lambda pos: " · ".join(
                        str(v)
                        for v in (
                            choices[pos].year,
                            choices[pos].publisher,
                            "ISBN " + choices[pos].isbn,
                        )
                        if v
                    ),
                )
                edition = choices[pick]
        with left:
            stats = [
                str(edition.year) if edition.year else "",
                edition.publisher,
                f"{book['mean']:.1f}/10 across {book.ratings:,} ratings"
                if book.ratings
                else "No explicit ratings",
            ]
            info = " · ".join(escape(s) for s in stats if s)
            st.html(f"""<div class="chosen">{jacket(book, edition, "L")}<div><small>YOUR STARTING BOOK</small>
                <h2>{escape(book.title)}</h2><p>{escape(book.author or "Author unknown")}</p><span>{info}</span><br><span>ISBN {escape(edition.isbn)}</span></div></div>""")
    with st.spinner("Finding books that belong together…"):
        picks = model.recommend(seed, mode, k)
    st.html("<h2>What to read next</h2>")
    if mode == "Hybrid" and any(p.source == "Content" for p in picks):
        st.caption(
            "Too few shared readers for this book. These matches use catalog details."
        )
    if mode != "Popularity" and any(p.source == "Popularity" for p in picks):
        st.caption("Popular picks fill the places where there is no matching evidence.")
    gallery(model, picks, "matches", mode, k)


def popular(model: Engine) -> None:
    st.html("""<div class="intro"><small>THE READING LIST</small><h1>Popular books</h1>
        <p>The 20 most rated books in this collection. Choose one to explore its neighbors.</p></div>""")
    gallery(
        model,
        [Pick(int(i), "Popularity", None, "") for i in model.popular[:20]],
        "ranking",
    )


def behind(key: str) -> None:
    st.html("""<div class="intro"><small>HOW IT WORKS</small><h1>Behind the recommendations</h1>
    <p>One book is the starting point. Bookwise compares books without building a profile of you.</p></div>
    <div class="methods">
    <section><h2>Shared readers</h2><p>Collaborative ranking looks for readers who liked both books. A match based on just one shared reader carries less weight.</p></section>
    <section><h2>Shared details</h2><p>Content ranking compares title words, authors and publishers. It can surface books with no ratings at all.</p></section>
    <section><h2>Two signals</h2><p>Hybrid gives more weight to reading patterns. When those are missing, it uses catalog details. Popularity can fill an incomplete list.</p></section></div>""")
    st.markdown(
        "**How to read the numbers** &nbsp; Similarity is a ranking score within one method. It doesn’t predict how much you’ll enjoy a book. Popularity counts readers who gave an explicit rating."
    )
    st.html("<h2>How the rankings compare</h2>")
    try:
        report = json.loads(REPORT.read_text(encoding="utf8"))
        if report["fingerprint"] != key:
            raise ValueError("Outdated evaluation")
        st.write(
            f"Each of {report['queries']:,} held-out readers contributed one liked book as a starting point. We checked how often their other likes appeared in the first {report['k']} results. Ratings of {report['relevance']}/10 or more counted as likes."
        )
        chart = uri(REPORT.with_suffix(".svg"))
        st.html(
            f'<div class="diagram" tabindex="0"><img alt="Ranking comparisons, with exact values in the table below." src="{chart}"></div>'
        )
        with st.expander("View the numbers and metric definitions"):
            st.table(
                [
                    {
                        "Method": name,
                        **{
                            (
                                "NDCG" if metric == "ndcg" else metric.title()
                            ): f"{v[metric]:.5f}"
                            for metric in ("precision", "recall", "ndcg", "coverage")
                        },
                    }
                    for name, v in report["methods"].items()
                ]
            )
            st.write(
                "Precision measures the share of slots with a known like. Recall measures how many known likes we found. NDCG rewards putting likes near the top. Coverage counts the fraction of the catalog shown at least once."
            )
            st.write(
                f"{report['cold_queries']:,} queries had no collaborative neighbors. This is one random reader split. Unrated titles may still be good choices."
            )
    except (OSError, KeyError, ValueError):
        st.info("No matching benchmark is available for this catalog.")
    st.html("<h2>From catalog to bookshelf</h2>")
    diagram = uri(REPORT.parent / "architecture.svg")
    st.html(
        f'<div class="diagram" tabindex="0"><img src="{diagram}" alt="Book-Crossing editions feed sparse reader and metadata indexes. The ranker selects books for Streamlit. A separate split evaluates rankings."></div>'
    )
    st.markdown(
        "The [Book-Crossing dataset](https://grouplens.org/datasets/book-crossing/) was collected by Cai-Nicolas Ziegler in 2004. See Ziegler, McNee, Konstan and Lausen, *Improving Recommendation Lists Through Topic Diversification*, WWW 2005. Edition covers load from the Amazon image paths recorded in the catalog. Availability varies by edition. Ratings combine editions of the same work."
    )
