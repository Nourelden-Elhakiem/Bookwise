"""Bookwise Streamlit entry point."""

import logging
from pathlib import Path

import streamlit as st
from PIL import Image

from bookwise import ui
from bookwise.artifacts import fingerprint, get_model
from bookwise.config import ASSETS, DATA
from bookwise.engine import Engine


@st.cache_data(show_spinner=False)
def dataset_key(changes: tuple) -> str:
    return fingerprint()


@st.cache_resource(
    show_spinner="Opening the catalog. The first visit builds the search index…"
)
def catalog(key: str) -> Engine:
    return get_model(key)


def main() -> None:
    st.set_page_config(
        page_title="Bookwise · The Art of Discovery",
        page_icon=Image.open(ASSETS / "brand/favicon.png"),
        layout="wide",
    )
    page = st.query_params.get("page", "discover")
    if page not in {"popular", "behind"}:
        page = "discover"
    ui.header(page)
    try:
        paths = [
            DATA / "Books.csv",
            DATA / "Ratings.csv",
            *sorted(Path(__file__).parent.glob("bookwise/*.py")),
        ]
        key = dataset_key(
            tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in paths)
        )
        if page == "behind":
            ui.behind(key)
        elif page == "popular":
            ui.popular(catalog(key))
        else:
            ui.discover(catalog(key))
    except FileNotFoundError as error:
        st.error(
            f"The catalog cannot open. Restore {Path(error.filename or 'the missing file').name} and reload."
        )
    except (ValueError, OSError, KeyError):
        logging.exception("Unable to open Bookwise")
        st.error(
            "The catalog couldn’t be read. Check the CSV headers and run python -m bookwise.train --force."
        )
    ui.footer()


if __name__ == "__main__":
    main()
