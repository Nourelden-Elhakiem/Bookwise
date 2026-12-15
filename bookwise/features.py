"""Sparse item representations. Never materialize a catalog-by-catalog matrix."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as unit_rows

from .config import MIN_LIKES, MIN_READERS, POSITIVE
from .data import normalize


def collaborative(ratings: pd.DataFrame, size: int) -> csr_matrix:
    """Cosine KNN features with one column per active reader."""
    liked = ratings[ratings.score >= POSITIVE]
    active = liked[liked.groupby("reader").work.transform("size") >= MIN_LIKES]
    kept = active[active.groupby("work").reader.transform("size") >= MIN_READERS]
    columns, people = pd.factorize(kept.reader)
    return csr_matrix(
        (kept.score.to_numpy(dtype=np.float32), (kept.work, columns)),
        shape=(size, max(len(people), 1)),
    )


def exact(values: pd.Series) -> csr_matrix:
    """One sparse dimension per known value. Missing metadata is never a match."""
    codes, names = pd.factorize(values.replace("", None))
    rows = np.flatnonzero(codes >= 0)
    return csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, codes[rows])),
        shape=(len(values), max(len(names), 1)),
    )


def content(catalog: pd.DataFrame) -> tuple[csr_matrix, csr_matrix, csr_matrix]:
    """Separate fields prevent publisher-only matches and explain their contributions."""
    texts = catalog.title.map(normalize)
    vec = TfidfVectorizer(dtype=np.float32, stop_words="english", sublinear_tf=True)
    try:
        titles = vec.fit_transform(texts)
    except ValueError as exc:
        if "empty vocabulary" not in str(exc):
            raise
        titles = csr_matrix((len(catalog), 1), dtype=np.float32)
    authors = exact(catalog.author.map(lambda s: normalize(s).replace(" ", "")))
    publishers = exact(catalog.publisher.map(normalize))
    return titles, authors, publishers


class Neighbors:
    """Exact brute-force cosine neighbors via a normalized sparse inverted index."""

    def __init__(self, matrix: csr_matrix):
        self.rows = unit_rows(matrix, copy=False).tocsr()
        self.index = self.rows.T.tocsr()

    def scores(self, seed: int) -> csr_matrix:
        return self.rows[seed] @ self.index
