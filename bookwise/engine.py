"""Query-time retrieval and transparent deterministic ranking."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .config import CF_WEIGHT, MODES, SHRINKAGE
from .data import normalize
from .features import Neighbors, collaborative, content


@dataclass(frozen=True)
class Pick:
    work: int
    source: str
    score: float | None
    reason: str


@dataclass
class Signals:
    readers: np.ndarray
    overlap: np.ndarray
    titles: np.ndarray
    authors: np.ndarray
    publishers: np.ndarray

    def metadata(self) -> np.ndarray:
        base = 0.45 * self.titles + 0.50 * self.authors
        return base + 0.05 * self.publishers * (base > 0)


class Engine:
    """Work IDs are positions in the canonical catalog, stable for a given export."""

    def __init__(self, catalog: pd.DataFrame, matrices: tuple[csr_matrix, ...]):
        self.catalog = catalog
        self.cf, self.titles, self.authors, self.publishers = map(Neighbors, matrices)
        binary = self.cf.rows.copy()
        binary.data.fill(1)
        self.likes = binary
        self.postings = binary.T.tocsr()
        self.counts = catalog["ratings"].to_numpy()
        self.means = catalog["mean"].to_numpy()
        self.order = np.lexsort((np.arange(len(catalog)), -self.means, -self.counts))
        self.popular = self.order[self.counts[self.order] > 0]
        self.lookup = catalog["search"].tolist()

    @classmethod
    def fit(cls, books: pd.DataFrame, ratings: pd.DataFrame) -> "Engine":
        """Only the supplied ratings may contribute to model features or statistics."""
        catalog = books.copy()
        stats = ratings.groupby("work").score.agg(["size", "mean"])
        catalog["ratings"] = (
            stats["size"].reindex(catalog.index, fill_value=0).astype("int32")
        )
        catalog["mean"] = stats["mean"].reindex(catalog.index, fill_value=0)
        catalog["search"] = (
            catalog.title.str.replace("&", " and ") + " " + catalog.author
        ).map(normalize)
        matrices = (collaborative(ratings, len(catalog)), *content(catalog))
        return cls(catalog, matrices)

    def search(self, query: str, limit: int = 30) -> list[int]:
        """All words may match in any order. Prioritize exact titles and rating support."""
        term = normalize(query.replace("&", " and "))
        if not term or limit < 1:
            return []
        tokens = [t for t in term.split() if t != "the"] or [term]
        hits = [
            i for i, name in enumerate(self.lookup) if all(t in name for t in tokens)
        ]
        hits.sort(
            key=lambda i: (-self.counts[i], not self.lookup[i].startswith(term), i)
        )
        shortlist = hits[: max(100, limit)]
        shortlist.sort(
            key=lambda i: normalize(self.catalog.title.iat[i].replace("&", " and "))
            != term
        )
        return shortlist[:limit]

    def signals(self, seed: int) -> Signals:
        if not isinstance(seed, Integral) or not 0 <= seed < len(self.catalog):
            raise ValueError("Unknown book. Choose a title from the catalog.")
        overlap = (self.likes[seed] @ self.postings).toarray().ravel()
        cosine = self.cf.scores(seed).toarray().ravel()
        adjusted = cosine * overlap / (overlap + SHRINKAGE)
        fields = [
            x.scores(seed).toarray().ravel()
            for x in (self.titles, self.authors, self.publishers)
        ]
        for values in (adjusted, overlap, *fields):
            values[seed] = 0
        return Signals(adjusted, overlap, *fields)

    def rank(self, seed: int, signals: Signals, mode: str, k: int) -> list[Pick]:
        """Rank a shared set of query features. Popularity backfills empty slots."""
        if mode not in MODES:
            raise ValueError(f"Unknown mode: {mode}")
        if not isinstance(k, Integral) or not 1 <= k <= 100:
            raise ValueError("Choose between 1 and 100 results.")
        selected = {int(seed)}
        picks = []
        source = mode
        if mode != "Popularity":
            scores = signals.readers
            if mode == "Content" or (mode == "Hybrid" and not np.any(scores)):
                source = "Content"
                scores = signals.metadata()
            elif mode == "Hybrid":
                # Shrink weak metadata-only candidates while preserving a cold-item floor.
                confidence = 0.2 + 0.8 * self.counts / (self.counts + SHRINKAGE)
                scores = (
                    CF_WEIGHT * scores
                    + (1 - CF_WEIGHT) * confidence * signals.metadata()
                )
            ids = np.flatnonzero(scores > 0)
            order = np.lexsort((ids, -self.counts[ids], -scores[ids]))
            for idx in ids[order]:
                work = int(idx)
                if work in selected:
                    continue
                reason = explain(signals, work, source)
                picks.append(Pick(work, source, min(float(scores[work]), 1.0), reason))
                selected.add(work)
                if len(picks) == k:
                    return picks
        for idx in self.popular:
            if len(picks) >= k:
                break
            if idx not in selected:
                picks.append(
                    Pick(int(idx), "Popularity", None, "Frequently rated by readers.")
                )
                selected.add(int(idx))
        return picks

    def recommend(self, seed: int, mode: str = "Hybrid", k: int = 6) -> list[Pick]:
        return self.rank(seed, self.signals(seed), mode, k)


def explain(s: Signals, i: int, mode: str) -> str:
    reasons = []
    if mode != "Content" and s.overlap[i]:
        n = int(s.overlap[i])
        reasons.append(f"{n:,} {'reader liked' if n == 1 else 'readers liked'} both")
    if mode != "Collaborative":
        if s.authors[i]:
            reasons.append("same author")
        elif s.titles[i]:
            reasons.append("shared title words")
        if s.publishers[i] and (s.authors[i] or s.titles[i]):
            reasons.append("same publisher")
    return " · ".join(reasons).capitalize() + "."
