"""Reader-disjoint ranking experiment. Run with python -m bookwise.evaluate."""

import json
from collections import defaultdict
from math import log2
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import fingerprint
from .config import MODES, POSITIVE, REPORT
from .data import load_data
from .engine import Engine

SEED = 2026
K = 10


def split(ratings: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select readers uniformly, before any activity or relevance filtering."""
    users = np.unique(ratings.reader)
    if len(users) < 2:
        raise ValueError("At least two readers are needed for evaluation.")
    held = np.random.default_rng(seed).permutation(users)[: max(1, len(users) // 5)]
    test = ratings.reader.isin(held)
    return ratings[~test], ratings[test]


def queries(test: pd.DataFrame, seed: int = SEED):
    """One random liked seed per eligible unseen reader, all other likes relevant."""
    rng = np.random.default_rng(seed + 1)
    liked = test[test.score >= POSITIVE]
    for _, group in liked.groupby("reader", sort=True):
        works = np.unique(group.work)
        if len(works) >= 2:
            item = int(rng.choice(works))
            yield item, set(works) - {item}


def metrics(predicted: list[int], relevant: set[int], k: int) -> np.ndarray:
    """Binary NDCG, macro precision and recall. Unfilled slots count as misses."""
    hits = [i for i, item in enumerate(predicted[:k]) if item in relevant]
    dcg = sum(1 / log2(i + 2) for i in hits)
    ideal = sum(1 / log2(i + 2) for i in range(min(k, len(relevant))))
    return np.array([len(hits) / k, len(hits) / len(relevant), dcg / ideal])


def evaluate(books: pd.DataFrame, ratings: pd.DataFrame, k: int = K) -> dict:
    train, test = split(ratings)
    model = Engine.fit(books, train)
    groups = defaultdict(list)
    for item, relevant in queries(test):
        groups[item].append(relevant)
    if not groups:
        raise ValueError("No held-out reader liked at least two distinct works.")
    results = {mode: [] for mode in MODES}
    coverage = {mode: set() for mode in MODES}
    backfill = dict.fromkeys(MODES, 0)
    cold = 0
    for item, targets in groups.items():
        signals = model.signals(item)
        if not np.any(signals.readers):
            cold += len(targets)
        for mode in MODES:
            picks = model.rank(item, signals, mode, k)
            found = [p.work for p in picks]
            coverage[mode].update(found)
            if mode != "Popularity":
                backfill[mode] += sum(p.source == "Popularity" for p in picks) * len(
                    targets
                )
            results[mode].extend(metrics(found, truth, k) for truth in targets)
    n = sum(map(len, groups.values()))
    summary = {}
    for mode in ("Popularity", "Collaborative", "Content", "Hybrid"):
        precision, recall, ndcg = np.mean(results[mode], axis=0)
        summary[mode] = dict(
            precision=precision,
            recall=recall,
            ndcg=ndcg,
            coverage=len(coverage[mode]) / len(books),
            unique_works=len(coverage[mode]),
            popularity_fill_slots=backfill[mode],
        )
    return dict(
        k=k,
        seed=SEED,
        relevance=POSITIVE,
        works=len(books),
        pairs=len(ratings),
        train_readers=train.reader.nunique(),
        test_readers=test.reader.nunique(),
        train_pairs=len(train),
        test_pairs=len(test),
        queries=n,
        distinct_seeds=len(groups),
        cold_queries=cold,
        methods=summary,
    )


def chart(report: dict, path: Path) -> None:
    """Write a portable vector chart directly from measured results."""
    k = report["k"]
    blocks = [
        ("precision", f"Precision@{k}"),
        ("recall", f"Recall@{k}"),
        ("ndcg", f"NDCG@{k}"),
        ("coverage", "Catalog coverage"),
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 510" role="img">',
        "<title>Bookwise ranking results. Each panel uses its own scale.</title>",
        '<rect width="1000" height="510" rx="16" fill="#f4f0e6"/>',
        '<g fill="#193b32" font-family="Arial, sans-serif">',
    ]
    for j, (key, title) in enumerate(blocks):
        x, y = 28 + (j % 2) * 492, 40 + (j // 2) * 230
        svg.append(
            f'<text x="{x}" y="{y}" font-size="22" font-weight="600">{title}</text>'
        )
        maximum = max(v[key] for v in report["methods"].values()) or 1
        for i, (mode, row) in enumerate(report["methods"].items()):
            pos = y + 40 + i * 39
            width = 214 * row[key] / maximum
            color = ("#917144", "#204d41", "#568273", "#2e5a71")[i]
            svg.extend(
                [
                    f'<text x="{x}" y="{pos}" font-size="17">{mode}</text>',
                    f'<rect x="{x + 137}" y="{pos - 14}" width="{width:.4f}" height="15" rx="2" fill="{color}"/>',
                    f'<text x="{x + 440}" y="{pos}" font-size="17" text-anchor="end">{row[key]:.5f}</text>',
                ]
            )
    svg.append(
        f'<text x="28" y="486" font-size="16">Each scale runs from zero to the panel maximum.  ·  {report["queries"]:,} held-out readers</text></g></svg>'
    )
    path.write_text("\n".join(svg) + "\n", encoding="utf-8")


def main() -> None:
    report = evaluate(*load_data())
    report["fingerprint"] = fingerprint()
    REPORT.parent.mkdir(exist_ok=True)
    text = json.dumps(report, indent=2, allow_nan=False)
    REPORT.write_text(text + "\n", encoding="utf-8")
    chart(report, REPORT.with_suffix(".svg"))
    print(text)


if __name__ == "__main__":
    main()
