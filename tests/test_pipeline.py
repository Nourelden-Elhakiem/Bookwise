from math import log2

import numpy as np
import pytest

from bookwise.artifacts import fingerprint, get_model, load, save
from bookwise.config import MODES
from bookwise.engine import Engine
from bookwise.evaluate import evaluate, metrics, queries, split


def test_artifact_roundtrip_and_stale_key(model, tmp_path):
    path = tmp_path / "index.zip"
    key = fingerprint(tmp_path)
    save(model, key, path)
    cached = load(key, path)
    for mode in MODES:
        got = cached.recommend(0, mode)
        expected = model.recommend(0, mode)
        assert [p.work for p in got] == [p.work for p in expected]
        np.testing.assert_allclose(
            [p.score or 0 for p in got], [p.score or 0 for p in expected], rtol=1e-6
        )
    with pytest.raises(ValueError, match="Stale"):
        load("other", path)
    (tmp_path / "Ratings.csv").write_text("User-ID,ISBN,Book-Rating\n42,003,9\n")
    assert fingerprint(tmp_path) != key
    assert get_model(fingerprint(tmp_path), tmp_path, path).counts.sum() == 1


def test_corrupt_artifact_rebuilt(sample, tmp_path):
    path = tmp_path / "broken.zip"
    path.write_bytes(b"broken")
    key = fingerprint(tmp_path)
    found = get_model(key, tmp_path, path)
    assert found.counts.sum() == len(sample[1])
    assert load(key, path).catalog.equals(found.catalog)


def test_split_is_reader_disjoint(split_sample):
    books, ratings = split_sample
    train, test = split(ratings)
    assert not set(train.reader) & set(test.reader)
    assert len(test) + len(train) == len(ratings)
    assert split(ratings)[1].equals(test)
    model = Engine.fit(books, train)
    assert model.counts.sum() == len(train)
    assert len(list(queries(test))) == test.reader.nunique()
    for seed, relevant in queries(test):
        assert seed not in relevant and len(relevant) == 2


def test_metrics():
    p, r, n = metrics([0, 2, 3], {2, 4}, 3)
    assert p == pytest.approx(1 / 3)
    assert r == pytest.approx(0.5)
    assert n == pytest.approx((1 / log2(3)) / (1 + 1 / log2(3)))
    assert metrics([], {5}, 3).tolist() == [0, 0, 0]


def test_repeatable_comparison(split_sample):
    result = evaluate(*split_sample, k=3)
    assert result == evaluate(*split_sample, k=3)
    assert result["queries"] == 6
    assert set(result["methods"]) == set(MODES)
    for row in result["methods"].values():
        assert row["coverage"] == row["unique_works"] / result["works"]
        assert 0 <= row["ndcg"] <= 1


def test_windows_checkout_has_the_same_fingerprint(sample, tmp_path):
    key = fingerprint(tmp_path)
    for csv in tmp_path.glob("*.csv"):
        csv.write_bytes(
            csv.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        )
    assert fingerprint(tmp_path) == key
