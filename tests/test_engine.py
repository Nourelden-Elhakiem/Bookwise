import numpy as np
import pytest
from sklearn.metrics.pairwise import cosine_similarity

from bookwise.config import CF_WEIGHT, MODES, SHRINKAGE
from bookwise.covers import Edition, preferred
from bookwise.data import canonical, load_data
from bookwise.ui import jacket


def test_work_aggregation(sample):
    books, ratings = sample
    assert len(books) == 7
    assert books.iloc[0].editions == 2
    assert books.iloc[0].author != books.iloc[1].author
    assert list(books.year[:3]) == [2001, 0, 0]
    assert ratings.query("reader==1 and work==0").score.tolist() == [8]
    assert ratings.score.between(1, 10).all()
    assert set(ratings.reader) == set(range(1, 6))
    assert not ratings.duplicated(["reader", "work"]).any()


def test_format_labels_do_not_collapse_volumes():
    def key(title):
        return canonical(title, "author")[1]

    assert key("The White House (Paperback)") == key("White House")
    assert key("Traveller (Book 1)") != key("Traveller (Book 2)")
    assert key("Heart & Soul") == key("Heart and Soul")


def test_missing_and_invalid_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path)
    (tmp_path / "Books.csv").write_text("ISBN,title\n1,Bad\n")
    with pytest.raises(ValueError, match="required columns"):
        load_data(tmp_path)


def test_search(model):
    assert model.search("Eva Lee") == model.search("ÉVA lee")
    assert model.search("Garden night")[0] == 0
    assert model.search("   ") == model.search("MISSING") == []


def test_exact_cosine_and_shrinkage(model):
    s = model.signals(0)
    assert s.overlap[3] == 3
    assert s.overlap[5] == 2
    cosine = cosine_similarity(model.cf.rows[0], model.cf.rows[3])[0, 0]
    assert s.readers[3] == pytest.approx(cosine * 3 / (3 + SHRINKAGE))
    assert model.recommend(0, "Collaborative", 1)[0].work == 3
    assert model.recommend(0, "Content", 1)[0].work == 2


def test_hybrid_formula_and_explanation(model):
    s = model.signals(0)
    for p in model.recommend(0, "Hybrid", 4):
        n = model.counts[p.work]
        weight = 0.2 + 0.8 * n / (n + SHRINKAGE)
        expected = (
            CF_WEIGHT * s.readers[p.work]
            + (1 - CF_WEIGHT) * weight * s.metadata()[p.work]
        )
        assert p.score == pytest.approx(expected)
        assert p.reason
    assert s.publishers[3] and s.metadata()[3] == 0


@pytest.mark.parametrize("mode", MODES)
def test_ranking(model, mode):
    for seed in model.catalog.index:
        items = model.recommend(seed, mode, 12)
        assert items == model.recommend(seed, mode, 12)
        assert len(set(p.work for p in items)) == len(items)
        assert all(p.work != seed for p in items)
        scores = [p.score for p in items if p.score is not None]
        assert all(0 < s <= 1 for s in scores)
        assert scores == sorted(scores, reverse=True)
        assert items[:2] == model.recommend(seed, mode, 2)


def test_popularity_count_and_mean_tie_break(model):
    result = model.recommend(6, "Popularity", 4)
    assert [p.work for p in result[:2]] == [3, 5]
    assert all(p.score is None for p in result)


def test_cold_start(model):
    assert model.counts[4] == 0
    assert not np.any(model.signals(4).overlap)
    first = model.recommend(4, "Hybrid", 1)[0]
    assert first.source == "Content" and first.work == 2
    assert model.recommend(6, "Hybrid", 1)[0].source == "Popularity"
    assert model.recommend(6, "Collaborative", 1)[0].source == "Popularity"


@pytest.mark.parametrize(
    "seed,mode,k",
    [
        (-1, "Hybrid", 5),
        (80, "Content", 3),
        ("abc", "Hybrid", 4),
        (0, "Unknown", 3),
        (0, "Hybrid", -1),
        (0, "Content", 101),
    ],
)
def test_invalid(model, seed, mode, k):
    with pytest.raises(ValueError):
        model.recommend(seed, mode, k)


def test_html_safety_and_cover_fallback(model):
    book = model.catalog.iloc[0].copy()
    book.title = '<script>alert("x")</script>'
    html = jacket(book, preferred(book))
    assert 'data-state="unavailable"' in html
    assert "<img" not in html
    url = "http://images.amazon.com/images/P/0316666343.01.MZZZZZZZ.jpg"
    html = jacket(book, Edition("0316666343", 2001, "Ink", {"M": url}))
    assert "<script" not in html and "&lt;script" in html
    assert 'class="cover-photo"' in html
    assert "https://images.amazon.com/" in html and "http://" not in html
    assert "0316666343" in html


def test_mean_breaks_equal_rating_counts(sample):
    from bookwise.engine import Engine

    books, ratings = sample
    ratings.loc[ratings.work == 5, "score"] = 10
    model = Engine.fit(books, ratings)
    assert [p.work for p in model.recommend(6, "Popularity", 2)] == [5, 3]
