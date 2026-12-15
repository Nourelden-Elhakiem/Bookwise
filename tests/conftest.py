"""Small independent fixtures without any Book-Crossing records."""

import pandas as pd
import pytest
from bookwise.engine import Engine


@pytest.fixture
def sample(tmp_path):
    (tmp_path / "Books.csv").write_text(
        "ISBN,Book-Title,Book-Author,Year-Of-Publication,Publisher\n"
        "000x,Night Garden: A Novel,Éva Lee,2001,Ink\n"
        "000X,Night Garden,Éva Lee,2001,Ink\n"
        "001,Night Garden (Paperback),Eva Lee,1997,Ink\n"
        "002,Night Garden,Rita A.,unknown,Ink\n"
        "003,The Orchard,Eva Lee,2027,Row\n"
        "004,Daybreak,T. River,1999,Ink\n"
        "005,A Far Orchard,Sam North,2000,Row\n"
        "006,North,Kay,2000,Row\n"
        "007,Detached,,0,Ink\n",
        encoding="utf8",
    )
    (tmp_path / "Ratings.csv").write_text(
        "User-ID,ISBN,Book-Rating\n"
        "1,000X,10\n1,001,6\n1,004,9\n1,006,8\n"
        "2,001,9\n2,004,10\n2,006,8\n"
        "3,000x,9\n3,004,8\n3,003,10\n"
        "4,006,9\n4,004,8\n5,006,10\n"
        "5,003,1\n4,zzz,9\n6,007,0\n7,007,11\n"
        "bad,002,8\n8,002,nan\n9,005,-1\n",
        encoding="utf8",
    )
    from bookwise.data import load_data

    return load_data(tmp_path)


@pytest.fixture
def model(sample):
    return Engine.fit(*sample)


@pytest.fixture
def split_sample(sample):
    books, _ = sample
    rows = [(u, (u + j) % len(books), 7 + j) for u in range(1, 31) for j in range(3)]
    return books, pd.DataFrame(rows, columns=["reader", "work", "score"])
