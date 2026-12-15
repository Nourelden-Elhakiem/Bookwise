"""Versioned, atomic, non-pickle cache of catalog metadata and sparse features."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile
import logging

import pandas as pd
from scipy.sparse import load_npz, save_npz

from . import config, covers, data, engine, features

MATRICES = ("readers", "titles", "authors", "publishers")


def fingerprint(folder: Path = config.DATA) -> str:
    digest = sha256(str(config.SCHEMA).encode())
    for path in [
        folder / "Books.csv",
        folder / "Ratings.csv",
        *(Path(m.__file__) for m in (config, covers, data, features, engine)),
    ]:
        with path.open("rb") as src:
            # Existing GitHub Desktop checkouts may have CRLF in the CSV files.
            pending = b""
            for part in iter(lambda: src.read(1024 * 1024), b""):
                part = pending + part
                pending = b"\r" if part.endswith(b"\r") else b""
                digest.update(part.removesuffix(pending).replace(b"\r\n", b"\n"))
            digest.update(pending)
    return digest.hexdigest()


def save(model: engine.Engine, key: str, path: Path = config.CACHE) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp = Path(file.name)
    try:
        with ZipFile(temp, "w") as archive:
            archive.writestr("fingerprint", key)
            archive.writestr(
                "catalog.parquet",
                model.catalog.to_parquet(index=False, compression="zstd"),
            )
            for name, index in zip(
                MATRICES,
                (model.cf, model.titles, model.authors, model.publishers),
                strict=True,
            ):
                stream = BytesIO()
                save_npz(stream, index.rows)
                archive.writestr(name + ".npz", stream.getvalue())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load(key: str, path: Path = config.CACHE) -> engine.Engine:
    with ZipFile(path) as archive:
        if archive.read("fingerprint").decode() != key:
            raise ValueError("Stale index")
        catalog = pd.read_parquet(BytesIO(archive.read("catalog.parquet")))
        matrices = tuple(
            load_npz(BytesIO(archive.read(name + ".npz"))) for name in MATRICES
        )
        if catalog.empty or any(m.shape[0] != len(catalog) for m in matrices):
            raise ValueError("Inconsistent index")
    return engine.Engine(catalog, matrices)


def get_model(
    key: str, folder: Path = config.DATA, path: Path = config.CACHE, force: bool = False
) -> engine.Engine:
    if not force and path.exists():
        try:
            return load(key, path)
        except (BadZipFile, ValueError, OSError, KeyError, EOFError):
            logging.warning("Rebuilding an outdated or unreadable index.")
    model = engine.Engine.fit(*data.load_data(folder))
    try:
        save(model, key, path)
    except OSError:
        if force:
            raise
        logging.warning("Using an in-memory index. Disk cache unavailable.")
    return model
