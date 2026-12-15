"""Build a reusable search and recommendation index."""

import argparse
import logging

from .artifacts import fingerprint, get_model
from .config import CACHE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force", action="store_true", help="Ignore a valid disk cache"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    model = get_model(fingerprint(), force=args.force)
    logging.info(
        "%s works, %s reader/work scores. Cache: %s",
        f"{len(model.catalog):,}",
        f"{model.counts.sum():,}",
        CACHE,
    )


if __name__ == "__main__":
    main()
