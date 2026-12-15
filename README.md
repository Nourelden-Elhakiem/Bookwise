![Bookwise — The Art of Discovery. An open book unfolds into a river between wooded mountains.](assets/brand/banner.png)

# Bookwise

Start with a book you love. Bookwise finds neighboring titles using shared readers, title words, authors and publishers. Each result tells you why it appeared.

[Explore the rankings](#ranking-results) · [Run locally](#run-locally) · [View on mobile](docs/screenshots/mobile.webp) · [Live demo of the original KNN app](https://nti-bookrecommendation.streamlit.app/)

The live link opens **Book Recommender System**. The Bookwise interface shown here runs from this checkout.

![Bookwise discovery screen with search and six edition covers on the 3D bookshelf](docs/screenshots/discover.webp)

## Browse the collection

- **Discover** searches by title or author. Try *Pride and Prejudice*, select a matching book, then choose the method and 4, 6, 8, 10 or 12 results. Use **Edition** to switch the ISBN, cover, publisher and year together. Select any result to start another search.
- **Popular books** lists the 20 most rated works. Rating counts and mean scores describe different things. The most rated book may have a lower average.
- **How it works** explains the evidence behind each match and compares all four methods on held-out readers.

![Hybrid recommendations for Pride and Prejudice, with the selected edition and reasons for each match](docs/screenshots/recommendations.webp)

[Popular books gallery](docs/screenshots/ranking.webp) · [Methods and evaluation screen](docs/screenshots/methods.webp)

## Run locally

Use Python 3.12 and run these commands from the repository root, the folder containing `app.py`. The catalog is included in `Dataset/`. No account or API key is required.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m bookwise.train
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS or Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m bookwise.train
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). The training command prepares the first visit. Streamlit also builds a missing index automatically. A valid index is reused across restarts, and the in-memory model is shared across sessions. To rebuild explicitly, run `python -m bookwise.train --force`.

The remaining commands assume the virtual environment is active. In PowerShell you can substitute `.\.venv\Scripts\python.exe` for `python` throughout.

## Recommendation model

![Architecture showing edition resolution, reader and metadata indexes, ranking, Streamlit and the separate evaluation path](docs/architecture.svg)

The unit of recommendation is a **work**. Bookwise normalizes ISBNs, repairs shifted fields, and groups editions using normalized titles, authors, known format labels and a small set of alternate titles. It keeps distinct authors separate. The model uses the representative edition’s metadata. The interface shows the selected edition’s publisher and year. A missing year stays unknown. Each reader contributes one averaged explicit score per work.

| Method | Evidence and ordering |
| --- | --- |
| Popularity | Count of readers with an explicit score, then mean score, then catalog order. |
| Collaborative | Exact item KNN over sparse reader vectors. Likes are scores of at least 7/10. Keep readers with at least two likes, then works liked by at least three such readers. Multiply cosine similarity by `overlap / (overlap + 5)` to discount small overlaps. |
| Content | Title TF-IDF cosine contributes 0.45, exact normalized author contributes 0.50 and publisher adds 0.05 only when a title or author signal exists. Missing fields do not match. |
| Hybrid | Combine 80% collaborative score and 20% metadata score. Scale the metadata term by `0.2 + 0.8 × n / (n + 5)`, where `n` is the candidate’s explicit reader count. This reduces the influence of weakly supported metadata matches while retaining a floor for new works. |

The weights are fixed design choices. They favor observed co-reading and prevent a common publisher alone from creating a match. No user profile is built. Scores rank candidates within one method and are not probabilities.

If a seed has no collaborative neighbors, hybrid uses the full content score. All methods skip the selected work and repeated work IDs. Only positive matches are ranked, with ties resolved by reader count and catalog order. Popularity fills unoccupied slots with a clearly labeled pick and no similarity score. A search with no matches invites a different query.

## Ranking results

The experiment uses **4,688 eligible held-out readers** and the full 237,423-work metadata catalog. Figures below are fractions, rounded to five decimals.

| Method | Precision@10 | Recall@10 | NDCG@10 | Catalog coverage | Distinct works shown |
| --- | ---: | ---: | ---: | ---: | ---: |
| Popularity | 0.01139 | 0.01827 | 0.01767 | 0.00005 | 11 |
| Collaborative | 0.01310 | 0.02585 | 0.02654 | 0.03383 | 8,031 |
| Content | 0.01802 | 0.04120 | 0.03649 | **0.11287** | **26,798** |
| Hybrid | **0.02054** | **0.04461** | **0.04471** | 0.10122 | 24,033 |

![Four comparison panels showing the measured ranking metrics and catalog coverage](docs/evaluation.svg)

Hybrid returned the most known likes near the top on this split. Content reached the widest range of books. Hybrid precision corresponds to about **0.21 known likes per list of ten**. Other books in a list may be relevant even if a reader never rated them.

### Reproduce the experiment

```bash
python -m bookwise.evaluate
```

1. Resolve editions and aggregate only within reader/work pairs. Randomly hold out one fifth of readers with NumPy seed 2026. Fit on 54,472 readers and 309,290 pairs. All 73,077 pairs from the other 13,618 readers stay out of both the collaborative index and popularity statistics.
2. Use the static metadata catalog for TF-IDF. No interaction thresholds are applied to the candidate catalog. For each test reader with at least two likes, choose one liked seed with a second random generator seeded at 2027. The remaining likes are the binary relevant set.
3. Rank all eligible works except the seed. Evaluate the same four serving policies, including popularity fill. There are 3,842 distinct seeds. Of all queries, 1,922 lack collaborative neighbors. The [machine-readable report](docs/evaluation.json) includes fill counts for each method.
4. Average metrics equally across eligible readers. Precision divides hits by ten. Recall divides hits by the number of relevant works. NDCG uses binary gains, logarithmic rank discounts and the ideal top ten for that reader. Coverage divides unique returned works by the entire catalog size.

The evaluation runs independently of the serving cache. It regenerates the JSON and SVG. If the data or ranking code changes, rerun it and refresh the table above.

### Interpretation and limits

- This historical snapshot has no interaction timestamps. A reader-disjoint split measures retrieval from one known like, without estimating future reading order or establishing statistical significance.
- Unobserved items count as misses. Many titles have little rating evidence. The popularity fallback contributes to measured performance, especially for collaborative filtering.
- Edition resolution is heuristic. Translations, bundles, inconsistent author credits and abbreviated titles can remain separate or be grouped incorrectly.
- Title TF-IDF uses English stop words. The export spans several languages and has no consistent genres or synopses. A shared title word can be superficial.

## Data and attribution

The repository contains the following [Book-Crossing](https://grouplens.org/datasets/book-crossing/) CSV export.

| File | Rows | Role |
| --- | ---: | --- |
| `Dataset/Books.csv` | 271,360 | ISBN, title, author, publication details and image URLs |
| `Dataset/Ratings.csv` | 1,149,780 | 433,671 explicit scores and 716,109 implicit zeros |
| `Dataset/Users.csv` | 278,858 | Demographics for the exploratory notebook only |

After discarding implicit zeros, invalid or unmatched records and aggregating editions, the serving index has **382,367 reader/work scores**. It includes 132,027 works with explicit scores and 17,471 works with collaborative vectors. All catalog works remain searchable.

Cai-Nicolas Ziegler collected the data in August–September 2004 with permission from the Book-Crossing community. The [Möbius CSV listing](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset) labels its export CC0. The [research-use notice](https://cran.r-project.org/web/packages/recommenderlabBX/index.html) asks for acknowledgment. Keep the citation with research use and check applicable rights before redistributing the data or using it commercially.

> Cai-Nicolas Ziegler, Sean M. McNee, Joseph A. Konstan and Georg Lausen. [Improving Recommendation Lists Through Topic Diversification](https://doi.org/10.1145/1060745.1060754). WWW 2005, Chiba, Japan.

Cover artwork belongs to its respective rights holders. Bookwise requests it directly from Amazon when the cover enters view. The repository contains screenshots of the interface and no standalone cover collection. Local Lora and DM Sans fonts include their SIL Open Font License notices. The outlined wordmark uses Cormorant Garamond.

## Edition covers and URL checks

The front of each 3D book uses the catalog image for its ISBN. CSS supplies the binding, page edges, depth and shadow. The reader can change editions without changing the recommended work or its aggregate ratings.

| View | First choice | Other sizes for the same ISBN |
| --- | --- | --- |
| Bookshelf and selected book | `Image-URL-L` | Medium, then small |
| Matches and popular books | `Image-URL-M` | Large, then small |

The small thumbnail comes from `Image-URL-S`. Links use HTTPS and retain the path recorded in the CSV. Bookwise tries `images.amazon.com` and the same path on `m.media-amazon.com`. It can try a previously verified host first. A failed request or a tiny placeholder triggers a retry. If every size fails, the book displays **Cover unavailable**. Search and ranking work offline.

### Run the [cover audit notebook](Notebook/Cover-URL-Audit.ipynb)

1. From the project root, run `python -m pip install jupyterlab` in the project environment, then `python -m jupyterlab Notebook/Cover-URL-Audit.ipynb`.
2. Run the inventory cells. They validate every ISBN, host and size and write `edition-links.csv`, `inventory.json` and `mapping-exceptions.csv` in `.artifacts/cover-audit/`. The [catalog inventory](docs/cover-inventory.json) covers 271,360 rows and 814,080 URL fields. Three shifted rows and three malformed ISBN suffixes are repaired in memory.
3. Choose the live check budget. The default checks up to 12 additional URLs. Set `LIMIT = 0` for offline use or `LIMIT = None` to process all remaining links. To check only thumbnails, set `SIZES_TO_CHECK = ("S",)`. A full run may take days and use significant bandwidth. Respect the host’s request limits.
4. Rerun the live cell to resume. It records HTTP results and decoded image dimensions in `checks.csv`, including tiny placeholder responses. Use `RETRY_FAILED = True` to revisit unsuccessful links. Review `by-isbn.csv` for checked and unchecked sizes. Restart Streamlit to pick up successful checks. There is no need to retrain.

URL format checks cannot establish live availability. In a separate [gallery sample](docs/cover-sample.csv), 45 of 66 edition and size pairs returned usable images, 4 returned tiny placeholders and 17 timed out. The sample targets the featured shelf, example recommendations and popular titles. It cannot estimate availability across the catalog.

## Repository map

| Path | Purpose |
| --- | --- |
| `app.py`, `bookwise/ui.py`, `.streamlit/` | Streamlit entry point, session controls, pages and theme |
| `bookwise/config.py`, `bookwise/data.py` | Paths, model parameters, CSV validation and edition resolution |
| `bookwise/covers.py`, `bookwise/cover_audit.py`, `assets/covers.js` | ISBN links, live checks and browser retries |
| `bookwise/features.py`, `bookwise/engine.py` | Sparse cosine retrieval, TF-IDF, search, ranking and explanations |
| `bookwise/train.py`, `bookwise/artifacts.py` | Command-line training and an atomic, fingerprinted Parquet/NPZ cache |
| `bookwise/evaluate.py`, `docs/` | Evaluation, diagrams, results and screenshots |
| `assets/` | Logos, favicon, social preview, artwork, typography and styles |
| `Notebook/`, `Dataset/` | Exploratory KNN analysis, cover audit and original CSVs |
| `tests/`, `.github/workflows/` | Automated tests and continuous integration |

The runtime uses Streamlit, pandas, NumPy, SciPy, scikit-learn, PyArrow and Pillow. The URL audit uses Requests and Pillow. The [exploratory notebook](Notebook/Final%20Project%20%28Book%20Recommendation%29.ipynb) also uses Jupyter, Matplotlib and Seaborn. Its title-level overlap examples are in-sample diagnostics. Launch it from the project root with `python -m pip install jupyterlab matplotlib seaborn` followed by `python -m jupyterlab Notebook`.

## Tests and deployment

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

For [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), use **Create app** and select the GitHub repository `Nourelden-Elhakiem/Personalized-Book-Recommendation-Engine` after the desired revision is on GitHub. Choose the branch containing this code, set the entry point to `app.py` and select Python 3.12 under **Advanced settings**. Keep `requirements.txt`, `Dataset/`, `assets/`, `docs/` and `.streamlit/config.toml` in the repository. No secrets or prebuilt index are needed. Select **Deploy** and check the first catalog load in the logs.

For an existing deployment, confirm its linked repository, branch and entry point before publishing. Cloud restarts may rebuild the local index.

---

**Nourelden Hany Elhakiem** · [GitHub](https://github.com/Nourelden-Elhakiem)
