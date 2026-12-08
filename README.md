# AMLB HW4: Who Should Be in the Room

Anil Aleti - U20240150

This project builds a shared 16-dimensional embedding space for 197 stocks and
200 institutional investors. Investor-stock pairs are ranked by cosine similarity.
The main challenge is representing new IPOs that have no holdings history.

## Approach

The model combines a rank-13 SVD of weighted ownership data with company text
features. Ridge regression maps the text features into the stock-factor space,
so a new listing can receive a vector without any observed holders. An additional
coordinate represents IPO participation, and two padding coordinates preserve
the resulting rankings when the vectors are scored using cosine similarity.

Company text comes from dated SEC annual reports and pre-IPO prospectuses.
The text encoder is `sentence-transformers/all-MiniLM-L6-v2` at revision
`7dbbc90392e2f80f3d3c277d6e90027e55de9125`. Source passages, filing dates,
URLs, hashes, and precomputed embeddings are stored in `external.parquet`.
The full construction and historical results are in [design.md](design.md).

## Data and setup

Place the four supplied CSV files in `data/`:

```text
data/
  companies.csv
  manager_info.csv
  holdings.csv
  filings.csv
```

Alternatively, `python bootstrap_data.py` downloads them from the pinned
[assignment repository](https://github.com/nikhilgeorge2/PlakshaAMLB-Monsoon2026/tree/03da750800523367e1c75657031b6cec05b43541/homework/hw4).

Tested with Python 3.13. In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On Linux or macOS, use `.venv/bin/python` in place of the Windows interpreter path.

## Generate and check the vectors

```powershell
.\.venv\Scripts\python.exe make_vectors.py
.\.venv\Scripts\python.exe check_tables.py stocks.csv managers.csv
.\.venv\Scripts\python.exe verify_submission.py
```

After installing dependencies, these commands run offline using the supplied
data and `external.parquet`. Model weights are not needed. To write the tables
to a different directory, use `make_vectors.py --output-dir PATH`.

## Validation

Run `python validate.py` to compare the model settings on historical windows
with decisions dated 30 June, 30 September, and 18 November 2025. Each window
uses only reports public by its decision date. The comparison covers IPO
investor ranking, company-specific matching, and new holdings.

The selected model had a mean development score of 0.701 across the three tasks
and windows. These are tuning results from small, overlapping samples. The
new-holdings test is a proxy because corporate-action exclusions are unavailable.
Detailed scores and limitations are recorded in `design.md`.

## Rebuild the text features

This step is optional and requires internet access:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-acquisition.txt
$env:SEC_USER_AGENT = 'Your name your-email@example.org'
.\.venv\Scripts\python.exe acquire_external.py
.\.venv\Scripts\python.exe embed_external.py
```

Use your own name and email for SEC requests. The downloader spaces requests
at least 0.22 seconds apart and selects filings by publication date. The encoder
runs locally on CPU. Downloads and model weights stay in `.cache/`.

## Files

- `stocks.csv`, `managers.csv`: the final 16-dimensional vectors.
- `make_vectors.py`: offline vector construction.
- `external.parquet`: sourced company text and frozen text features.
- `design.md`, `answers.md`: method, experiments, and written answers.
- `validate.py`: historical model comparison.
- `check_tables.py`: the supplied format checker.
- `verify_submission.py`: checks for format, word limits, source dates, future
  information entering fitted vectors, and offline reproducibility.
- `acquire_external.py`, `refine_excerpts.py`, `embed_external.py`: filing
  collection, passage extraction, and text encoding.
