# AMLB HW4: Who Should Be in the Room

Anil Aleti - U20240150

Shared 16-dimensional embeddings for 197 stocks and 200 institutional investors,
scored using cosine similarity. The model combines weighted ownership factors,
dated company-text features, and IPO participation. The method and historical
results are described in [design.md](design.md).

## Setup

Tested with Python 3.13. Place the four supplied files in `data/`:

```text
data/
  companies.csv
  manager_info.csv
  holdings.csv
  filings.csv
```

The supplied files are available in the
[assignment repository](https://github.com/nikhilgeorge2/PlakshaAMLB-Monsoon2026/tree/03da750800523367e1c75657031b6cec05b43541/homework/hw4).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe make_vectors.py
.\.venv\Scripts\python.exe check_tables.py stocks.csv managers.csv
```

On Linux or macOS, use `.venv/bin/python` instead of the Windows interpreter path.
After dependency installation, vector generation runs offline using only the
supplied CSVs and `external.parquet`. Model weights are not needed.
Use `make_vectors.py --output-dir PATH` to write a separate reproduction.

## Files

- `make_vectors.py`: offline vector construction.
- `external.parquet`: dated SEC passages, source metadata, and frozen text features.
- `stocks.csv`, `managers.csv`: the final vectors.
- `design.md`, `answers.md`: the design, experiments, and written answers.
- `requirements.txt`: dependencies for reproduction.
- `check_tables.py`: the supplied format checker.

Text features were produced locally with `sentence-transformers/all-MiniLM-L6-v2`
at revision `7dbbc90392e2f80f3d3c277d6e90027e55de9125`. The selected model's
mean historical development score was 0.701. The small, overlapping evaluation
windows and the corporate-action limitation are discussed in `design.md`.
