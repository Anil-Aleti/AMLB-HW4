# AMLB HW4: Who Should Be in the Room

Anil Aleti - U20240150

I used the holdings data and company filings to build 16-dimensional vectors for
197 stocks and 200 investors. I rank each investor-stock pair using cosine
similarity. The main problem was handling IPOs with no holdings history. For
these companies, the stock vector comes from the filing text.

The method and results are in [design.md](design.md). The six answers are in
[answers.md](answers.md).

## Running the code

I used Python 3.13. Put the four supplied CSVs in a folder called `data`:

```text
data/
  companies.csv
  manager_info.csv
  holdings.csv
  filings.csv
```

The data is available in the
[assignment repository](https://github.com/nikhilgeorge2/PlakshaAMLB-Monsoon2026/tree/03da750800523367e1c75657031b6cec05b43541/homework/hw4).

In PowerShell, run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe make_vectors.py
.\.venv\Scripts\python.exe check_tables.py stocks.csv managers.csv
```

On Linux or macOS, the Python path is `.venv/bin/python`.
Once the packages are installed, the code runs offline. `external.parquet` already
contains the text features, so there is no need to download model weights.
To save another copy of the vectors, run `make_vectors.py --output-dir PATH`.

## Files

- `make_vectors.py` builds the vectors.
- `external.parquet` stores the filing passages, source details, and text features.
- `stocks.csv` and `managers.csv` contain the final vectors.
- `design.md` explains the method and experiments.
- `answers.md` contains the written answers.
- `requirements.txt` lists the packages needed to run the code.
- `check_tables.py` is the format checker supplied with the assignment.

I used `sentence-transformers/all-MiniLM-L6-v2` locally at revision
`7dbbc90392e2f80f3d3c277d6e90027e55de9125` for the text features. The average
historical development score was 0.701. The validation samples were small and
overlapped, and the new-holdings test did not exclude corporate actions. These
limits are discussed in `design.md`.
