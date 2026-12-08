# HW4: Who Should Be in the Room

**Anil Aleti · U20240150 · Individual submission**

The submitted stock and manager vectors share a 16-dimensional space. Every
investor–stock score is the cosine of the corresponding two rows. No separate
model, bias, filtering rule, or reranker is used at evaluation time.

## Reproduce the tables offline

Tested with Python 3.13. Install dependencies before disconnecting the network:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Place the four instructor-supplied files in `data/`:
`companies.csv`, `manager_info.csv`, `holdings.csv`, and `filings.csv`.
They are deliberately not duplicated in this repository. If needed,
`python bootstrap_data.py` downloads unmodified copies from instructor commit
`03da750800523367e1c75657031b6cec05b43541`; this optional setup command needs
network access. It refuses to replace a differing existing file.

With those files and the committed `external.parquet` available, these commands
run without network access or pretrained model weights:

```powershell
.\.venv\Scripts\python.exe make_vectors.py
.\.venv\Scripts\python.exe check_tables.py stocks.csv managers.csv
.\.venv\Scripts\python.exe verify_submission.py
```

On Linux/macOS use `.venv/bin/python` instead of the Windows interpreter path.
`make_vectors.py --output-dir PATH` writes a reproduction without replacing the
submitted tables. Reproduction is required to differ by at most `1e-5` per number.

## Files and provenance

- `stocks.csv`, `managers.csv`: the actual scored tables.
- `design.md`, `answers.md`: the written submission.
- `make_vectors.py`: deterministic, offline construction from supplied inputs
  and the one permitted external data file.
- `external.parquet`: literal dated filing excerpts, source URLs, publication
  dates, accession numbers, hashes, exact model revision, and frozen embeddings.
- `validate.py`: temporal analogues of all three evaluation tasks. Validation
  results are described in `design.md`; temporary results stay under `.cache/`.
- `verify_submission.py`: format, provenance, word-count and offline-reproduction
  audit. Before GitHub publication, `--allow-pending-github` permits only the two
  temporarily unfinished repository-identification lines.
- `check_tables.py`: the instructor's unmodified format checker.

Source assignment: [instructor repository](https://github.com/nikhilgeorge2/PlakshaAMLB-Monsoon2026/tree/main/homework/hw4).

## Optional external-data acquisition

Acquisition is separate from offline reproduction and is included for auditing.
It requires internet access and the heavier optional dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-acquisition.txt
$env:SEC_USER_AGENT = 'Your actual name your-actual-email@example.org'
.\.venv\Scripts\python.exe acquire_external.py
.\.venv\Scripts\python.exe embed_external.py
```

Use your own real contact details. SEC requests are serial and spaced at least
0.22 seconds apart. Contact details are read from the environment and are not
written into the submitted data or code. The model is
`sentence-transformers/all-MiniLM-L6-v2`, revision
`7dbbc90392e2f80f3d3c277d6e90027e55de9125`, run locally on CPU. Its input is
actual filing text, never a request for facts about a named company.

Only archived filings dated by the applicable cutoff provide company features.
Today's SEC submissions index is used to locate historic documents; current
company attributes from that index are not features. Full downloads, model
weights, supplied CSVs, environments, and temporary artifacts are ignored by Git.

## Moodle upload

Upload `stocks.csv`, `managers.csv`, `design.md`, and `answers.md`.
The first two lines of `answers.md` identify the GitHub repository and the
reproducible code commit that was pushed before those headers were written.
A later answers-only commit may therefore be at the tip of `main`. The generator,
tables and `external.parquet` are present at the referenced code commit.
