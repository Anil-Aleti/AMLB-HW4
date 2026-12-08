"""Re-extract the dated downloaded documents without making network requests."""
import hashlib
import argparse
from pathlib import Path

import pandas as pd

from acquire_external import extract_text, excerpts

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stock-id', action='append')
    args = parser.parse_args()
    path = ROOT / '.cache/external_text.parquet'
    frame = pd.read_parquet(path)
    companies = pd.read_csv(ROOT / 'data/companies.csv').set_index('stock_id')
    for index, row in frame.iterrows():
        if args.stock_id and row.stock_id not in args.stock_id:
            continue
        raw_path = ROOT / '.cache/sec' / (hashlib.sha256(row.source_url.encode()).hexdigest() + '.bin')
        raw = raw_path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == row.source_sha256
        full = extract_text(raw)
        text, extraction = excerpts(full, companies.loc[row.stock_id, 'status'] == 'established', row.stock_id)
        frame.at[index, 'text'] = text
        frame.at[index, 'extraction'] = extraction
        frame.at[index, 'full_text_chars'] = len(full)
        print(row.stock_id, extraction, ascii(text[:180]), flush=True)
    frame.to_parquet(path, index=False)


if __name__ == '__main__':
    main()
