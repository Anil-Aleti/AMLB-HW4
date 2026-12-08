"""Obtain the instructor's UNMODIFIED supplied files at a pinned commit.

This optional setup step uses the network. make_vectors.py itself is offline.
The supplied CSVs are not committed to the student's repository.
"""
import hashlib
from pathlib import Path
import urllib.request

COMMIT = '03da750800523367e1c75657031b6cec05b43541'
BASE = f'https://raw.githubusercontent.com/nikhilgeorge2/PlakshaAMLB-Monsoon2026/{COMMIT}/homework/hw4/'
ROOT = Path(__file__).resolve().parent
HASHES = {
    'companies.csv': '49f58f610fb36b6307a1b5fd35171b8b5674e98f3a1a6f8f7929e643fc7b6818',
    'filings.csv': '26ada0b6760c3605faa6455a4219dd4afac0493b5b66ab253885eb1f3f6958ba',
    'holdings.csv': '846cd722cf3aba0f009bb561235c0660e0f08ce869552f3b1eafc70dd5a7ba9f',
    'manager_info.csv': 'a600493555d33d80369ad94964b2c744f3d60cde1522628057db2040fc7d2a9f',
}


def main():
    for name in ['companies.csv', 'manager_info.csv', 'holdings.csv', 'filings.csv']:
        target = ROOT / 'data' / name
        target.parent.mkdir(exist_ok=True)
        content = urllib.request.urlopen(BASE + 'data/' + name, timeout=60).read()
        assert hashlib.sha256(content).hexdigest() == HASHES[name], 'Unexpected source content'
        if target.exists() and target.read_bytes() != content:
            raise RuntimeError(f'{target} differs from the pinned instructor file; refusing to overwrite.')
        target.write_bytes(content)
        print(name, hashlib.sha256(content).hexdigest())


if __name__ == '__main__':
    main()
