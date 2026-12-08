"""Audit format, provenance, word limits and actual offline reproducibility.

Use --allow-pending-github only before the user supplies a repository. Final
submission checks require a real repository URL and a 40-character commit hash.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from bootstrap_data import HASHES
import make_vectors as mv

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--allow-pending-github', action='store_true')
    args = parser.parse_args()
    for name, expected in HASHES.items():
        assert hashlib.sha256((ROOT / 'data' / name).read_bytes()).hexdigest() == expected, f'Modified supplied file: {name}'
    subprocess.run([sys.executable, str(ROOT / 'check_tables.py'), str(ROOT / 'stocks.csv'), str(ROOT / 'managers.csv')], check=True, cwd=ROOT)
    design = (ROOT / 'design.md').read_text(encoding='utf-8')
    words = len(design.split())
    assert words <= 800, f'design.md: {words} words'
    print(f'design.md: {words}/800 words')
    answers = (ROOT / 'answers.md').read_text(encoding='utf-8')
    lines = answers.splitlines()
    assert lines[0].startswith('GitHub: ') and lines[1].startswith('Commit: ')
    if not args.allow_pending_github:
        assert re.fullmatch(r'GitHub: https://github\.com/[^/\s]+/[^\s]+', lines[0])
        assert re.fullmatch(r'Commit: [0-9a-f]{40}', lines[1])
    sections = re.split(r'(?m)^## [1-6]\. .+$', answers)[1:]
    assert len(sections) == 6
    for i, section in enumerate(sections, 1):
        count = len(section.split())
        assert 0 < count <= 100, f'Answer {i}: {count} words'
        print(f'Answer {i}: {count}/100 words')
    external = pd.read_parquet(ROOT / 'external.parquet')
    assert (ROOT / 'external.parquet').stat().st_size < 100_000_000
    assert len(external) == 197 and external.stock_id.is_unique
    assert external.text.str.len().min() >= 300
    assert external.source_url.str.startswith('https://www.sec.gov/Archives/').all()
    assert external.model_revision.eq('7dbbc90392e2f80f3d3c277d6e90027e55de9125').all()
    assert all(hashlib.sha256(text.encode('utf-8')).hexdigest() == expected for text, expected in zip(external.text, external.text_sha256))
    assert not any('@' in str(column) for column in external.columns)
    # Leakage audit: future company features may change those companies' own
    # vectors, but must not alter fitted investor vectors or any training stock.
    with threadpool_limits(limits=1):
        inputs = mv.load_inputs()
        cutoff = '2025-06-30'
        p_before, q_before = mv.build_vectors(inputs, cutoff=cutoff)
        warm = mv.snapshot(*inputs[:4], cutoff)[1]
        changed = list(inputs)
        changed[-1] = inputs[-1].copy()
        changed[-1][~warm] = np.roll(changed[-1][~warm], 37, axis=1)
        p_after, q_after = mv.build_vectors(tuple(changed), cutoff=cutoff)
        assert np.allclose(p_before, p_after, atol=1e-12, rtol=0)
        assert np.allclose(q_before[warm], q_after[warm], atol=1e-12, rtol=0)
        changed = list(inputs)
        changed[2] = inputs[2].loc[inputs[2].filing_date <= cutoff].copy()
        changed[3] = inputs[3].loc[inputs[3].filing_date <= cutoff].copy()
        p_after, q_after = mv.build_vectors(tuple(changed), cutoff=cutoff)
        assert np.allclose(p_before, p_after, atol=1e-12, rtol=0)
        assert np.allclose(q_before, q_after, atol=1e-12, rtol=0)
    print('Leakage audit: future filings and future company features cannot change fitted historical vectors.')
    for filename in ['stocks.csv', 'managers.csv']:
        frame = pd.read_csv(ROOT / filename)
        vectors = frame.iloc[:, 1:].to_numpy()
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-10)
        print(filename, 'SHA256:', hashlib.sha256((ROOT / filename).read_bytes()).hexdigest())
    # A new interpreter with all attempted network connections disabled executes
    # the real generator, rather than merely inspecting it for networking code.
    output = ROOT / '.cache/offline-reproduction'
    code = """import socket, runpy, sys
def offline(*args, **kwargs):
    raise RuntimeError('Network access attempted during offline reproduction')
socket.create_connection = offline
socket.socket.connect = offline
sys.argv = ['make_vectors.py', '--output-dir', sys.argv[1]]
runpy.run_path('make_vectors.py', run_name='__main__')
"""
    subprocess.run([sys.executable, '-c', code, str(output)], check=True, cwd=ROOT)
    for filename in ['stocks.csv', 'managers.csv']:
        original = pd.read_csv(ROOT / filename)
        reproduced = pd.read_csv(output / filename)
        assert original.iloc[:, 0].equals(reproduced.iloc[:, 0])
        error = float(np.abs(original.iloc[:, 1:].to_numpy() - reproduced.iloc[:, 1:].to_numpy()).max())
        assert error <= 1e-5, f'{filename}: reproduction error {error}'
        print(f'{filename}: maximum offline reproduction error {error:.3g}')
    print('ALL LOCAL CHECKS PASSED' + ('; GitHub metadata pending.' if args.allow_pending_github else '.'))


if __name__ == '__main__':
    main()
