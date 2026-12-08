"""Run the exact approved MiniLM revision LOCALLY on sourced filing passages.

No question about a named company is sent to a model. The input consists solely
of literal, dated SEC filing excerpts. Store source text, dates, hashes and frozen
outputs together in the single external.parquet allowed by the assignment.
"""
from pathlib import Path
import os
import hashlib
import argparse

os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
REVISION = '7dbbc90392e2f80f3d3c277d6e90027e55de9125'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stock-id', action='append', help='Refresh only specified rows of an existing external.parquet.')
    args = parser.parse_args()
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    local_model = ROOT / '.cache/minilm-pinned'
    if local_model.exists():
        assert (local_model / 'PINNED_REVISION').read_text().strip() == REVISION
        model = SentenceTransformer(str(local_model), device='cpu', local_files_only=True)
    else:
        model = SentenceTransformer(MODEL, revision=REVISION, device='cpu', cache_folder=str(ROOT / '.cache/models'))
    model.eval()
    frame = pd.read_parquet(ROOT / '.cache/external_text.parquet').sort_values('stock_id').reset_index(drop=True)
    assert len(frame) == 197
    if args.stock_id:
        frame = frame.loc[frame.stock_id.isin(args.stock_id)].reset_index(drop=True)
        assert len(frame) == len(set(args.stock_id))
    chunks, owners = [], []
    tokenizer = model.tokenizer
    for i, text in enumerate(frame.text):
        tokens = tokenizer.encode(text, add_special_tokens=False, verbose=False)
        # 10 evenly spaced <=220-token chunks cover summary AND business passage.
        starts = np.unique(np.linspace(0, max(0, len(tokens) - 220), min(10, max(1, (len(tokens) + 219) // 220)), dtype=int))
        for start in starts:
            chunks.append(tokenizer.decode(tokens[start:start + 220], skip_special_tokens=True))
            owners.append(i)
    encoded = model.encode(chunks, batch_size=32, normalize_embeddings=True,
                           show_progress_bar=True, convert_to_numpy=True)
    vectors = np.zeros((len(frame), 384), dtype=np.float64)
    counts = np.zeros(len(frame))
    for owner, vector in zip(owners, encoded):
        vectors[owner] += vector
        counts[owner] += 1
    vectors /= counts[:, None]
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    frame['embedding'] = list(vectors)
    frame['model_repo'] = MODEL
    frame['model_revision'] = REVISION
    frame['embedding_chunks'] = counts.astype(int)
    frame['text_sha256'] = [hashlib.sha256(text.encode('utf-8')).hexdigest() for text in frame.text]
    if args.stock_id:
        previous = pd.read_parquet(ROOT / 'external.parquet')
        frame = pd.concat([previous.loc[~previous.stock_id.isin(args.stock_id)], frame], ignore_index=True).sort_values('stock_id').reset_index(drop=True)
    assert len(frame) == 197
    frame.to_parquet(ROOT / 'external.parquet', index=False, compression='zstd')
    print('external.parquet:', len(frame), 'rows,', (ROOT / 'external.parquet').stat().st_size, 'bytes')


if __name__ == '__main__':
    main()
