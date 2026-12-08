"""Reproduce the submission offline: python make_vectors.py

Only the four supplied CSVs and external.parquet are read. The pretrained model
is not downloaded or loaded here: its dated-filing embeddings are frozen in the
single permitted external file. All decompositions are deterministic float64.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import svd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
K = 16
FINAL_CUTOFF = '2026-03-02'
# Selected using the historical experiments described in design.md.
CONFIG = dict(method='svd_ridge', ridge=1.0, residual=0.5, history=0.0,
              row_power=0.5, column_power=0.3, content_power=1.0, rank=14, activity=1.0)


def load_inputs(root=ROOT):
    companies = pd.read_csv(root / 'data/companies.csv', keep_default_na=False)
    managers = pd.read_csv(root / 'data/manager_info.csv', keep_default_na=False)
    holdings = pd.read_csv(root / 'data/holdings.csv')
    filings = pd.read_csv(root / 'data/filings.csv')
    external = pd.read_parquet(root / 'external.parquet').set_index('stock_id').loc[companies.stock_id]
    assert external.index.is_unique and len(external) == len(companies)
    assert (external.source_date <= external.cutoff).all(), 'External publication after cutoff'
    established = companies.status.eq('established').to_numpy()
    assert (external.source_date.to_numpy()[established] <= '2025-06-30').all()
    ipo = ~established
    assert (external.source_date.to_numpy()[ipo] < companies.listing_date.to_numpy()[ipo]).all()
    embedding = np.stack(external.embedding.map(np.asarray)).astype(np.float64)
    assert embedding.shape == (197, 384) and np.isfinite(embedding).all()
    return companies, managers, holdings, filings, external, embedding


def snapshot(companies, managers, holdings, filings, cutoff, history=0.0):
    """Latest *public* filing per manager; non-filers are not negative labels."""
    mi = {v: i for i, v in enumerate(managers.manager_id)}
    si = {v: i for i, v in enumerate(companies.stock_id)}
    public = filings.loc[filings.filing_date <= cutoff]
    latest = public.sort_values('quarter_end').drop_duplicates('manager_id', keep='last')
    last_quarter = latest.set_index('manager_id').quarter_end.to_dict()
    reference_quarter = max(last_quarter.values())
    # Stocks listed after the observed reporting quarter had no opportunity to
    # appear. Exclude those structural zeros from factorization and regression.
    warm = (companies.status.eq('established') | companies.listing_date.le(reference_quarter)).to_numpy()
    y = np.zeros((len(managers), len(companies)), dtype=np.float64)
    h = holdings.loc[holdings.filing_date <= cutoff]
    for r in h.itertuples():
        if r.quarter_end == last_quarter.get(r.manager_id):
            y[mi[r.manager_id], si[r.stock_id]] = 1.0
    if history:
        # A manager-quarter without a filing contributes nothing to the mean.
        numerator = np.zeros_like(y)
        denominator = np.zeros(len(managers))
        quarters = sorted(public.quarter_end.unique(), reverse=True)
        for age, quarter in enumerate(quarters):
            weight = 0.5 ** age
            for manager in public.loc[public.quarter_end.eq(quarter), 'manager_id']:
                denominator[mi[manager]] += weight
            for r in h.loc[h.quarter_end.eq(quarter)].itertuples():
                numerator[mi[r.manager_id], si[r.stock_id]] += weight
        average = numerator / np.maximum(denominator[:, None], 1e-12)
        y = (1 - history) * y + history * average
    observed = np.array([last_quarter.get(m) == reference_quarter for m in managers.manager_id])
    return y, warm, observed, last_quarter


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def equal_norm_vectors(p, q, stock_radius):
    """Embed rank-14 dot products into 16D cosine without changing any ranking.

    The manager-only and stock-only padding coordinates are orthogonal, making
    every cosine p_i.q_s / (R_manager * R_stock), a common positive scaling.
    """
    manager_radius = max(float(np.linalg.norm(p, axis=1).max()) * 1.01, 1.0)
    # The bound is fitted on training data, never on the future IPO vectors.
    stock_radius = max(float(stock_radius) * 1.01, 1.0)
    assert np.linalg.norm(q, axis=1).max() <= stock_radius + 1e-10
    manager_pad = np.sqrt(np.maximum(0, manager_radius**2 - np.square(p).sum(1)))
    stock_pad = np.sqrt(np.maximum(0, stock_radius**2 - np.square(q).sum(1)))
    p16 = np.column_stack([p, manager_pad, np.zeros(len(p))]) / manager_radius
    q16 = np.column_stack([q, np.zeros(len(q)), stock_pad]) / stock_radius
    assert p16.shape[1] == q16.shape[1] == K
    assert np.allclose(p16 @ q16.T, (p @ q.T) / (manager_radius * stock_radius), atol=1e-12)
    return p16, q16


def build_vectors(inputs, cutoff=FINAL_CUTOFF, config=None):
    c = dict(CONFIG if config is None else config)
    companies, managers, holdings, filings, external, embedding = inputs
    y, warm, observed, latest = snapshot(companies, managers, holdings, filings, cutoff, c['history'])
    train = np.flatnonzero(warm)
    # Cold-start features do not participate in fitting centering or SVD.
    x = normalize(embedding)
    mean = x[train].mean(0)
    x = normalize(x - mean)
    if c['method'] == 'profile':
        _, _, vt = svd(x[train], full_matrices=False, lapack_driver='gesvd')
        q = x @ vt[:13].T
        weights = y[:, train] / np.maximum(y[:, train].sum(0), 1.0) ** c['column_power']
        p = weights @ q[train]
        p = normalize(p)
        activity = y[:, train].mean(1)
        p[~observed] = p[observed].mean(0)
        activity[~observed] = activity[observed].mean()
        p = np.column_stack([p * c['content_power'], activity])
        q = np.column_stack([q, np.ones(len(q))])
        stock_radius = np.sqrt(2.0)
    else:
        target = y[observed][:, train].copy()
        target /= np.maximum(target.sum(1, keepdims=True), 1.0) ** c['row_power']
        target /= np.maximum(y[:, train].sum(0, keepdims=True), 1.0) ** c['column_power']
        u, s, vt = svd(target, full_matrices=False, lapack_driver='gesvd')
        # Fix each otherwise arbitrary SVD sign for stable serialized coordinates.
        for j in range(min(c['rank'], len(s))):
            pivot = np.argmax(np.abs(vt[j]))
            if vt[j, pivot] < 0:
                vt[j] *= -1
                u[:, j] *= -1
        rank = 13 if c.get('activity', 0) else c['rank']
        root_s = np.sqrt(s[:rank])
        p_observed = u[:, :rank] * root_s
        p = np.tile(p_observed.mean(0), (len(managers), 1))
        p[observed] = p_observed
        q_train = vt[:rank].T * root_s
        kernel = x[train] @ x[train].T
        # Add the empirical training-factor mean as a fixed intercept; ridge
        # learns deviations from that mean using normalized content features.
        q_mean = q_train.mean(0)
        coefficients = np.linalg.solve(kernel + c['ridge'] * np.eye(len(train)), q_train - q_mean)
        q = (x @ x[train].T) @ coefficients + q_mean
        mapping = x[train].T @ coefficients
        # ||x||<=1 implies ||x B + mean|| <= ||B||_2 + ||mean||.
        stock_radius = max(float(np.linalg.norm(mapping, ord=2) + np.linalg.norm(q_mean)),
                           float(np.linalg.norm(q_train, axis=1).max()))
        # Existing companies additionally retain observed collaborative structure.
        q[train] += c['residual'] * (q_train - q[train])
        if c.get('activity', 0):
            historical_ipos = warm & companies.status.ne('established').to_numpy()
            if historical_ipos.sum() >= 5:
                activity = np.log1p(y[:, historical_ipos].sum(1))
            else:
                # Before any IPO ownership is observable, concentration in the
                # widely-held established universe is a large-cap-style proxy.
                # Its sign and strength are selected on historical IPO outcomes.
                activity = -np.log1p(y[:, train].sum(1))
            activity = (activity - activity[observed].mean()) / max(activity[observed].std(), 1e-12)
            activity[~observed] = 0.0
            scale = float(np.median(np.std(p[observed] @ q_train.T, axis=0)))
            p = np.column_stack([p, c['activity'] * scale * activity])
            q = np.column_stack([q, companies.status.ne('established').to_numpy(dtype=float)])
            stock_radius = np.sqrt(stock_radius**2 + 1.0)
            rank = 14
        if rank < 14:
            p = np.pad(p, ((0, 0), (0, 14 - rank)))
            q = np.pad(q, ((0, 0), (0, 14 - rank)))
    return equal_norm_vectors(p, q, stock_radius)


def write_tables(inputs, p, q, directory):
    directory.mkdir(parents=True, exist_ok=True)
    for ids, vectors, filename in [(inputs[0].stock_id, q, 'stocks.csv'),
                                   (inputs[1].manager_id, p, 'managers.csv')]:
        frame = pd.DataFrame(vectors, columns=[f'd{i}' for i in range(1, K + 1)])
        frame.insert(0, ids.name, ids.to_numpy())
        frame.to_csv(directory / filename, index=False, encoding='utf-8', float_format='%.12g', lineterminator='\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, default=ROOT)
    args = parser.parse_args()
    np.random.seed(2026)
    with threadpool_limits(limits=1):
        inputs = load_inputs()
        p, q = build_vectors(inputs)
        write_tables(inputs, p, q, args.output_dir)
    print(f'Wrote {len(q)} stock and {len(p)} manager vectors ({K} dimensions), cutoff {FINAL_CUTOFF}.')


if __name__ == '__main__':
    main()
