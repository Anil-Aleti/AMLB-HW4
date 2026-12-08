"""Historical, date-aware analogues of the three hidden tests.

No 2026 holdings or outcomes are collected. Three folds simulate decisions on
June 30, September 30 and November 18, using only filings public by then. Target
IPOs are held out from collaborative training and use the training-only map.
Corporate-action exclusions are unavailable: Test 3 is explicitly a proxy.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

import make_vectors as mv

ROOT = Path(__file__).resolve().parent
FOLDS = [('2025-06-30', '2025-09-30', '2025-07-01', '2025-09-30'),
         ('2025-09-30', '2025-12-31', '2025-10-01', '2025-12-31'),
         ('2025-11-18', '2025-12-31', '2025-11-19', '2025-12-31')]


def auc(labels, scores):
    labels = np.asarray(labels, dtype=bool)
    n1, n0 = labels.sum(), (~labels).sum()
    if not n1 or not n0:
        return np.nan
    ranks = rankdata(scores, method='average')
    return float((ranks[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fold_data(inputs, cutoff, target_quarter, ipo_start, ipo_end):
    companies, managers, holdings, filings, *_ = inputs
    y, warm, observed, latest = mv.snapshot(companies, managers, holdings, filings, cutoff)
    midx = {m: i for i, m in enumerate(managers.manager_id)}
    sidx = {s: j for j, s in enumerate(companies.stock_id)}
    outcomes = np.zeros_like(y, dtype=bool)
    for r in holdings.loc[holdings.quarter_end.eq(target_quarter)].itertuples():
        outcomes[midx[r.manager_id], sidx[r.stock_id]] = True
    filed_ids = set(filings.loc[filings.quarter_end.eq(target_quarter), 'manager_id'])
    filed = np.array([m in filed_ids for m in managers.manager_id])
    ipos = np.flatnonzero(companies.listing_date.between(ipo_start, ipo_end))
    scored = [s for s in ipos if outcomes[filed, s].sum() >= 3]
    # Outcomes determine the explicitly prescribed >=3-new-holder EVALUATION
    # eligibility. Split those remaining stocks by baseline popularity, as in
    # Test 3. Neither eligibility nor these groups enter model fitting/features.
    popularity = y.sum(0)
    additions = outcomes & ~y.astype(bool) & observed[:, None]
    candidates = warm & (additions[filed].sum(0) >= 3)
    thresholds = np.quantile(popularity[candidates], [0.25, 0.5, 0.75])
    groups = np.searchsorted(thresholds, popularity, side='right')
    return dict(y=y, outcomes=outcomes, filed=filed, scored=scored,
                candidates=candidates, groups=groups, observed=observed)


def metrics(score, fold):
    target, filed = fold['outcomes'], fold['filed']
    t1 = [auc(target[filed, s], score[filed, s]) for s in fold['scored']]
    t2 = []
    for a, b in itertools.combinations(fold['scored'], 2):
        only_a = filed & target[:, a] & ~target[:, b]
        only_b = filed & target[:, b] & ~target[:, a]
        if not only_a.any() or not only_b.any():
            continue
        margins = (score[only_a, a] - score[only_a, b])[:, None] + (score[only_b, b] - score[only_b, a])[None, :]
        # Dot-product identities can leave round-off on mathematical ties.
        ties = np.abs(margins) <= 1e-12
        t2.append(float(((margins > 1e-12).astype(float) + 0.5 * ties).mean()))
    t3 = []
    for i in np.flatnonzero(filed & fold['observed']):
        per_group = []
        for group in range(4):
            candidates = fold['candidates'] & ~fold['y'][i].astype(bool) & (fold['groups'] == group)
            if candidates.sum() < 3:
                continue
            value = auc(target[i, candidates], score[i, candidates])
            if np.isfinite(value):
                per_group.append(value)
        if per_group:
            t3.append(float(np.mean(per_group)))
    return dict(test1=float(np.mean(t1)), test2=float(np.mean(t2)), test3=float(np.mean(t3)),
                ipo_count=len(t1), ipo_pair_count=len(t2), test3_managers=len(t3))


def main():
    inputs = mv.load_inputs()
    folds = [fold_data(inputs, *fold) for fold in FOLDS]
    configs = []
    for ridge, residual, row_power, column_power, activity in itertools.product([0.1, 1.0, 10.0], [0.0, 0.5, 1.0], [0.0, 0.5, 1.0], [0.0, 0.3], [0.0, 0.5, 1.0]):
        configs.append(dict(method='svd_ridge', ridge=ridge, residual=residual, history=0.0,
                            row_power=row_power, column_power=column_power, content_power=1.0, rank=14, activity=activity))
    for column_power, content_power in itertools.product([0.0, 0.5, 1.0], [0.1, 0.5, 1.0]):
        configs.append(dict(method='profile', ridge=1.0, residual=0.0, history=0.0,
                            row_power=0.0, column_power=column_power, content_power=content_power, rank=14, activity=0.0))
    rows = []
    for index, config in enumerate(configs):
        row = dict(config)
        values = []
        for k, (spec, fold) in enumerate(zip(FOLDS, folds), 1):
            p, q = mv.build_vectors(inputs, cutoff=spec[0], config=config)
            result = metrics(p @ q.T, fold)
            for key, value in result.items():
                row[f'fold{k}_{key}'] = value
            values.extend(result[key] for key in ['test1', 'test2', 'test3'])
        row['mean'] = float(np.mean(values))
        rows.append(row)
        if (index + 1) % 12 == 0:
            print(f'Evaluated {index + 1}/{len(configs)} configurations', flush=True)
    results = pd.DataFrame(rows).sort_values('mean', ascending=False)
    (ROOT / '.cache').mkdir(exist_ok=True)
    results.to_csv(ROOT / '.cache/validation_results.csv', index=False)
    best = results.iloc[0]
    print(results.head(12).to_string(index=False), flush=True)
    print('\nBEST CONFIG:', {key: best[key] for key in mv.CONFIG}, flush=True)
    for k, fold in enumerate(folds, 1):
        # Separable baseline: investor breadth + stock popularity. Test 2 is
        # exactly 0.5 because the manager and stock terms cancel in every swap.
        y = fold['y']
        baseline = y.sum(1)[:, None] + y.sum(0)[None, :]
        print(f'Fold {k} separable baseline:', metrics(baseline, fold), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
