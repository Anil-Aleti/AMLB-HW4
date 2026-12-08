# Design: Who Should Be in the Room

Anil Aleti — U20240150

## Evidence and cutoffs

I combine implicit ownership patterns with company descriptions. For the final model, I use the December 2025 reporting quarter: all 200 investors' reports were public by 2 March 2026. A reported position is one; an absent position in a filed report is zero. This is implicit non-ownership, not proof of dislike. I do not use dollar values, shares, or the supplied December manager aggregates as features.

`external.parquet` contains one record per company: literal SEC filing passages, publication date, cutoff, accession, URL, document hash, excerpt hash, and frozen text embeddings. The 100 established companies use annual reports filed by 30 June 2025, allowing historical validation without future text. The 97 IPO companies use strictly pre-listing prospectuses. Exhibit-only amendments and misleading filing-fee primary-document links were replaced with complete eligible prospectuses; excerpts were audited. No current company attributes from the submissions index enter the model. The index only locates historical filings. Requests used the required personal User-Agent and serial spacing of at least 0.22 seconds.

I ran `sentence-transformers/all-MiniLM-L6-v2` locally at revision `7dbbc90392e2f80f3d3c277d6e90027e55de9125`. Up to ten evenly spaced 220-token chunks represent each excerpt. I average their normalized 384-dimensional outputs and normalize again. The model receives actual filing text, never a company-knowledge question. Source URLs and dates are recorded individually in the parquet file.

## Construction and objectives

Let Y be the investor-by-training-stock binary ownership matrix, with row counts n_i and column counts m_s. Form

`T_is = Y_is / (max(n_i,1)^0.5 * max(m_s,1)^0.3)`.

This reduces dominance by broad portfolios and widely held stocks. A rank-13 SVD minimizes `||T - A V^T||_F^2`; split the singular values' square roots between investor factors A and stock factors V.

Center the text embeddings using training stocks only, then normalize each centered row x_s. With v_bar the training-stock factor mean, fit

`min_B ||X_train B - (V - v_bar)||_F^2 + ||B||_F^2`.

Thus `f_s = x_s B + v_bar` supplies factors for every company. A known stock receives `(f_s + v_s)/2`; a cold-start listing receives f_s. No held-out company participates in fitting the centering, SVD, or ridge map.

The fourteenth coordinate captures IPO participation. Its investor value is the standardized `log(1 + prior IPO holdings count)`, multiplied by the median across training stocks of the standard deviation of `A V^T` across investors. The stock coordinate is one for either IPO cohort and zero for established stocks. Before IPO ownership is observable, the historical fallback is standardized negative log-established-stock breadth. A manager without the current public reporting quarter receives the observed cohort's mean factors and neutral activity, rather than negative labels.

Two orthogonal padding coordinates make all investor vectors share one radius and all stock vectors another. Their cross-products vanish, so cosine is exactly the constructed 14-dimensional dot product divided by one common positive constant. This preserves activity and preference scores without company-dependent normalization changing rankings. The stock radius uses a training-only operator-norm bound, not future IPO features. Thirteen preference factors, one activity factor, and two padding coordinates produce exactly 16 dimensions. Compression sacrifices finer preferences and rare company distinctions.

## Experiments and limitations

I compared 171 predefined settings spanning ridge strength, collaborative blending, portfolio/popularity scaling, activity strength, and a content-profile baseline. Selection maximized the equal-weight mean of the three tasks across these windows:

| Decision date | Outcome quarter | Eligible IPOs | Test 1 | Test 2 | Test 3 proxy |
|---|---|---:|---:|---:|---:|
| 2025-06-30 | 2025-09-30 | 16 | 0.592 | 0.679 | 0.623 |
| 2025-09-30 | 2025-12-31 | 6 | 0.663 | 0.814 | 0.604 |
| 2025-11-18 | 2025-12-31 | 4 | 0.882 | 0.826 | 0.631 |

The separable breadth-plus-popularity baseline scored 0.500 on Test 2 throughout; its Test 3 scores were 0.568, 0.533, and 0.571. Training uses only reports already public at each decision date; IPOs without a reporting opportunity are excluded from training. Test 3 follows eligibility and popularity-group rules, but lacks corporate-action exclusions; the last window has a shorter horizon. Windows overlap, IPO samples are small, and tuning makes these development estimates optimistic. They are not hidden-test scores.

Reproduction uses only supplied files and the single external parquet, deterministic float64 decompositions, fixed seeds, and one numerical-computation thread. No model weights or network access are required. The audit checks source cutoffs, format, word limits, future-information invariance, and independent offline reconstruction.
