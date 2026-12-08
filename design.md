# HW4 design

Anil Aleti - U20240150

## Data

I used the December 2025 holdings for the final fit. All 200 reports were public by 2 March 2026. I marked a reported holding as 1 and a missing position in a filed report as 0. A zero only tells me that no position was reported; it does not tell me why. I used ownership rather than dollar values or share counts, since the tests ask whether an investor holds a stock.

Holdings cannot describe an IPO that has not traded yet, so I also used SEC filings. For the 100 established stocks, I chose annual reports filed by 30 June 2025. This kept their text usable in the earlier validation windows. For IPOs, I used prospectuses published before the listing date. Some amendments contained only exhibits, and some index entries pointed to filing-fee documents. I checked these and used complete eligible prospectuses instead.

`external.parquet` stores the passages, URLs, dates, cutoffs, accession numbers, document and passage hashes, and text features. I used the current SEC index to locate older filings, not as a source of current company features. Requests included my name and email and were spaced at least 0.22 seconds apart.

I ran `sentence-transformers/all-MiniLM-L6-v2` locally at revision `7dbbc90392e2f80f3d3c277d6e90027e55de9125`. For each passage, I took up to ten evenly spaced chunks of 220 tokens. I averaged their normalized 384-dimensional vectors and normalized the average. The input was the actual filing text.

## Building the vectors

I started with an investor-by-stock ownership matrix Y. Let n_i be an investor's number of holdings and m_s be a stock's number of holders. I used

`T_is = Y_is / (max(n_i,1)^0.5 * max(m_s,1)^0.3)`.

This reduces the influence of investors with many holdings and stocks that almost everyone owns. A rank-13 SVD minimizes `||T - A V^T||_F^2`. I split the square roots of the singular values between investor factors A and stock factors V.

I centered the text vectors using training companies only, then normalized each row x_s. With v_bar equal to the mean training-stock factor, I fitted ridge regression:

`min_B ||X_train B - (V - v_bar)||_F^2 + ||B||_F^2`.

The text-based stock factor is `f_s = x_s B + v_bar`. For a stock with holdings data, I used `(f_s + v_s)/2`. For a new IPO, I used f_s alone. The held-out IPOs did not take part in fitting the centering, SVD, or regression.

The fourteenth coordinate accounts for IPO participation. For investors, I standardized `log(1 + number of prior IPO holdings)` and scaled it by the median, across training stocks, of the standard deviation of `A V^T` across investors. The stock coordinate is 1 for IPOs and 0 for established stocks. In early validation windows without enough prior IPOs, I used standardized negative log-holdings breadth instead. Investors missing the current public report received mean preference factors and neutral activity.

I added two more coordinates to make vector lengths equal within each side. One is used only by investors, and the other only by stocks. Their cross-products are zero, so cosine becomes the original 14-dimensional score divided by a common positive constant. The stock-length bound uses training data only. This gives 13 preference coordinates, one activity coordinate, and two padding coordinates: 16 in total. The small space can lose differences between niche companies or investor strategies.

## Checking the approach

I compared 171 settings for ridge strength, stock-factor blending, ownership scaling, and activity strength, including a content-profile baseline. I picked the highest average across the three tasks and these windows:

| Decision date | Outcome quarter | Eligible IPOs | Test 1 | Test 2 | Test 3 proxy |
|---|---|---:|---:|---:|---:|
| 2025-06-30 | 2025-09-30 | 16 | 0.592 | 0.679 | 0.623 |
| 2025-09-30 | 2025-12-31 | 6 | 0.663 | 0.814 | 0.604 |
| 2025-11-18 | 2025-12-31 | 4 | 0.882 | 0.826 | 0.631 |

A simple investor-breadth plus stock-popularity baseline scored 0.500 on Test 2 in every window. I refitted using reports public by each decision date and excluded stocks that had not listed by the training quarter. Each held-out IPO used pre-listing text.

These are development results, not hidden-test scores. The samples are small and overlap. Test 3 does not include corporate-action exclusions, and the last window has a shorter horizon. Choosing settings on these results also makes them optimistic. The final code uses fixed seeds, float64 calculations, and one computation thread. It reproduces the tables offline from the supplied data and `external.parquet`.
