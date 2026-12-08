GitHub: https://github.com/Anil-Aleti/AMLB-HW4
Commit: a1360304a2d94ee183a1dde02654e44e44b25959

# Anil Aleti — U20240150

## 1. Ranking and another statistic

AUC counts how often a positive investor outranks a negative, assigning half credit to ties. Any strictly increasing transformation preserves those comparisons. An alternative is the Brier score after calibrating cosine to holding probabilities using earlier public observations: it measures probability accuracy, including calibration, which AUC ignores. It can mislead when ownership prevalence changes or when numerous non-holders dominate the average. Moreover, calibrated ownership probabilities still measure reported positions, not the investor's underlying interest or willingness to participate in an offering.

## 2. Construction rule, missing holdings, and dimensionality

I form T_is = Y_is/(max(n_i,1)^0.5 max(m_s,1)^0.3) from reported ownership, then minimize Frobenius loss ||T−AV^T||² at rank 13 by SVD. Ridge regression maps centered, normalized filing embeddings to V, with penalty ||B||². Known stocks average mapped and collaborative factors; new listings use mapped factors. I append an IPO-activity coordinate and two orthogonal normalization coordinates, preserving dot-product rankings under cosine. Missing positions in filed reports enter as zero implicit feedback; missing reports supply no negative labels. Thirteen preference dimensions can lose niche strategies, rare industries, and distinctions between otherwise similar companies.

## 3. Identical stock vectors

Yes. With one common stock vector, every stock gets the same investor ranking. Investors with broad portfolios or a general propensity to buy IPOs could make that ranking perform well on Test 1. In Test 2, both assignments have exactly the same sum of two cosines, so every comparison ties and scores 0.5. Consequently, a high Test 1 score alone does not establish company-specific matching. Test 2 checks whether the representation captures differences between companies and investors rather than only investor breadth.

## 4. Two other business decisions

First, allocate sector-research coverage: clusters of companies close to several investors could indicate demand for a research team. Before funding coverage, I would check dated research readership, meeting attendance, and revenue potential. Second, monitor shareholder concentration: investors with similar embedding profiles might create correlated selling pressure for an issuer. Before acting, I would examine full portfolio overlap, ownership stakes, redemptions, liquidity, and realized trading during stress. Similar preferences alone neither establish commercial demand nor demonstrate correlated future selling.

## 5. Holdings and interest

A reported position might be a legacy investment retained because of taxes, restrictions, or limited liquidity, rather than current enthusiasm. It might also hedge short exposure, which 13F omits ([SEC FAQ 41](https://www.sec.gov/rules-regulations/staff-guidance/frequently-asked-questions-about-form-13f)), so the long position overstates net interest. An additional test would compare rankings with dated, confidentially collected investor responses to standardized company outreach or non-binding indications of interest. That would measure engagement more directly, while recording whether each investor actually received an invitation and controlling for outreach selection.

## 6. Widespread adoption

Common tools would reduce the advantage from owning the scoring method; better data, relationships, judgment, and execution could still matter. Banks might repeatedly contact the same investors, increasing competition and attention costs. Companies could tailor disclosures and targeting toward what models reward. Investors might change public positioning or communication to attract desirable opportunities and avoid irrelevant approaches. Those reactions would change the data-generating process: subsequent holdings would partly reflect model-directed outreach. Banks would need ongoing evaluation, including randomized outreach, to separate improved matching from self-reinforcing selection.
