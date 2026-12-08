GitHub: https://github.com/Anil-Aleti/AMLB-HW4
Commit: a1360304a2d94ee183a1dde02654e44e44b25959

# Anil Aleti - U20240150

## 1. AUC and another statistic

AUC checks how often a holder gets a higher score than a non-holder, with half credit for ties. It depends on their order, so a strictly increasing transformation leaves it unchanged. I would also look at the Brier score after calibrating cosine into holding probabilities using earlier public data. That would show whether the probabilities are accurate, which AUC cannot tell us. A small Brier score can look reassuring when nearly everyone is a non-holder, even if the model does little useful ranking.

## 2. How I built the embeddings

With binary ownership Y, investor holding counts n_i and stock holder counts m_s, I set T_is=Y_is/(max(n_i,1)^0.5*max(m_s,1)^0.3). Rank-13 SVD minimized Frobenius loss ||T-AV^T||^2. Ridge regression mapped filing-text vectors to stock factors with penalty ||B||^2. Known stocks average mapped and SVD factors; IPOs use mapped factors. I added IPO activity and two orthogonal padding coordinates. Padding preserves their ordering under cosine. Missing positions in filed reports enter as zero; missing reports supply no negative labels. Sixteen dimensions can lose niche preferences and distinctions between similar companies.

## 3. Giving every stock the same vector

Yes. Every stock would get the same investor ranking, and that ranking could still favor investors who tend to buy IPOs. Test 2 would score exactly 0.5: the correct and swapped assignments contain the same two cosine values, so their sums always tie. This means a high Test 1 score alone does not show that the model understands which company fits which investor. It could just have found a useful general ranking of investors.

## 4. Two other uses

One use would be deciding which sectors deserve more research coverage. Investors close to companies in a sector could be a possible audience, but I would check research readership, meeting requests, and revenue before committing resources. Another use would be checking whether a company's shareholders have very similar preferences, which might suggest a risk of them selling together. I would need full portfolio overlap, ownership stakes, liquidity, and actual trading during stressful periods before trusting that conclusion.

## 5. Why a holding may not show interest

An investor might keep a stock because selling creates a tax bill or because the position is hard to exit, even after their view changes. A long position could also be part of a hedge: 13F leaves out short positions ([SEC FAQ 41](https://www.sec.gov/rules-regulations/staff-guidance/frequently-asked-questions-about-form-13f)), so it may overstate net interest. I would compare the rankings with replies to standardized company outreach or indications of interest. I would record who was contacted and account for how invitations were chosen, rather than treating everyone who did not reply as uninterested.

## 6. If every bank used similar tools

The advantage would probably shrink if banks used the same tools and data. Better information and relationships could still make a difference. Banks might keep contacting the same investors, while companies could adjust their pitches to attract the investors the models favor. Investors might also change how they communicate their interests. Over time, model-guided outreach would affect the holdings used to train later models. I would keep checking results and use some randomized outreach to see whether the tool improves matching or mainly repeats its earlier choices.
