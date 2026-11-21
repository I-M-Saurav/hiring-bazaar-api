# Matching pipeline evaluation (2026-11-21)

Produced by `python app/ml/evaluate_matching.py`. The raw numbers, including
per-job results, are in `matching_eval.json`.

## Setup

- **Dataset:** Kaggle `saugataroyarghya/resume-dataset` (Neuralframe AI,
  CC BY-NC 4.0, used for offline evaluation only). It has 344 resumes, each scored
  against 28 job descriptions, giving 9,544 labelled pairs with a 0-1 `matched_score`.
  The 28 jobs span software, data, AI, civil, mechanical, HR, audit and marketing.
  See `data/README.md` for caveats.
- **Candidate text:** the production `build_candidate_profile_text`, built from
  skills + major only, since that is all the parser extracts today.
- **Rankers:** a random order, BM25, the bi-encoder alone (exact cosine), the
  production two-stage pipeline (bi-encoder top 25, then a cross-encoder rerank),
  the same pipeline with K = 50 and 100, and the cross-encoder applied to every pair.
- **Metrics:** NDCG@25 with matched_score as graded relevance, P@10 with
  "relevant" meaning matched_score >= 0.8, and Spearman correlation over all
  candidates. Each metric is macro-averaged over the 28 jobs. Differences between
  rankers use a paired bootstrap over jobs (10,000 resamples, 95% CI).

## Results

| Ranker | NDCG@25 | P@10 | Spearman |
|---|---|---|---|
| random | 0.762 | 0.238 | - |
| BM25 | 0.873 | 0.450 | 0.304 |
| bi-encoder | 0.872 | 0.468 | 0.296 |
| **two-stage, K=25 (production)** | **0.879** | **0.496** | - |
| two-stage, K=50 | 0.887 | 0.489 | - |
| two-stage, K=100 | 0.890 | 0.514 | - |
| cross-encoder on all pairs | 0.886 | 0.532 | 0.280 |

Stage 1 Recall@K is the share of the K best-labelled candidates that the
bi-encoder keeps in its top K:

| K | Bi-encoder | Random |
|---|---|---|
| 25 | 0.149 | 0.073 |
| 50 | 0.267 | 0.145 |
| 100 | 0.436 | 0.291 |

Paired bootstrap, NDCG@25 difference:

| Comparison | Mean diff | 95% CI | Jobs won | Significant? |
|---|---|---|---|---|
| BM25 vs random | +0.111 | [+0.086, +0.138] | 28/28 | yes |
| Bi-encoder vs random | +0.110 | [+0.082, +0.140] | 28/28 | yes |
| Bi-encoder vs BM25 | -0.001 | [-0.020, +0.017] | 16/28 | no |
| Two-stage vs bi-encoder | +0.007 | [+0.001, +0.013] | 16/28 | yes (small) |
| Two-stage K=100 vs K=25 | +0.012 | [-0.001, +0.024] | 18/28 | no (borderline) |
| Cross-encoder (all) vs bi-encoder | +0.015 | [-0.005, +0.035] | 16/28 | no |

## Interpretation

1. **The pipeline works, but only modestly against these labels.** Every learned
   ranker beats a random order on all 28 jobs. For the production pipeline, P@10
   roughly doubles from 0.24 to 0.50. Agreement with the labels over the whole pool
   is weak, though (Spearman about 0.3).
2. **Cross-encoder reranking adds a small, statistically significant gain:**
   NDCG@25 +0.007 and P@10 +0.03 over the bi-encoder alone. That supports the
   two-stage design, but the effect is small on this data.
3. **The dense bi-encoder does not beat BM25 here** (difference -0.001, CI
   spans 0). This is the important negative result. Candidate texts are short
   skill lists that share vocabulary with the JD, which favours keyword matching.
   Dense retrieval should help more on longer, paraphrased text (projects and
   experience descriptions), but that has not been shown yet.
4. **Stage 1 recall is the bottleneck.** The bi-encoder's top 25 holds only 15%
   of the 25 best-labelled candidates, about 2x random, and reranking cannot
   recover candidates that Stage 1 drops. Widening K to 100 trends better
   (+0.012 NDCG@25, P@10 0.514) but is not significant at 28 jobs. Reranking
   100 candidates per JD is cheap at this pool size.
5. **Results vary by job.** The cross-encoder helps most on vaguer
   business JDs (Business Development +0.16, HR Officer +0.12 over the
   bi-encoder). It hurts on "Senior Software Engineer" (-0.12), likely because
   that long JD gets truncated at 512 tokens.

## Limits of this evaluation

- How `matched_score` was produced is undocumented. Spot checks show it is
  reliable for clear mismatches but noisy at the top, so small differences may
  partly reflect label noise.
- NDCG is compressed because the labels cluster between 0.6 and 0.9 (random already
  scores 0.76). Read every number against the random row.
- The candidates are mostly experienced professionals in mixed domains, not
  engineering students. Candidate text is skills-only because the parser does not
  yet extract projects or internships.
- 28 jobs is a small sample for the bootstrap, so "not significant" means "not shown",
  not "no effect".

## Follow-ups this suggests

- Re-run after the parser extracts projects and internships (richer candidate text),
  to see whether the bi-encoder then pulls ahead of BM25.
- Consider raising production Stage 1 K from 25 to 50-100, or a hybrid
  BM25 + dense Stage 1. Both are cheap to test with this script.
- Investigate cross-encoder truncation on long JDs (for example, summarise or
  trim the JD to its requirements before reranking).
