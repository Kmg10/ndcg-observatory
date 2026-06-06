# NDCG Observatory

A recommendation quality monitoring framework using NDCG@K (Normalised Discounted Cumulative Gain) as the primary metric, with position bias correction via Inverse Propensity Scoring (IPS).

## Problem

Standard recommendation metrics (CTR, watch rate) are biased by position — users click rank-1 more often regardless of relevance. This masks degradation in recommendation quality. We needed unbiased relevance metrics that separate genuine recommendation improvement from position effects.

## Approach

**Observation bias problem**: Items shown at rank 1 get 10x more exposure than rank 10. Without correction, a model that just puts popular items at the top looks great on raw CTR.

**Solution — IPS-weighted NDCG**:
1. Estimate propensity scores: probability that item at position k gets examined (from randomisation experiments or position bias models)
2. Weight each interaction by 1/propensity to correct for exposure bias
3. Compute NDCG@K on the IPS-corrected relevance scores

**Additional metrics tracked**:
- Coverage: % of catalogue appearing in top-K recommendations
- Novelty: inverse popularity of recommended items (serendipity proxy)
- Diversity: intra-list genre/language diversity per user session

## Files
- `ndcg_metrics.py` — NDCG@K computation, IPS correction, position bias estimation
- `bias_analysis.py` — Visualising and diagnosing position bias in recommendation logs
- `observatory_runner.py` — Batch evaluation pipeline: model → metrics → report
- `requirements.txt`

## Why NDCG Over CTR?

CTR at rank 1 can be 10% with a terrible ranker if popular items dominate. NDCG@10 rewards having relevant items near the top of a diverse result set — it's the right metric for a recommendation system that needs to work across 400M+ users with very different tastes.

> **Note:** Educational implementation with synthetic recommendation logs and synthetic ground-truth relevance.
