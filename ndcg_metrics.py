"""
NDCG@K Metrics with IPS Position Bias Correction

Core metric functions for the recommendation quality observatory.

NDCG@K = DCG@K / IDCG@K

DCG@K  = Σ_{i=1}^{K} (2^rel_i - 1) / log2(i + 1)
IDCG@K = DCG of perfect ranking (all relevant items at top)

IPS-corrected relevance:
  rel_ips(i, k) = rel(i) / propensity(k)

Where propensity(k) is the probability of an item at position k being examined.
"""

import numpy as np
import pandas as pd
from typing import Optional


def dcg_at_k(relevances: np.ndarray, k: int) -> float:
    """
    Discounted Cumulative Gain at K.

    relevances: array of relevance scores in ranked order (position 1 first)
    """
    relevances = np.asarray(relevances[:k], dtype=float)
    if len(relevances) == 0:
        return 0.0
    # Standard NDCG formulation
    discounts = np.log2(np.arange(2, len(relevances) + 2))
    return float(np.sum((2 ** relevances - 1) / discounts))


def ndcg_at_k(relevances: np.ndarray, k: int) -> float:
    """
    Normalised DCG@K.

    relevances: relevance scores in the ranked order produced by the model.
    """
    dcg = dcg_at_k(relevances, k)
    # Ideal DCG: sort relevances descending
    ideal_relevances = np.sort(relevances)[::-1]
    idcg = dcg_at_k(ideal_relevances, k)
    return dcg / idcg if idcg > 0 else 0.0


def position_propensity(
    k: int,
    model: str = "power_law",
    alpha: float = 0.5,
) -> float:
    """
    Propensity score for position k: probability that a user examines position k.

    Two models:
    - power_law: P(examine|k) = k^(-alpha)  [standard in academic literature]
    - linear:    P(examine|k) = max(0, 1 - (k-1) * alpha)

    alpha is estimated from randomisation experiments or eye-tracking data.
    """
    if model == "power_law":
        return float(k ** (-alpha))
    elif model == "linear":
        return max(0.01, 1 - (k - 1) * alpha)
    else:
        raise ValueError(f"Unknown propensity model: {model}")


def ips_correct_relevances(
    ranked_items: list[str],
    clicked_items: set[str],
    k: int,
    propensity_model: str = "power_law",
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Compute IPS-corrected relevance for each position.

    IPS relevance at position i = click_indicator(i) / propensity(i)

    This upweights clicks at lower positions (more surprising = more informative)
    and downweights clicks at position 1 (expected even without good ranking).
    """
    ips_rel = np.zeros(min(k, len(ranked_items)))
    for i, item in enumerate(ranked_items[:k], start=1):
        if item in clicked_items:
            prop = position_propensity(i, propensity_model, alpha)
            ips_rel[i - 1] = 1.0 / prop  # IPS correction
    return ips_rel


def mean_ndcg_at_k(
    user_rankings: list[dict],
    k: int,
    use_ips: bool = True,
    alpha: float = 0.5,
) -> float:
    """
    Compute mean NDCG@K across a set of user ranking events.

    user_rankings: list of dicts with keys:
        - ranked_items: list of item_ids in ranked order
        - clicked_items: set of item_ids the user interacted with
        - relevance_scores: optional dict {item_id: relevance} for explicit labels
    """
    ndcg_scores = []

    for event in user_rankings:
        ranked = event["ranked_items"]
        clicked = set(event.get("clicked_items", []))
        explicit_relevance = event.get("relevance_scores", {})

        if explicit_relevance:
            # Use explicit relevance labels (graded, 0-3)
            rel = np.array([explicit_relevance.get(item, 0) for item in ranked[:k]], dtype=float)
        elif use_ips:
            rel = ips_correct_relevances(ranked, clicked, k, alpha=alpha)
        else:
            # Binary relevance: clicked = 1, not clicked = 0
            rel = np.array([1.0 if item in clicked else 0.0 for item in ranked[:k]])

        ndcg_scores.append(ndcg_at_k(rel, k))

    return float(np.mean(ndcg_scores)) if ndcg_scores else 0.0


def coverage_at_k(
    user_rankings: list[dict],
    catalogue_size: int,
    k: int = 10,
) -> float:
    """
    % of catalogue items appearing in at least one user's top-K list.
    Low coverage = popularity bias (same items for everyone).
    """
    all_recommended = set()
    for event in user_rankings:
        all_recommended.update(event["ranked_items"][:k])
    return len(all_recommended) / catalogue_size


def intra_list_diversity(
    ranked_items: list[str],
    item_genres: dict[str, str],
    k: int = 10,
) -> float:
    """
    Fraction of unique genres in the top-K list.
    0 = all same genre, 1 = all different genres.
    """
    top_genres = [item_genres.get(item, "unknown") for item in ranked_items[:k]]
    unique_genres = len(set(top_genres))
    return unique_genres / min(k, len(top_genres)) if top_genres else 0.0


def generate_synthetic_ranking_events(
    n_users: int = 500,
    catalogue_size: int = 1000,
    k: int = 10,
    seed: int = 42,
) -> list[dict]:
    """Generate synthetic recommendation log events for testing."""
    rng = np.random.default_rng(seed)

    item_ids = [f"item_{i:05d}" for i in range(catalogue_size)]
    # Simulate popularity bias: items follow a power law distribution
    popularity = rng.pareto(1.5, catalogue_size)
    popularity /= popularity.sum()

    events = []
    for _ in range(n_users):
        # Ranked list (some bias toward popular items)
        ranked = rng.choice(item_ids, size=min(k * 2, catalogue_size), replace=False, p=popularity).tolist()

        # Click probability decreases with position (examination model)
        clicked = set()
        for pos, item in enumerate(ranked[:k], start=1):
            examine_prob = position_propensity(pos, alpha=0.5)
            item_relevance = float(rng.beta(2, 4))  # true relevance ~ beta
            click_prob = examine_prob * item_relevance
            if rng.random() < click_prob:
                clicked.add(item)

        events.append({
            "ranked_items": ranked,
            "clicked_items": list(clicked),
        })

    return events


if __name__ == "__main__":
    print("NDCG Observatory — Metric Validation\n")

    # Perfect ranking example
    perfect_rel = np.array([3, 3, 2, 2, 1, 1, 0, 0, 0, 0], dtype=float)
    bad_rel = np.array([0, 0, 1, 1, 2, 2, 3, 3, 0, 0], dtype=float)

    print(f"NDCG@10 perfect ranking: {ndcg_at_k(perfect_rel, 10):.4f}  (expected ≈ 1.0)")
    print(f"NDCG@10 bad ranking:     {ndcg_at_k(bad_rel, 10):.4f}  (expected < 1.0)")
    print(f"NDCG@5  perfect ranking: {ndcg_at_k(perfect_rel, 5):.4f}")

    print("\nPropensity scores by position (power law, α=0.5):")
    for pos in range(1, 11):
        p = position_propensity(pos, alpha=0.5)
        print(f"  Position {pos:2d}: {p:.3f}")

    print("\nGenerating 500 synthetic ranking events...")
    events = generate_synthetic_ranking_events(n_users=500, catalogue_size=2000)

    ndcg_raw = mean_ndcg_at_k(events, k=10, use_ips=False)
    ndcg_ips = mean_ndcg_at_k(events, k=10, use_ips=True, alpha=0.5)
    cov = coverage_at_k(events, catalogue_size=2000, k=10)

    print(f"\nMetric comparison:")
    print(f"  NDCG@10 (raw, unbiased CTR):  {ndcg_raw:.4f}")
    print(f"  NDCG@10 (IPS-corrected):      {ndcg_ips:.4f}")
    print(f"  Note: IPS-corrected is lower because position-1 clicks are down-weighted")
    print(f"\n  Catalogue coverage @10:       {cov:.2%}")
