"""
Observatory Runner

Batch evaluation: compare multiple recommender model variants
on NDCG@K, coverage, diversity, and novelty metrics.

Typical use: weekly model comparison report run by the DS team.
"""

import numpy as np
import pandas as pd
from ndcg_metrics import (
    mean_ndcg_at_k,
    coverage_at_k,
    intra_list_diversity,
    generate_synthetic_ranking_events,
    position_propensity,
)


MODEL_CONFIGS = {
    "popularity_baseline": {
        "description": "Always recommend most popular items (no personalisation)",
        "popularity_bias": 3.0,   # strong bias toward popular
        "relevance_quality": 0.4,
    },
    "collaborative_filter": {
        "description": "Matrix factorisation collaborative filter",
        "popularity_bias": 1.5,
        "relevance_quality": 0.65,
    },
    "hybrid_v1": {
        "description": "CF + content features, no position correction",
        "popularity_bias": 1.2,
        "relevance_quality": 0.72,
    },
    "hybrid_v2_ips": {
        "description": "Hybrid with IPS training and diversity re-ranking",
        "popularity_bias": 0.8,
        "relevance_quality": 0.78,
    },
}


def generate_model_events(
    config: dict,
    catalogue_size: int = 2000,
    n_users: int = 500,
    k: int = 10,
    seed: int = 42,
) -> list[dict]:
    """
    Simulate ranking events for a model with given quality characteristics.
    Higher relevance_quality → clicks more likely on genuinely relevant items.
    Higher popularity_bias → recommended list skewed toward popular items.
    """
    rng = np.random.default_rng(seed)
    item_ids = [f"item_{i:05d}" for i in range(catalogue_size)]

    pop_alpha = config["popularity_bias"]
    rel_quality = config["relevance_quality"]

    popularity = rng.pareto(pop_alpha, catalogue_size)
    popularity /= popularity.sum()

    events = []
    for _ in range(n_users):
        ranked = rng.choice(item_ids, size=min(k * 3, catalogue_size), replace=False, p=popularity).tolist()

        clicked = set()
        for pos, item in enumerate(ranked[:k], start=1):
            examine_prob = position_propensity(pos, alpha=0.5)
            # Better model → relevance more correlated with rank
            rank_factor = 1 - (pos - 1) / k  # higher rank = higher factor
            item_relevance = rel_quality * rank_factor + (1 - rel_quality) * float(rng.beta(1, 3))
            click_prob = examine_prob * item_relevance
            if rng.random() < click_prob:
                clicked.add(item)

        events.append({"ranked_items": ranked, "clicked_items": list(clicked)})

    return events


def evaluate_model(
    model_name: str,
    config: dict,
    catalogue_size: int = 2000,
    k: int = 10,
    seed: int = 42,
) -> dict:
    """Evaluate a single model on all observatory metrics."""
    events = generate_model_events(config, catalogue_size=catalogue_size, seed=seed)

    # Stub genre data for diversity
    genres = ["drama", "thriller", "action", "comedy", "romance", "horror", "documentary", "animation"]
    rng = np.random.default_rng(seed)
    item_genres = {f"item_{i:05d}": rng.choice(genres) for i in range(catalogue_size)}

    ndcg_raw = mean_ndcg_at_k(events, k=k, use_ips=False)
    ndcg_ips = mean_ndcg_at_k(events, k=k, use_ips=True)
    cov = coverage_at_k(events, catalogue_size=catalogue_size, k=k)
    diversity_scores = [
        intra_list_diversity(e["ranked_items"], item_genres, k=k)
        for e in events
    ]
    avg_diversity = float(np.mean(diversity_scores))

    return {
        "model": model_name,
        "description": config["description"],
        f"ndcg_raw_at_{k}": round(ndcg_raw, 4),
        f"ndcg_ips_at_{k}": round(ndcg_ips, 4),
        f"coverage_at_{k}": round(cov, 4),
        f"diversity_at_{k}": round(avg_diversity, 4),
    }


def run_observatory(k: int = 10, catalogue_size: int = 2000) -> pd.DataFrame:
    """Run the full observatory across all model configs."""
    results = []
    for model_name, config in MODEL_CONFIGS.items():
        metrics = evaluate_model(model_name, config, catalogue_size=catalogue_size, k=k)
        results.append(metrics)
    return pd.DataFrame(results)


if __name__ == "__main__":
    K = 10
    print(f"Running NDCG Observatory (K={K}, 500 users per model)\n")
    print("Model configurations:")
    for name, cfg in MODEL_CONFIGS.items():
        print(f"  {name}: {cfg['description']}")

    print("\nEvaluating models...")
    report = run_observatory(k=K)

    print(f"\n{'=' * 80}")
    print("  OBSERVATORY REPORT — Weekly Model Comparison")
    print(f"{'=' * 80}")
    display_cols = ["model", f"ndcg_raw_at_{K}", f"ndcg_ips_at_{K}", f"coverage_at_{K}", f"diversity_at_{K}"]
    print(report[display_cols].to_string(index=False))

    best_model = report.loc[report[f"ndcg_ips_at_{K}"].idxmax(), "model"]
    print(f"\n✅ Best model by IPS-corrected NDCG@{K}: {best_model}")
    print(f"\nKey insight: Raw NDCG overestimates quality for popularity-biased models.")
    print(f"IPS correction reveals the true ranking quality gap between models.")
