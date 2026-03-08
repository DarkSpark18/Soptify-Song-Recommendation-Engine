"""
evaluate.py
===========
Evaluation framework for the Spotify Recommender System.

Metrics:
  - Intra-list similarity   (diversity — lower = more diverse)
  - Genre coverage          (how many genres in recommendations)
  - Popularity distribution (are recs too mainstream?)
  - Serendipity score       (unexpectedness)
  - Feature-space drift     (how far recs are from seed)
  - Cluster purity          (are recs in the right cluster?)
"""

import logging
from typing import List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def intra_list_similarity(feature_mat: np.ndarray, rec_indices: List[int]) -> float:
    """Average pairwise cosine similarity within the recommendation list."""
    if len(rec_indices) < 2:
        return 1.0
    vecs = feature_mat[rec_indices]
    sim  = cosine_similarity(vecs)
    upper = sim[np.triu_indices_from(sim, k=1)]
    return float(np.mean(upper))


def genre_coverage(df: pd.DataFrame, rec_indices: List[int]) -> dict:
    """Genre diversity metrics for a recommendation list."""
    if "track_genre" not in df.columns:
        return {}
    genres = df.iloc[rec_indices]["track_genre"].dropna()
    return {
        "unique_genres"  : int(genres.nunique()),
        "genre_entropy"  : float(_entropy(genres.value_counts(normalize=True).values)),
        "genres"         : genres.value_counts().to_dict(),
    }


def _entropy(probs: np.ndarray) -> float:
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def popularity_stats(df: pd.DataFrame, rec_indices: List[int]) -> dict:
    """Summary stats of popularity in recommendation list."""
    if "popularity" not in df.columns:
        return {}
    pop = df.iloc[rec_indices]["popularity"]
    return {
        "mean_popularity"   : float(pop.mean()),
        "median_popularity" : float(pop.median()),
        "min_popularity"    : float(pop.min()),
        "max_popularity"    : float(pop.max()),
        "mainstream_ratio"  : float((pop >= 60).sum() / len(pop)),
    }


def feature_drift(
    feature_mat: np.ndarray,
    seed_idx: int,
    rec_indices: List[int]
) -> dict:
    """How far recommendations are from the seed track in feature space."""
    seed_vec = feature_mat[seed_idx].reshape(1, -1)
    rec_vecs = feature_mat[rec_indices]
    sims     = cosine_similarity(seed_vec, rec_vecs)[0]
    dists    = 1 - sims
    return {
        "mean_distance"  : float(np.mean(dists)),
        "max_distance"   : float(np.max(dists)),
        "min_distance"   : float(np.min(dists)),
        "mean_similarity": float(np.mean(sims)),
    }


def serendipity_score(
    df: pd.DataFrame,
    seed_idx: int,
    rec_indices: List[int]
) -> float:
    """
    Serendipity = recommendations that are relevant but unexpected.
    Proxy: high similarity + low popularity + different genre.
    """
    if "popularity" not in df.columns:
        return 0.0

    seed_genre  = df.iloc[seed_idx].get("track_genre", None)
    seed_pop    = df.iloc[seed_idx].get("popularity", 50)

    scores = []
    for i in rec_indices:
        rec      = df.iloc[i]
        pop_diff = max(0, seed_pop - rec.get("popularity", seed_pop))  # obscurer than seed
        genre_ok = 1 if rec.get("track_genre") != seed_genre else 0
        scores.append((pop_diff / 100) * 0.5 + genre_ok * 0.5)

    return float(np.mean(scores)) if scores else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Full evaluation report
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_recommendations(
    recommender,
    track_name: str,
    n: int = 10,
    method: str = "content"
) -> dict:
    """
    Run full evaluation on a set of recommendations.
    method options: 'content', 'knn', 'cluster'
    """
    if method == "knn":
        recs = recommender.recommend_knn(track_name, n=n)
    elif method == "cluster":
        recs = recommender.recommend_from_cluster(track_name, n=n)
    else:
        recs = recommender.recommend(track_name, n=n)

    if recs.empty:
        return {"error": f"No recommendations found for '{track_name}'"}

    seed_idx    = recommender._resolve_track(track_name)
    df          = recommender.df
    feat_mat    = recommender.feature_mat
    rec_indices = list(recs.index)

    metrics = {
        "track"            : track_name,
        "method"           : method,
        "n_recommendations": len(recs),
        "intra_similarity" : intra_list_similarity(feat_mat, rec_indices),
        "genre_coverage"   : genre_coverage(df, rec_indices),
        "popularity"       : popularity_stats(df, rec_indices),
        "feature_drift"    : feature_drift(feat_mat, seed_idx, rec_indices),
        "serendipity"      : serendipity_score(df, seed_idx, rec_indices),
    }

    _print_report(metrics)
    return metrics


def _print_report(metrics: dict) -> None:
    print("\n" + "=" * 60)
    print(f"  EVALUATION REPORT: '{metrics['track']}' ({metrics['method']})")
    print("=" * 60)
    print(f"  Recommendations     : {metrics['n_recommendations']}")
    print(f"  Intra-list Similarity: {metrics['intra_similarity']:.4f} (lower = more diverse)")
    print(f"  Serendipity Score    : {metrics['serendipity']:.4f}")

    gc = metrics["genre_coverage"]
    if gc:
        print(f"\n  Genre Coverage:")
        print(f"    Unique Genres  : {gc['unique_genres']}")
        print(f"    Genre Entropy  : {gc['genre_entropy']:.4f}")
        print(f"    Genre Breakdown: {gc['genres']}")

    pop = metrics["popularity"]
    if pop:
        print(f"\n  Popularity Stats:")
        print(f"    Mean  : {pop['mean_popularity']:.1f}")
        print(f"    Median: {pop['median_popularity']:.1f}")
        print(f"    Range : [{pop['min_popularity']:.0f} – {pop['max_popularity']:.0f}]")
        print(f"    Mainstream (≥60): {pop['mainstream_ratio'] * 100:.1f}%")

    fd = metrics["feature_drift"]
    if fd:
        print(f"\n  Feature Drift from Seed:")
        print(f"    Mean Similarity: {fd['mean_similarity']:.4f}")
        print(f"    Mean Distance  : {fd['mean_distance']:.4f}")
    print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# Batch evaluation
# ─────────────────────────────────────────────────────────────────────────────

def batch_evaluate(
    recommender,
    track_names: List[str],
    n: int = 10,
    method: str = "content"
) -> pd.DataFrame:
    """Evaluate multiple seed tracks and return a summary DataFrame."""
    rows = []
    for name in track_names:
        m = evaluate_recommendations(recommender, name, n=n, method=method)
        if "error" not in m:
            rows.append({
                "track"              : m["track"],
                "method"             : m["method"],
                "intra_similarity"   : m["intra_similarity"],
                "serendipity"        : m["serendipity"],
                "unique_genres"      : m["genre_coverage"].get("unique_genres", 0),
                "mean_popularity"    : m["popularity"].get("mean_popularity", 0),
                "mainstream_ratio"   : m["popularity"].get("mainstream_ratio", 0),
                "mean_similarity"    : m["feature_drift"].get("mean_similarity", 0),
            })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Visualize evaluation
# ─────────────────────────────────────────────────────────────────────────────

def plot_evaluation_summary(eval_df: pd.DataFrame, save_path: str = "outputs/eval_summary.png") -> None:
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Recommender Evaluation Summary", fontsize=16, fontweight="bold")

    metrics_to_plot = [
        ("intra_similarity",  "Intra-list Similarity\n(lower = more diverse)", "#E74C3C"),
        ("serendipity",       "Serendipity Score",                              "#2ECC71"),
        ("unique_genres",     "Genre Coverage",                                 "#3498DB"),
        ("mean_popularity",   "Mean Recommendation Popularity",                 "#F39C12"),
        ("mainstream_ratio",  "Mainstream Ratio (pop≥60)",                      "#9B59B6"),
        ("mean_similarity",   "Avg Similarity to Seed",                         "#1DB954"),
    ]

    for ax, (col, title, color) in zip(axes.flatten(), metrics_to_plot):
        if col not in eval_df.columns:
            ax.set_visible(False)
            continue
        ax.bar(eval_df["track"], eval_df[col], color=color, alpha=0.8, edgecolor="black")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Seed Track")
        ax.set_ylabel("Score")
        ax.tick_params(axis="x", rotation=45)
        mean_val = eval_df[col].mean()
        ax.axhline(mean_val, color="red", linestyle="--", label=f"Mean: {mean_val:.3f}")
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    logger.info(f"Saved eval summary: {save_path}")
