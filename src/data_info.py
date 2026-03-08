"""
data_info.py
============
Exploratory Data Analysis (EDA) for the Spotify Tracks Dataset.
Provides detailed statistics, visualizations, and data quality reports.
"""

import os
import logging
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import yaml
from pathlib import Path

warnings.filterwarnings("ignore")

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# ── Config loader ─────────────────────────────────────────────────────────────
def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ── Data loader ───────────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    logger.info(f"Loading dataset from: {path}")
    df = pd.read_csv(path)
    logger.info(f"Dataset shape: {df.shape}")
    return df


# ── Basic Info ────────────────────────────────────────────────────────────────
def basic_info(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("  SPOTIFY TRACKS DATASET — BASIC INFO")
    print("=" * 60)
    print(f"  Rows        : {df.shape[0]:,}")
    print(f"  Columns     : {df.shape[1]}")
    print(f"  Memory Usage: {df.memory_usage(deep=True).sum() / 1e6:.2f} MB")
    print("=" * 60)

    print("\n📋 Column Overview:")
    print(f"{'Column':<25} {'DType':<15} {'Null Count':<12} {'Null %':<10} {'Unique'}")
    print("-" * 80)
    for col in df.columns:
        null_count = df[col].isnull().sum()
        null_pct   = null_count / len(df) * 100
        unique     = df[col].nunique()
        print(f"{col:<25} {str(df[col].dtype):<15} {null_count:<12} {null_pct:<10.2f} {unique}")

    print("\n📊 Numeric Summary:")
    print(df.describe().T.to_string())


# ── Duplicate check ───────────────────────────────────────────────────────────
def check_duplicates(df: pd.DataFrame) -> None:
    full_dups  = df.duplicated().sum()
    track_dups = df.duplicated(subset=["track_id"]).sum() if "track_id" in df.columns else "N/A"
    name_dups  = df.duplicated(subset=["track_name", "artists"]).sum() if "track_name" in df.columns else "N/A"

    print("\n" + "=" * 60)
    print("  DUPLICATE ANALYSIS")
    print("=" * 60)
    print(f"  Full-row duplicates          : {full_dups:,}")
    print(f"  Duplicate track_ids          : {track_dups:,}")
    print(f"  Duplicate (track + artist)   : {name_dups:,}")


# ── Genre distribution ────────────────────────────────────────────────────────
def genre_distribution(df: pd.DataFrame, top_n: int = 20) -> None:
    if "track_genre" not in df.columns:
        logger.warning("'track_genre' column not found.")
        return

    genre_counts = df["track_genre"].value_counts().head(top_n)
    print(f"\n🎵 Top {top_n} Genres:")
    print(genre_counts.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    fig.suptitle("Genre Distribution", fontsize=16, fontweight="bold")

    # Bar chart
    genre_counts.plot(kind="bar", ax=axes[0], color=sns.color_palette("viridis", top_n))
    axes[0].set_title(f"Top {top_n} Genres by Track Count")
    axes[0].set_xlabel("Genre")
    axes[0].set_ylabel("Number of Tracks")
    axes[0].tick_params(axis="x", rotation=45)

    # Pie chart (top 10)
    top10 = df["track_genre"].value_counts().head(10)
    axes[1].pie(top10.values, labels=top10.index, autopct="%1.1f%%",
                colors=sns.color_palette("Set3", 10), startangle=140)
    axes[1].set_title("Top 10 Genre Share")

    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/genre_distribution.png", dpi=150, bbox_inches="tight")
    plt.show()
    logger.info("Saved: outputs/genre_distribution.png")


# ── Audio feature distributions ───────────────────────────────────────────────
def audio_feature_distributions(df: pd.DataFrame, config: dict) -> None:
    features = config["data"]["audio_features"]
    features = [f for f in features if f in df.columns]

    n_cols = 3
    n_rows = (len(features) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, n_rows * 4))
    fig.suptitle("Audio Feature Distributions", fontsize=16, fontweight="bold")
    axes = axes.flatten()

    for i, feat in enumerate(features):
        axes[i].hist(df[feat].dropna(), bins=50, color="#1DB954", edgecolor="black", alpha=0.7)
        axes[i].set_title(feat.replace("_", " ").title())
        axes[i].set_xlabel("Value")
        axes[i].set_ylabel("Frequency")
        mean_val = df[feat].mean()
        axes[i].axvline(mean_val, color="red", linestyle="--", label=f"Mean: {mean_val:.2f}")
        axes[i].legend(fontsize=8)

    for j in range(len(features), len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.savefig("outputs/audio_feature_distributions.png", dpi=150, bbox_inches="tight")
    plt.show()
    logger.info("Saved: outputs/audio_feature_distributions.png")


# ── Correlation heatmap ───────────────────────────────────────────────────────
def correlation_heatmap(df: pd.DataFrame, config: dict) -> None:
    features = config["data"]["audio_features"]
    features = [f for f in features if f in df.columns]
    if "popularity" in df.columns:
        features = ["popularity"] + features

    corr = df[features].corr()

    fig, ax = plt.subplots(figsize=(14, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, square=True, linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Audio Feature Correlation Heatmap", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.show()
    logger.info("Saved: outputs/correlation_heatmap.png")


# ── Popularity analysis ───────────────────────────────────────────────────────
def popularity_analysis(df: pd.DataFrame) -> None:
    if "popularity" not in df.columns:
        return

    fig = plt.figure(figsize=(18, 10))
    gs  = gridspec.GridSpec(2, 3, figure=fig)
    fig.suptitle("Popularity Analysis", fontsize=16, fontweight="bold")

    # Distribution
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(df["popularity"], bins=50, color="#1DB954", edgecolor="black", alpha=0.8)
    ax1.set_title("Popularity Distribution")
    ax1.set_xlabel("Popularity Score")
    ax1.set_ylabel("Count")

    # By genre (top 10)
    if "track_genre" in df.columns:
        ax2 = fig.add_subplot(gs[0, 1:])
        top_genres = df["track_genre"].value_counts().head(10).index
        genre_pop  = df[df["track_genre"].isin(top_genres)].groupby("track_genre")["popularity"].mean().sort_values(ascending=False)
        genre_pop.plot(kind="bar", ax=ax2, color=sns.color_palette("viridis", len(genre_pop)))
        ax2.set_title("Average Popularity by Genre (Top 10)")
        ax2.set_xlabel("Genre")
        ax2.set_ylabel("Mean Popularity")
        ax2.tick_params(axis="x", rotation=45)

    # Popularity vs energy
    if "energy" in df.columns:
        ax3 = fig.add_subplot(gs[1, 0])
        sample = df.sample(min(3000, len(df)), random_state=42)
        ax3.scatter(sample["energy"], sample["popularity"], alpha=0.3, color="#FF6B6B", s=5)
        ax3.set_title("Popularity vs Energy")
        ax3.set_xlabel("Energy")
        ax3.set_ylabel("Popularity")

    # Popularity vs danceability
    if "danceability" in df.columns:
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.scatter(sample["danceability"], sample["popularity"], alpha=0.3, color="#4ECDC4", s=5)
        ax4.set_title("Popularity vs Danceability")
        ax4.set_xlabel("Danceability")
        ax4.set_ylabel("Popularity")

    # Popularity vs valence
    if "valence" in df.columns:
        ax5 = fig.add_subplot(gs[1, 2])
        ax5.scatter(sample["valence"], sample["popularity"], alpha=0.3, color="#45B7D1", s=5)
        ax5.set_title("Popularity vs Valence")
        ax5.set_xlabel("Valence")
        ax5.set_ylabel("Popularity")

    plt.tight_layout()
    plt.savefig("outputs/popularity_analysis.png", dpi=150, bbox_inches="tight")
    plt.show()
    logger.info("Saved: outputs/popularity_analysis.png")


# ── Top artists ───────────────────────────────────────────────────────────────
def top_artists_analysis(df: pd.DataFrame, top_n: int = 20) -> None:
    if "artists" not in df.columns:
        return

    top_artists = df["artists"].value_counts().head(top_n)

    fig, ax = plt.subplots(figsize=(14, 8))
    top_artists.plot(kind="barh", ax=ax, color=sns.color_palette("plasma", top_n))
    ax.set_title(f"Top {top_n} Artists by Track Count", fontsize=14, fontweight="bold")
    ax.set_xlabel("Number of Tracks")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig("outputs/top_artists.png", dpi=150, bbox_inches="tight")
    plt.show()
    logger.info("Saved: outputs/top_artists.png")


# ── Explicit content ──────────────────────────────────────────────────────────
def explicit_content_analysis(df: pd.DataFrame) -> None:
    if "explicit" not in df.columns:
        return

    explicit_counts = df["explicit"].value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Explicit Content Analysis", fontsize=14, fontweight="bold")

    explicit_counts.plot(kind="bar", ax=axes[0], color=["#2ECC71", "#E74C3C"])
    axes[0].set_title("Explicit vs Non-Explicit Tracks")
    axes[0].set_xticklabels(["Non-Explicit", "Explicit"], rotation=0)
    axes[0].set_ylabel("Count")

    if "popularity" in df.columns:
        df.groupby("explicit")["popularity"].mean().plot(kind="bar", ax=axes[1], color=["#2ECC71", "#E74C3C"])
        axes[1].set_title("Avg Popularity: Explicit vs Non-Explicit")
        axes[1].set_xticklabels(["Non-Explicit", "Explicit"], rotation=0)
        axes[1].set_ylabel("Mean Popularity")

    plt.tight_layout()
    plt.savefig("outputs/explicit_analysis.png", dpi=150, bbox_inches="tight")
    plt.show()
    logger.info("Saved: outputs/explicit_analysis.png")


# ── Main EDA runner ───────────────────────────────────────────────────────────
def run_full_eda(config_path: str = "configs/config.yaml") -> pd.DataFrame:
    config = load_config(config_path)
    df = load_data(config["paths"]["raw_data"])

    basic_info(df)
    check_duplicates(df)
    genre_distribution(df)
    audio_feature_distributions(df, config)
    correlation_heatmap(df, config)
    popularity_analysis(df)
    top_artists_analysis(df)
    explicit_content_analysis(df)

    logger.info("✅ Full EDA complete. Check outputs/ folder for saved plots.")
    return df


if __name__ == "__main__":
    run_full_eda()
