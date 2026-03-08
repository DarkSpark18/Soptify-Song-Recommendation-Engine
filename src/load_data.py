"""
load_data.py
============
Data loading, cleaning, and preprocessing pipeline for the
Spotify Tracks Recommendation System.

Outputs a clean, normalized feature matrix ready for modelling.
"""

import os
import logging
import warnings
import pickle
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import MinMaxScaler, StandardScaler, LabelEncoder

warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Raw loader
# ─────────────────────────────────────────────────────────────────────────────
def load_raw(path: str) -> pd.DataFrame:
    logger.info(f"📂 Loading raw data from: {path}")
    df = pd.read_csv(path)
    logger.info(f"   Shape  : {df.shape}")
    logger.info(f"   Columns: {list(df.columns)}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Cleaning
# ─────────────────────────────────────────────────────────────────────────────
def clean_data(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    logger.info("🧹 Cleaning data...")
    initial_len = len(df)

    # Drop rows with null track_name or artists
    if config["data"].get("drop_null_tracks", True):
        df = df.dropna(subset=["track_name", "artists"])
        logger.info(f"   Dropped {initial_len - len(df):,} rows with null track/artist names")

    # Drop full-row duplicates
    if config["preprocessing"].get("handle_duplicates", True):
        before = len(df)
        df = df.drop_duplicates(subset=["track_id"], keep="first")
        logger.info(f"   Dropped {before - len(df):,} duplicate track_ids")

    # Drop unnamed index column if present (common in Kaggle exports)
    unnamed = [c for c in df.columns if "unnamed" in c.lower()]
    if unnamed:
        df = df.drop(columns=unnamed)
        logger.info(f"   Dropped unnamed columns: {unnamed}")

    # Fix explicit column — convert bool/0-1 to int
    if "explicit" in df.columns:
        df["explicit"] = df["explicit"].astype(int)

    # Fill remaining numeric NaNs with median
    audio_feats = config["data"]["audio_features"]
    for col in audio_feats:
        if col in df.columns and df[col].isnull().sum() > 0:
            median = df[col].median()
            df[col] = df[col].fillna(median)
            logger.info(f"   Filled {col} NaNs with median ({median:.4f})")

    logger.info(f"✅ Clean shape: {df.shape}")
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# Feature engineering
# ─────────────────────────────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    logger.info("⚙️  Engineering features...")

    # Duration: ms → minutes
    if "duration_ms" in df.columns:
        df["duration_min"] = df["duration_ms"] / 60_000
        logger.info("   Added: duration_min")

    # Energy-to-danceability ratio (vibe index)
    if "energy" in df.columns and "danceability" in df.columns:
        df["vibe_index"] = (df["energy"] + df["danceability"]) / 2
        logger.info("   Added: vibe_index")

    # Acoustic-electric spectrum
    if "acousticness" in df.columns and "energy" in df.columns:
        df["acoustic_electric"] = df["acousticness"] - df["energy"]
        logger.info("   Added: acoustic_electric")

    # Mood index (valence * energy)
    if "valence" in df.columns and "energy" in df.columns:
        df["mood_index"] = df["valence"] * df["energy"]
        logger.info("   Added: mood_index")

    # Tempo buckets
    if "tempo" in df.columns:
        df["tempo_bucket"] = pd.cut(
            df["tempo"],
            bins=[0, 70, 100, 130, 160, 999],
            labels=["very_slow", "slow", "medium", "fast", "very_fast"]
        ).astype(str)
        logger.info("   Added: tempo_bucket")

    # Popularity tier
    if "popularity" in df.columns:
        df["popularity_tier"] = pd.cut(
            df["popularity"],
            bins=[-1, 20, 40, 60, 80, 101],
            labels=["obscure", "niche", "moderate", "popular", "viral"]
        ).astype(str)
        logger.info("   Added: popularity_tier")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Normalisation
# ─────────────────────────────────────────────────────────────────────────────
def build_feature_matrix(
    df: pd.DataFrame,
    config: dict
) -> Tuple[pd.DataFrame, np.ndarray, object]:
    """
    Build the normalized feature matrix used for similarity computation.
    Returns:
        feature_df  — DataFrame of raw features aligned to df index
        feature_mat — numpy array of scaled features
        scaler      — fitted scaler (for later use / saving)
    """
    logger.info("🔢 Building feature matrix...")

    audio_features  = [f for f in config["data"]["audio_features"] if f in df.columns]
    extra_engineered = ["vibe_index", "acoustic_electric", "mood_index"]
    extra_features   = [f for f in extra_engineered if f in df.columns]

    all_features = audio_features + extra_features
    logger.info(f"   Using {len(all_features)} features: {all_features}")

    feature_df = df[all_features].copy()

    # Encode explicit as numeric (already done in clean_data)
    if "explicit" in df.columns:
        feature_df["explicit"] = df["explicit"].astype(float)

    # Scale
    scaler_type = config["preprocessing"].get("scaler", "minmax")
    if scaler_type == "standard":
        scaler = StandardScaler()
    else:
        scaler = MinMaxScaler()

    feature_mat = scaler.fit_transform(feature_df)
    logger.info(f"   Feature matrix shape: {feature_mat.shape}")

    return feature_df, feature_mat, scaler


# ─────────────────────────────────────────────────────────────────────────────
# Genre encoding (for hybrid model)
# ─────────────────────────────────────────────────────────────────────────────
def encode_genres(df: pd.DataFrame) -> Tuple[pd.DataFrame, LabelEncoder]:
    le = LabelEncoder()
    if "track_genre" in df.columns:
        df["genre_encoded"] = le.fit_transform(df["track_genre"].fillna("unknown"))
        logger.info(f"   Encoded {df['track_genre'].nunique()} unique genres")
    return df, le


# ─────────────────────────────────────────────────────────────────────────────
# Save / Load processed artifacts
# ─────────────────────────────────────────────────────────────────────────────
def save_processed(
    df: pd.DataFrame,
    feature_mat: np.ndarray,
    scaler: object,
    label_encoder: object,
    config: dict
) -> None:
    out_dir = Path(config["paths"]["processed_data"])
    out_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(out_dir / "tracks_clean.csv", index=False)
    np.save(out_dir / "feature_matrix.npy", feature_mat)

    with open(out_dir / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    with open(out_dir / "label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)

    logger.info(f"💾 Saved processed artifacts to: {out_dir}")


def load_processed(config: dict) -> Tuple[pd.DataFrame, np.ndarray, object, object]:
    out_dir = Path(config["paths"]["processed_data"])

    df          = pd.read_csv(out_dir / "tracks_clean.csv")
    feature_mat = np.load(out_dir / "feature_matrix.npy")

    with open(out_dir / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    with open(out_dir / "label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)

    logger.info(f"📂 Loaded processed artifacts from: {out_dir}")
    return df, feature_mat, scaler, label_encoder


# ─────────────────────────────────────────────────────────────────────────────
# Full pipeline
# ─────────────────────────────────────────────────────────────────────────────
def run_pipeline(config_path: str = "configs/config.yaml") -> dict:
    """
    End-to-end preprocessing pipeline.
    Returns a dict with all processed artifacts.
    """
    config = load_config(config_path)

    # 1. Load
    df = load_raw(config["paths"]["raw_data"])

    # 2. Clean
    df = clean_data(df, config)

    # 3. Engineer features
    df = engineer_features(df, config)

    # 4. Encode genres
    df, label_encoder = encode_genres(df)

    # 5. Build feature matrix
    feature_df, feature_mat, scaler = build_feature_matrix(df, config)

    # 6. Save
    save_processed(df, feature_mat, scaler, label_encoder, config)

    logger.info("✅ Preprocessing pipeline complete!")
    return {
        "df"             : df,
        "feature_df"     : feature_df,
        "feature_matrix" : feature_mat,
        "scaler"         : scaler,
        "label_encoder"  : label_encoder,
        "config"         : config
    }


if __name__ == "__main__":
    artifacts = run_pipeline()
    print(f"\nFinal DataFrame shape  : {artifacts['df'].shape}")
    print(f"Feature matrix shape   : {artifacts['feature_matrix'].shape}")
    print(f"Columns after pipeline : {list(artifacts['df'].columns)}")
