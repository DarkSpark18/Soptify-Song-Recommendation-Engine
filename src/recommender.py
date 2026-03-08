"""
recommender.py
==============
Core Spotify Track Recommendation Engine.

Supports:
  1. Content-Based Filtering  — cosine similarity on audio features
  2. KNN-Based Recommendations — sklearn NearestNeighbors
  3. Genre-Aware Hybrid        — content + genre boost
  4. Mood/Vibe-Based           — filter by mood profile then rank
  5. Cluster-Based             — recommend from same cluster
"""

import logging
import pickle
import warnings
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import pandas as pd
import yaml
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────────────────────────────────────
class SpotifyRecommender:
    """
    Full-featured Spotify Track Recommender.

    Usage:
        rec = SpotifyRecommender(config_path="configs/config.yaml")
        rec.fit(df, feature_matrix)

        # Recommend by song name
        results = rec.recommend("Blinding Lights", n=10)

        # Recommend by track_id
        results = rec.recommend_by_id("some_track_id", n=10)

        # Recommend by mood
        results = rec.recommend_by_mood("happy", n=10)

        # Cluster-based
        results = rec.recommend_from_cluster("Blinding Lights", n=10)
    """

    def __init__(self, config_path: str = "configs/config.yaml"):
        self.config       = load_config(config_path)
        self.df           = None
        self.feature_mat  = None
        self.sim_matrix   = None
        self.knn_model    = None
        self.kmeans_model = None
        self._is_fitted   = False

    # ── Fit ───────────────────────────────────────────────────────────────────
    def fit(
        self,
        df: pd.DataFrame,
        feature_matrix: np.ndarray,
        precompute_similarity: bool = True
    ) -> "SpotifyRecommender":
        """
        Fit the recommender on cleaned tracks DataFrame and feature matrix.
        """
        self.df          = df.reset_index(drop=True)
        self.feature_mat = feature_matrix

        logger.info("🎯 Fitting recommender...")

        # KNN model
        knn_cfg = self.config["model"]["knn"]
        self.knn_model = NearestNeighbors(
            n_neighbors = knn_cfg["n_neighbors"],
            algorithm   = knn_cfg["algorithm"],
            metric      = knn_cfg["metric"],
        )
        self.knn_model.fit(self.feature_mat)
        logger.info(f"   KNN model fitted with {knn_cfg['n_neighbors']} neighbors")

        # KMeans clustering
        cluster_cfg = self.config["model"]["clustering"]
        logger.info(f"   Fitting KMeans with {cluster_cfg['n_clusters']} clusters...")
        self.kmeans_model = MiniBatchKMeans(
            n_clusters  = cluster_cfg["n_clusters"],
            random_state= cluster_cfg["random_state"],
            batch_size  = 1024,
        )
        self.df["cluster"] = self.kmeans_model.fit_predict(self.feature_mat)
        logger.info(f"   KMeans fitted — {self.df['cluster'].nunique()} clusters formed")

        # Pre-compute similarity matrix (optional, ~RAM-intensive for large datasets)
        if precompute_similarity and len(df) <= 50_000:
            logger.info("   Pre-computing cosine similarity matrix...")
            self.sim_matrix = cosine_similarity(self.feature_mat)
            logger.info(f"   Similarity matrix shape: {self.sim_matrix.shape}")
        else:
            logger.info("   Skipping precompute (dataset too large or disabled)")
            self.sim_matrix = None

        self._is_fitted = True
        logger.info("✅ Recommender fitted!")
        return self

    # ── Internal helpers ──────────────────────────────────────────────────────
    def _resolve_track(self, query: str) -> Optional[int]:
        """
        Find the DataFrame index of a track by name (case-insensitive partial match).
        Returns the index with the highest popularity if multiple matches.
        """
        mask    = self.df["track_name"].str.lower().str.contains(query.lower(), na=False)
        matches = self.df[mask]
        if matches.empty:
            logger.warning(f"   No track found matching: '{query}'")
            return None
        if len(matches) > 1 and "popularity" in matches.columns:
            return matches["popularity"].idxmax()
        return matches.index[0]

    def _resolve_track_id(self, track_id: str) -> Optional[int]:
        if "track_id" not in self.df.columns:
            return None
        matches = self.df[self.df["track_id"] == track_id]
        return matches.index[0] if not matches.empty else None

    def _format_results(self, indices: List[int], scores: List[float]) -> pd.DataFrame:
        cols = ["track_name", "artists", "album_name", "track_genre", "popularity",
                "danceability", "energy", "valence", "tempo", "cluster"]
        cols = [c for c in cols if c in self.df.columns]

        result = self.df.iloc[indices][cols].copy()
        result["similarity_score"] = [round(s, 4) for s in scores]
        return result.reset_index(drop=True)

    def _check_fitted(self):
        if not self._is_fitted:
            raise RuntimeError("Recommender not fitted. Call .fit() first.")

    # ── Method 1: Content-Based (cosine sim) ──────────────────────────────────
    def recommend(
        self,
        track_name: str,
        n: int = 10,
        same_genre: bool = False,
        exclude_artist: bool = False
    ) -> pd.DataFrame:
        """
        Recommend n songs similar to `track_name` using cosine similarity.
        """
        self._check_fitted()
        n = min(n, self.config["recommendation"]["max_recommendations"])
        idx = self._resolve_track(track_name)
        if idx is None:
            return pd.DataFrame()

        seed_track = self.df.iloc[idx]
        logger.info(f"🎵 Seed track: '{seed_track['track_name']}' by {seed_track.get('artists','?')}")

        if self.sim_matrix is not None:
            sim_scores = list(enumerate(self.sim_matrix[idx]))
        else:
            vec        = self.feature_mat[idx].reshape(1, -1)
            sims       = cosine_similarity(vec, self.feature_mat)[0]
            sim_scores = list(enumerate(sims))

        # Remove seed
        sim_scores = [(i, s) for i, s in sim_scores if i != idx]

        # Genre filter
        if same_genre and "track_genre" in self.df.columns:
            seed_genre = seed_track.get("track_genre", None)
            sim_scores = [(i, s) for i, s in sim_scores
                          if self.df.iloc[i]["track_genre"] == seed_genre]

        # Artist exclusion (diversify)
        if exclude_artist and "artists" in self.df.columns:
            seed_artist = seed_track.get("artists", "")
            sim_scores  = [(i, s) for i, s in sim_scores
                           if self.df.iloc[i]["artists"] != seed_artist]

        # Popularity boost
        if self.config["recommendation"].get("popularity_boost", True):
            pop_w = self.config["recommendation"]["popularity_weight"]
            if "popularity" in self.df.columns:
                max_pop = self.df["popularity"].max()
                sim_scores = [
                    (i, s * (1 - pop_w) + (self.df.iloc[i]["popularity"] / max_pop) * pop_w)
                    for i, s in sim_scores
                ]

        sim_scores.sort(key=lambda x: x[1], reverse=True)
        top_indices = [i for i, _ in sim_scores[:n]]
        top_scores  = [s for _, s in sim_scores[:n]]

        return self._format_results(top_indices, top_scores)

    # ── Method 2: KNN-Based ───────────────────────────────────────────────────
    def recommend_knn(self, track_name: str, n: int = 10) -> pd.DataFrame:
        """
        Recommend n songs using KNN model (faster for large datasets).
        """
        self._check_fitted()
        idx = self._resolve_track(track_name)
        if idx is None:
            return pd.DataFrame()

        vec          = self.feature_mat[idx].reshape(1, -1)
        distances, knn_indices = self.knn_model.kneighbors(vec, n_neighbors=n + 1)
        knn_indices  = knn_indices[0][1:]   # exclude self
        distances    = distances[0][1:]
        sim_scores   = 1 - distances        # convert distance → similarity

        return self._format_results(list(knn_indices), list(sim_scores))

    # ── Method 3: Recommend by track_id ──────────────────────────────────────
    def recommend_by_id(self, track_id: str, n: int = 10) -> pd.DataFrame:
        self._check_fitted()
        idx = self._resolve_track_id(track_id)
        if idx is None:
            logger.warning(f"track_id not found: {track_id}")
            return pd.DataFrame()
        track_name = self.df.iloc[idx]["track_name"]
        return self.recommend(track_name, n=n)

    # ── Method 4: Mood-Based ──────────────────────────────────────────────────
    MOOD_PROFILES = {
        "happy"      : {"valence": (0.6, 1.0), "energy": (0.5, 1.0)},
        "sad"        : {"valence": (0.0, 0.4), "energy": (0.0, 0.5)},
        "energetic"  : {"energy": (0.7, 1.0),  "tempo": (120, 999)},
        "calm"       : {"energy": (0.0, 0.4),  "acousticness": (0.5, 1.0)},
        "party"      : {"danceability": (0.7, 1.0), "energy": (0.6, 1.0)},
        "focus"      : {"instrumentalness": (0.4, 1.0), "speechiness": (0.0, 0.3)},
        "romantic"   : {"valence": (0.4, 0.8), "tempo": (60, 110), "energy": (0.2, 0.6)},
        "aggressive" : {"energy": (0.8, 1.0),  "loudness": (-5, 0)},
    }

    def recommend_by_mood(
        self,
        mood: str,
        n: int = 10,
        genre: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Recommend songs that match a mood profile.
        Supported moods: happy, sad, energetic, calm, party, focus, romantic, aggressive.
        """
        self._check_fitted()
        mood = mood.lower()
        if mood not in self.MOOD_PROFILES:
            raise ValueError(f"Unknown mood '{mood}'. Choose from: {list(self.MOOD_PROFILES.keys())}")

        profile = self.MOOD_PROFILES[mood]
        mask    = pd.Series([True] * len(self.df), index=self.df.index)

        for feature, (low, high) in profile.items():
            if feature in self.df.columns:
                mask &= (self.df[feature] >= low) & (self.df[feature] <= high)

        if genre and "track_genre" in self.df.columns:
            mask &= self.df["track_genre"].str.lower() == genre.lower()

        filtered = self.df[mask]
        if filtered.empty:
            logger.warning(f"No tracks found for mood '{mood}'. Relaxing filters.")
            filtered = self.df

        if "popularity" in filtered.columns:
            filtered = filtered.sort_values("popularity", ascending=False)

        top_n = filtered.head(n)
        scores = np.linspace(1.0, 0.5, len(top_n)).tolist()
        return self._format_results(list(top_n.index), scores)

    # ── Method 5: Cluster-Based ───────────────────────────────────────────────
    def recommend_from_cluster(self, track_name: str, n: int = 10) -> pd.DataFrame:
        """
        Recommend songs from the same cluster as the seed track.
        Ranked by cosine similarity within the cluster.
        """
        self._check_fitted()
        idx = self._resolve_track(track_name)
        if idx is None:
            return pd.DataFrame()

        cluster_id       = self.df.iloc[idx]["cluster"]
        cluster_members  = self.df[self.df["cluster"] == cluster_id]
        member_indices   = cluster_members.index.tolist()
        member_indices   = [i for i in member_indices if i != idx]

        vec      = self.feature_mat[idx].reshape(1, -1)
        mat      = self.feature_mat[member_indices]
        sims     = cosine_similarity(vec, mat)[0]

        top_k    = np.argsort(sims)[::-1][:n]
        top_idx  = [member_indices[i] for i in top_k]
        top_sim  = [sims[i] for i in top_k]

        return self._format_results(top_idx, top_sim)

    # ── Playlist generator ────────────────────────────────────────────────────
    def generate_playlist(
        self,
        seed_tracks: List[str],
        n_per_seed: int = 5,
        deduplicate: bool = True
    ) -> pd.DataFrame:
        """
        Generate a playlist from multiple seed tracks.
        """
        self._check_fitted()
        all_results = []
        for seed in seed_tracks:
            recs = self.recommend(seed, n=n_per_seed)
            if not recs.empty:
                recs["seed_track"] = seed
                all_results.append(recs)

        if not all_results:
            return pd.DataFrame()

        playlist = pd.concat(all_results, ignore_index=True)

        if deduplicate and "track_name" in playlist.columns:
            playlist = playlist.drop_duplicates(subset=["track_name"])

        # Remove seed tracks themselves from playlist
        playlist = playlist[~playlist["track_name"].isin(seed_tracks)]
        return playlist.sort_values("similarity_score", ascending=False).reset_index(drop=True)

    # ── Save / Load ───────────────────────────────────────────────────────────
    def save(self, path: str = "models/recommender.pkl") -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"💾 Recommender saved to: {path}")

    @classmethod
    def load(cls, path: str = "models/recommender.pkl") -> "SpotifyRecommender":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.info(f"📂 Recommender loaded from: {path}")
        return obj

    # ── Search helper (utility) ───────────────────────────────────────────────
    def search_track(self, query: str, top_k: int = 5) -> pd.DataFrame:
        """Search for tracks by name."""
        mask    = self.df["track_name"].str.lower().str.contains(query.lower(), na=False)
        results = self.df[mask]
        cols    = [c for c in ["track_name", "artists", "album_name", "track_genre", "popularity"]
                   if c in results.columns]
        return results[cols].sort_values("popularity", ascending=False).head(top_k)

    def get_track_info(self, track_name: str) -> Optional[pd.Series]:
        """Return full info for a track."""
        idx = self._resolve_track(track_name)
        if idx is None:
            return None
        return self.df.iloc[idx]

    def available_moods(self) -> List[str]:
        return list(self.MOOD_PROFILES.keys())

    def available_genres(self) -> List[str]:
        if "track_genre" not in self.df.columns:
            return []
        return sorted(self.df["track_genre"].dropna().unique().tolist())
