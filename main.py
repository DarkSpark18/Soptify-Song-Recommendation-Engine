"""
main.py
=======
Entry point for the Spotify Track Recommendation System.

Usage examples:
  python main.py --mode eda
  python main.py --mode train
  python main.py --mode recommend --track "Blinding Lights" --n 10
  python main.py --mode recommend --track "Shape of You" --n 10 --method knn
  python main.py --mode mood --mood happy --n 10
  python main.py --mode playlist --seeds "Blinding Lights,Shape of You,Levitating"
  python main.py --mode evaluate --track "Blinding Lights"
"""

import argparse
import logging
import os
import sys

import yaml

# ── Set up logging ────────────────────────────────────────────────────────────
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger(__name__)

# ── Add src to path ───────────────────────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.load_data    import run_pipeline, load_processed
from src.data_info    import run_full_eda
from src.recommender  import SpotifyRecommender
from src.evaluate     import evaluate_recommendations, batch_evaluate, plot_evaluation_summary


CONFIG_PATH = "configs/config.yaml"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_or_train(config_path: str) -> SpotifyRecommender:
    """Load a saved recommender or train a new one."""
    model_path = "models/recommender.pkl"

    if os.path.exists(model_path):
        logger.info("📂 Loading existing recommender model...")
        return SpotifyRecommender.load(model_path)

    logger.info("⚙️  No saved model found. Training from scratch...")
    artifacts = run_pipeline(config_path)
    rec = SpotifyRecommender(config_path=config_path)
    rec.fit(artifacts["df"], artifacts["feature_matrix"])
    rec.save(model_path)
    return rec


def print_recommendations(df, title: str = "Recommendations") -> None:
    print(f"\n{'=' * 65}")
    print(f"  {title}")
    print(f"{'=' * 65}")
    if df.empty:
        print("  ❌ No results found.")
        return
    for i, row in df.iterrows():
        name    = row.get("track_name", "Unknown")
        artist  = row.get("artists", "?")
        genre   = row.get("track_genre", "?")
        pop     = row.get("popularity", "?")
        score   = row.get("similarity_score", 0)
        print(f"  {i+1:>2}. {name:<35} | {artist:<25} | {genre:<15} | Pop: {pop:<3} | Score: {score:.4f}")
    print(f"{'=' * 65}\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI Modes
# ─────────────────────────────────────────────────────────────────────────────

def mode_eda(args):
    logger.info("🔍 Running Exploratory Data Analysis...")
    run_full_eda(CONFIG_PATH)


def mode_train(args):
    logger.info("🏋️  Training recommender...")
    artifacts = run_pipeline(CONFIG_PATH)
    rec = SpotifyRecommender(config_path=CONFIG_PATH)
    rec.fit(artifacts["df"], artifacts["feature_matrix"])
    rec.save("models/recommender.pkl")
    logger.info("✅ Model trained and saved.")


def mode_recommend(args):
    rec = load_or_train(CONFIG_PATH)
    method = args.method or "content"

    if method == "knn":
        results = rec.recommend_knn(args.track, n=args.n)
    elif method == "cluster":
        results = rec.recommend_from_cluster(args.track, n=args.n)
    else:
        results = rec.recommend(
            args.track,
            n              = args.n,
            same_genre     = args.same_genre,
            exclude_artist = args.exclude_artist
        )

    print_recommendations(results, title=f"Top {args.n} Recommendations for '{args.track}' [{method}]")

    if args.save_output:
        os.makedirs("outputs", exist_ok=True)
        out = f"outputs/recs_{args.track.replace(' ', '_')}.csv"
        results.to_csv(out, index=False)
        logger.info(f"💾 Saved to: {out}")


def mode_mood(args):
    rec = load_or_train(CONFIG_PATH)
    logger.info(f"😊 Mood-based recommendations: {args.mood}")
    results = rec.recommend_by_mood(args.mood, n=args.n, genre=args.genre)
    print_recommendations(results, title=f"Top {args.n} '{args.mood}' Tracks")


def mode_playlist(args):
    rec   = load_or_train(CONFIG_PATH)
    seeds = [s.strip() for s in args.seeds.split(",")]
    logger.info(f"🎶 Generating playlist from {len(seeds)} seed tracks...")
    playlist = rec.generate_playlist(seeds, n_per_seed=args.n_per_seed)
    print_recommendations(playlist, title=f"Generated Playlist from: {seeds}")

    if args.save_output:
        os.makedirs("outputs", exist_ok=True)
        out = "outputs/generated_playlist.csv"
        playlist.to_csv(out, index=False)
        logger.info(f"💾 Playlist saved to: {out}")


def mode_evaluate(args):
    rec = load_or_train(CONFIG_PATH)

    if args.batch:
        seeds   = [s.strip() for s in args.batch.split(",")]
        eval_df = batch_evaluate(rec, seeds, n=args.n, method=args.method or "content")
        print("\n📊 Batch Evaluation Summary:")
        print(eval_df.to_string(index=False))
        plot_evaluation_summary(eval_df)
    else:
        evaluate_recommendations(rec, args.track, n=args.n, method=args.method or "content")


def mode_search(args):
    rec     = load_or_train(CONFIG_PATH)
    results = rec.search_track(args.query, top_k=10)
    print(f"\n🔍 Search results for '{args.query}':")
    print(results.to_string(index=False))


def mode_info(args):
    rec  = load_or_train(CONFIG_PATH)
    info = rec.get_track_info(args.track)
    if info is not None:
        print(f"\n🎵 Track Info: '{args.track}'")
        print(info.to_string())
    print(f"\n📋 Available Moods  : {rec.available_moods()}")
    print(f"📋 Available Genres : {len(rec.available_genres())} genres")


# ─────────────────────────────────────────────────────────────────────────────
# CLI Parser
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="🎵 Spotify Track Recommender System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    p.add_argument("--mode", required=True,
                   choices=["eda", "train", "recommend", "mood", "playlist", "evaluate", "search", "info"],
                   help="Operation mode")

    # Shared
    p.add_argument("--n",      type=int, default=10,   help="Number of recommendations")
    p.add_argument("--method", type=str, default=None, help="Similarity method: content|knn|cluster")

    # Recommend
    p.add_argument("--track",          type=str, help="Seed track name")
    p.add_argument("--same_genre",     action="store_true", help="Filter to same genre")
    p.add_argument("--exclude_artist", action="store_true", help="Exclude same artist")
    p.add_argument("--save_output",    action="store_true", help="Save results to CSV")

    # Mood
    p.add_argument("--mood",  type=str, help="Mood: happy|sad|energetic|calm|party|focus|romantic|aggressive")
    p.add_argument("--genre", type=str, help="Filter by genre (optional)")

    # Playlist
    p.add_argument("--seeds",      type=str, help="Comma-separated seed tracks")
    p.add_argument("--n_per_seed", type=int, default=5, help="Recs per seed track")

    # Evaluate
    p.add_argument("--batch", type=str, help="Comma-separated tracks for batch evaluation")

    # Search
    p.add_argument("--query", type=str, help="Search query")

    return p


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = build_parser()
    args   = parser.parse_args()

    mode_map = {
        "eda"      : mode_eda,
        "train"    : mode_train,
        "recommend": mode_recommend,
        "mood"     : mode_mood,
        "playlist" : mode_playlist,
        "evaluate" : mode_evaluate,
        "search"   : mode_search,
        "info"     : mode_info,
    }

    handler = mode_map.get(args.mode)
    if handler:
        handler(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
