# ============================================================
#  🎵 Spotify Track Recommender — Makefile
#  Usage: make <target>
# ============================================================

PYTHON     = uv run python
MAIN       = main.py
TRACK      ?= Blinding Lights
MOOD       ?= happy
N          ?= 10
METHOD     ?= content
SEEDS      ?= Blinding Lights,Shape of You,Levitating
QUERY      ?= blinding
BATCH      ?= Blinding Lights,Shape of You,Levitating,Stay

.DEFAULT_GOAL := help

# ── Help ──────────────────────────────────────────────────────
help:
	@echo ""
	@echo "  🎵 Spotify Track Recommender"
	@echo "  =============================="
	@echo ""
	@echo "  Setup"
	@echo "    make install          Install all dependencies via uv"
	@echo ""
	@echo "  Pipeline"
	@echo "    make eda              Run exploratory data analysis"
	@echo "    make train            Train & save the recommender model"
	@echo "    make run              EDA + Train in one shot"
	@echo ""
	@echo "  Recommendations"
	@echo "    make recommend        Content-based (default: '$(TRACK)')"
	@echo "    make recommend-knn    KNN-based recommendations"
	@echo "    make recommend-cluster Cluster-based recommendations"
	@echo "    make recommend-genre  Same genre only"
	@echo "    make recommend-save   Recommend + save CSV to outputs/"
	@echo ""
	@echo "  Mood & Playlist"
	@echo "    make mood             Mood-based recs  (default: $(MOOD))"
	@echo "    make playlist         Playlist from multiple seeds"
	@echo ""
	@echo "  Evaluation"
	@echo "    make evaluate         Evaluate single track"
	@echo "    make evaluate-batch   Batch evaluate multiple tracks"
	@echo ""
	@echo "  Utilities"
	@echo "    make search           Search tracks by name"
	@echo "    make info             Track info + system stats"
	@echo "    make clean            Remove model + processed data"
	@echo "    make clean-all        Remove everything generated"
	@echo ""
	@echo "  Override defaults:"
	@echo "    make recommend TRACK='Shape of You' N=15"
	@echo "    make mood MOOD=party N=20"
	@echo "    make playlist SEEDS='Hotel California,Bohemian Rhapsody'"
	@echo ""

# ── Setup ─────────────────────────────────────────────────────
install:
	@echo "📦 Installing dependencies..."
	uv sync

# ── Pipeline ──────────────────────────────────────────────────
eda:
	@echo "🔍 Running EDA..."
	$(PYTHON) $(MAIN) --mode eda

train:
	@echo "🏋️  Training recommender model..."
	$(PYTHON) $(MAIN) --mode train

run: eda train
	@echo "✅ Full pipeline complete!"

# ── Recommendations ───────────────────────────────────────────
recommend:
	@echo "🎵 Content-based recommendations for: '$(TRACK)'"
	$(PYTHON) $(MAIN) --mode recommend --track "$(TRACK)" --n $(N) --method content

recommend-knn:
	@echo "🎵 KNN-based recommendations for: '$(TRACK)'"
	$(PYTHON) $(MAIN) --mode recommend --track "$(TRACK)" --n $(N) --method knn

recommend-cluster:
	@echo "🎵 Cluster-based recommendations for: '$(TRACK)'"
	$(PYTHON) $(MAIN) --mode recommend --track "$(TRACK)" --n $(N) --method cluster

recommend-genre:
	@echo "🎵 Same-genre recommendations for: '$(TRACK)'"
	$(PYTHON) $(MAIN) --mode recommend --track "$(TRACK)" --n $(N) --same_genre

recommend-save:
	@echo "🎵 Recommending + saving CSV for: '$(TRACK)'"
	$(PYTHON) $(MAIN) --mode recommend --track "$(TRACK)" --n $(N) --save_output

# ── Mood & Playlist ───────────────────────────────────────────
mood:
	@echo "😊 Mood-based recommendations: $(MOOD)"
	$(PYTHON) $(MAIN) --mode mood --mood $(MOOD) --n $(N)

mood-happy:
	$(PYTHON) $(MAIN) --mode mood --mood happy --n $(N)

mood-sad:
	$(PYTHON) $(MAIN) --mode mood --mood sad --n $(N)

mood-party:
	$(PYTHON) $(MAIN) --mode mood --mood party --n $(N)

mood-calm:
	$(PYTHON) $(MAIN) --mode mood --mood calm --n $(N)

mood-focus:
	$(PYTHON) $(MAIN) --mode mood --mood focus --n $(N)

mood-energetic:
	$(PYTHON) $(MAIN) --mode mood --mood energetic --n $(N)

mood-romantic:
	$(PYTHON) $(MAIN) --mode mood --mood romantic --n $(N)

mood-aggressive:
	$(PYTHON) $(MAIN) --mode mood --mood aggressive --n $(N)

playlist:
	@echo "🎶 Generating playlist from seeds: $(SEEDS)"
	$(PYTHON) $(MAIN) --mode playlist --seeds "$(SEEDS)" --n_per_seed 5 --save_output

# ── Evaluation ────────────────────────────────────────────────
evaluate:
	@echo "📊 Evaluating recommendations for: '$(TRACK)'"
	$(PYTHON) $(MAIN) --mode evaluate --track "$(TRACK)" --n $(N) --method $(METHOD)

evaluate-batch:
	@echo "📊 Batch evaluation for: $(BATCH)"
	$(PYTHON) $(MAIN) --mode evaluate --batch "$(BATCH)" --n $(N) --method $(METHOD)

# ── Utilities ─────────────────────────────────────────────────
search:
	@echo "🔍 Searching for: '$(QUERY)'"
	$(PYTHON) $(MAIN) --mode search --query "$(QUERY)"

info:
	@echo "ℹ️  Track info for: '$(TRACK)'"
	$(PYTHON) $(MAIN) --mode info --track "$(TRACK)"

# ── Clean ─────────────────────────────────────────────────────
clean:
	@echo "🧹 Removing model and processed data..."
	rm -rf models/recommender.pkl
	rm -rf data/processed/

clean-all: clean
	@echo "🧹 Removing all generated outputs..."
	rm -rf outputs/*.png
	rm -rf outputs/*.csv
	rm -rf outputs/*.log
	@echo "✅ Clean complete."

# ── Phony targets ─────────────────────────────────────────────
.PHONY: help install eda train run \
        recommend recommend-knn recommend-cluster recommend-genre recommend-save \
        mood mood-happy mood-sad mood-party mood-calm mood-focus \
        mood-energetic mood-romantic mood-aggressive \
        playlist evaluate evaluate-batch search info \
        clean clean-all