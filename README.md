# nba-stats-lab

NBA stats ingestion and player-prop / DraftKings DFS analytics pipeline modeled on `mlb-stats-lab`.

## WSL Ubuntu Setup

```bash
cd /mnt/c/Users/dschi/OneDrive/Documents/Scripts/sports_stats/nba-stats-lab
python3 -m venv venv
source venv/bin/activate
pip install -e .
```

### Recommended Native Ext4 SQLite Path

Avoid storing SQLite on OneDrive/DrvFs for performance and file-locking safety:

```bash
mkdir -p ~/nba_stats_data
cp .env.example .env
# Edit .env so DATABASE_URL points to sqlite:////home/<your_wsl_user>/nba_stats_data/nba_stats.db
```

## Quick Start

```bash
# 1. Initialize database
python -m nba_stats_lab.cli init-db

# 2. Ingest teams and current rosters
python -m nba_stats_lab.cli ingest teams
python -m nba_stats_lab.cli ingest rosters

# 3. Capture a real ESPN NBA /summary sample fixture (verifies parser layout)
python -m nba_stats_lab.cli ingest fixture --season 2026

# 4. Backfill recent seasons first (2024-2027), then older (2018-2023)
python -m nba_stats_lab.cli ingest games --season 2026
python -m nba_stats_lab.cli ingest boxscores --season 2026

# 5. Build Parquet dataset & train models
python -m nba_stats_lab.analytics.ml_pipeline --build --start 20231024 --end 20270630
python -m nba_stats_lab.analytics.ml_pipeline --train --stat all

# 6. Predict today's slate (or evaluate custom Pick6 lines CSV)
python -m nba_stats_lab.cli predict --stat pts --date 20260301
python -m nba_stats_lab.cli predict --stat pts --lines data/pick6_lines.csv

# 7. Launch Streamlit dashboard
streamlit run app.py
```

See [docs/PLAN.md](docs/PLAN.md) for the full checklist and handoff notes.
