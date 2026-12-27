import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
env_path = ROOT_DIR / ".env"
load_dotenv(dotenv_path=env_path)

DEFAULT_DB_PATH = ROOT_DIR / "data" / "nba_stats.db"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH}")
ESPN_REQUEST_DELAY_SEC = float(os.getenv("ESPN_REQUEST_DELAY_SEC", "0.5"))
ESPN_CONCURRENCY = int(os.getenv("ESPN_CONCURRENCY", "4"))

_seasons_str = os.getenv(
    "SEASONS",
    "2018,2019,2020,2021,2022,2023,2024,2025,2026,2027",
)
SEASONS = [int(s.strip()) for s in _seasons_str.split(",") if s.strip()]

SEASON_TYPE = int(os.getenv("SEASON_TYPE", "2"))
SPORT = os.getenv("SPORT", "basketball")
LEAGUE = os.getenv("LEAGUE", "nba")

DATASET_PATH = ROOT_DIR / "data" / "nba_dataset.parquet"
LINES_HISTORY_PATH = ROOT_DIR / "data" / "lines_history.csv"
MODELS_DIR = ROOT_DIR / "models"

if DATABASE_URL.startswith("sqlite:///"):
    db_path = DATABASE_URL[len("sqlite:///") :]
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

(ROOT_DIR / "data").mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
