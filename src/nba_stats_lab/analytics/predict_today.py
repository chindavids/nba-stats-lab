import datetime
import json
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
from rich.console import Console
from xgboost import XGBRegressor

from nba_stats_lab.analytics.feature_extraction import (
    get_daily_features,
    probability_over_line,
)
from nba_stats_lab.analytics.ml_pipeline import predict_sigma
from nba_stats_lab.config import LINES_HISTORY_PATH, MODELS_DIR

console = Console()


def _log_market_lines(df_out: pd.DataFrame):
    """Appends evaluated Pick6 market lines to data/lines_history.csv for future ROI backtests."""
    if df_out.empty:
        return
    LINES_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    header = not LINES_HISTORY_PATH.exists()
    df_out.to_csv(LINES_HISTORY_PATH, mode="a", header=header, index=False)


def predict_slate(
    target_date: Optional[str] = None,
    stat: str = "pts",
    lines_csv: Optional[str] = None,
    top_n: int = 25,
    min_minutes: float = 15.0,
    min_games: int = 5,
) -> pd.DataFrame:
    date_str = target_date or datetime.date.today().strftime("%Y%m%d")
    meta_path = MODELS_DIR / f"nba_{stat}_meta.json"
    proj_path = MODELS_DIR / f"nba_{stat}_proj.json"
    min_path = MODELS_DIR / "nba_minutes_proj.json"

    if not meta_path.exists() or not proj_path.exists() or not min_path.exists():
        console.print(f"[red]Missing trained models for '{stat}' in {MODELS_DIR}. Run --train first.[/red]")
        return pd.DataFrame()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    df = get_daily_features(date_str, stats=[stat])
    if df.empty:
        console.print(f"[yellow]No games/players found for {date_str}.[/yellow]")
        return pd.DataFrame()

    min_model = XGBRegressor()
    min_model.load_model(str(min_path))
    df["pred_min"] = np.clip(min_model.predict(df[meta["min_feature_cols"]]), 0.0, 48.0)

    proj_model = XGBRegressor()
    proj_model.load_model(str(proj_path))
    preds = np.maximum(0.0, proj_model.predict(df[meta["feature_cols"]]))
    sigmas = predict_sigma(meta, preds)

    df["projected"] = np.round(preds, 2)
    raw_col = f"{stat}_raw_mean"
    df["line"] = df[raw_col] if raw_col in df.columns else df[f"{stat}_season_mean"]
    df["source"] = "season_avg"

    if lines_csv and Path(lines_csv).exists():
        lines_df = pd.read_csv(lines_csv)
        lines_df = lines_df[lines_df["stat"].str.lower() == stat.lower()].copy()
        if not lines_df.empty:
            lines_df["name_key"] = lines_df["player_name"].str.strip().str.lower()
            df["name_key"] = df["player_name"].str.strip().str.lower()
            df = df.merge(lines_df[["name_key", "line"]].rename(columns={"line": "market_line"}), on="name_key", how="inner")
            df["line"] = df["market_line"].astype(float)
            df["source"] = "market"
            preds = df["projected"].to_numpy(dtype=np.float64)
            sigmas = predict_sigma(meta, preds)
    else:
        # Filter out deep-bench / low-sample players whose averages are noisy or unoffered on Pick6
        eligible = (df["pred_min"] >= min_minutes) & (df[f"{stat}_season_games"] >= min_games)
        df = df[eligible].copy()
        if df.empty:
            console.print(f"[yellow]No rotation players matched min_minutes>={min_minutes} on {date_str}.[/yellow]")
            return pd.DataFrame()
        preds = df["projected"].to_numpy(dtype=np.float64)
        sigmas = predict_sigma(meta, preds)

    df["p_over"] = [
        round(
            probability_over_line(
                stat,
                float(preds_i),
                float(line_i),
                float(sig_i),
                meta.get("nb_alpha"),
            ),
            4,
        )
        for preds_i, line_i, sig_i in zip(df["projected"], df["line"], sigmas)
    ]
    df["p_under"] = np.round(1.0 - df["p_over"], 4)
    df["edge"] = np.round(df["projected"] - df["line"], 2)
    df["best_side"] = np.where(df["p_over"] >= 0.5, "OVER", "UNDER")
    df["confidence"] = np.maximum(df["p_over"], df["p_under"])
    df["stat"] = stat

    out = df[
        [
            "game_date",
            "player_name",
            "position_group",
            "stat",
            "pred_min",
            "projected",
            "line",
            "edge",
            "p_over",
            "p_under",
            "best_side",
            "confidence",
            "source",
        ]
    ].sort_values("confidence", ascending=False)

    if lines_csv:
        _log_market_lines(out)

    console.print(f"\n[bold green]Top {stat.upper()} Prop Picks for {date_str}:[/bold green]")
    console.print(out.head(top_n).to_string(index=False))
    return out
