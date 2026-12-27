import numpy as np
import pandas as pd
from typing import Dict, Tuple


def build_lagged_team_missing_min_index(
    df_pgl: pd.DataFrame,
) -> Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]]:
    """
    Computes lagged rotation minutes missing from each team's games WITHOUT same-game
    post-hoc DNP leakage. Uses each DNP player's prior rolling season average minutes.
    Keyed by (team_id, season_year) -> (game_dates, missing_minutes_by_game).
    """
    if df_pgl.empty:
        return {}

    df = df_pgl.sort_values(["player_id", "season_year", "game_date", "game_id"]).copy()
    # Prior season-to-date average minutes for each player before each game
    df["active_min"] = np.where(~df["dnp"], df["minutes"], np.nan)
    df["prior_avg_min"] = (
        df.groupby(["player_id", "season_year"])["active_min"]
        .transform(lambda s: s.expanding().mean().shift(1))
        .fillna(0.0)
    )
    df["dnp_missing_min"] = np.where(df["dnp"], df["prior_avg_min"], 0.0)

    team_game = (
        df.groupby(["team_id", "season_year", "game_date", "game_id"], as_index=False)
        .agg(missing_min=("dnp_missing_min", "sum"))
        .sort_values(["team_id", "season_year", "game_date", "game_id"])
    )

    out: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    for key, g in team_game.groupby(["team_id", "season_year"]):
        out[(int(key[0]), int(key[1]))] = (
            g["game_date"].to_numpy(),
            g["missing_min"].to_numpy(dtype=np.float64),
        )
    return out


def lookup_lagged_missing_min(
    index: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]],
    team_id: int,
    season_year: int,
    before_date: str,
) -> float:
    """Returns missing rotation minutes from the team's most recent game strictly before before_date."""
    entry = index.get((int(team_id), int(season_year)))
    if entry is None:
        return 0.0
    dates, vals = entry
    idx = int(np.searchsorted(dates, before_date, side="left")) - 1
    if idx < 0:
        return 0.0
    return float(vals[idx])
