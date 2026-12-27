import numpy as np
import pandas as pd
from typing import Dict, Tuple


def build_team_defense_index(df_tgs: pd.DataFrame) -> Dict[Tuple[int, int], dict]:
    """
    Builds per-(team_id, season_year) cumulative and rolling arrays for pace, def_rtg,
    and stats allowed (computed from opponent's TeamGameStats rows).
    """
    if df_tgs.empty:
        return {}

    # Pair each team row with its opponent's row in the same game to get exact allowed counts
    opp_cols = ["game_id", "team_id", "pts", "reb", "ast", "fg3m", "stl", "blk", "tov"]
    opp = df_tgs[opp_cols].rename(
        columns={
            "team_id": "opponent_team_id",
            "pts": "opp_pts_a",
            "reb": "opp_reb_a",
            "ast": "opp_ast_a",
            "fg3m": "opp_fg3m_a",
            "stl": "opp_stl_a",
            "blk": "opp_blk_a",
            "tov": "opp_tov_a",
        }
    )
    merged = df_tgs.merge(opp, on=["game_id", "opponent_team_id"], how="left")
    merged = merged.sort_values(["team_id", "season_year", "game_date", "game_id"])

    index: Dict[Tuple[int, int], dict] = {}
    for key, g in merged.groupby(["team_id", "season_year"]):
        entry = {
            "dates": g["game_date"].to_numpy(),
            "pace": g["pace"].to_numpy(dtype=np.float64),
            "def_rtg": g["def_rtg"].to_numpy(dtype=np.float64),
        }
        for st in ("pts", "reb", "ast", "fg3m", "stl", "blk", "tov"):
            entry[f"{st}_a"] = g[f"opp_{st}_a"].fillna(0.0).to_numpy(dtype=np.float64)
        index[(int(key[0]), int(key[1]))] = entry
    return index


def build_dvp_index(
    df_pgl: pd.DataFrame, target_stats: list[str]
) -> Dict[Tuple[int, int, str], dict]:
    """
    Builds Defense-vs-Position (DvP) index keyed by (opponent_team_id, season_year, position_group)
    containing per-game totals allowed to that position group.
    """
    active = df_pgl[(~df_pgl["dnp"]) & (df_pgl["position_group"].notna())].copy()
    if active.empty:
        return {}

    agg_dict = {st: (st, "sum") for st in target_stats if st in active.columns}
    agg_dict["cnt"] = ("player_id", "count")

    dvp = (
        active.groupby(
            ["opponent_team_id", "season_year", "position_group", "game_date", "game_id"],
            as_index=False,
        )
        .agg(**agg_dict)
        .sort_values(["opponent_team_id", "season_year", "position_group", "game_date", "game_id"])
    )

    index: Dict[Tuple[int, int, str], dict] = {}
    for key, g in dvp.groupby(["opponent_team_id", "season_year", "position_group"]):
        entry = {
            "dates": g["game_date"].to_numpy(),
            "cum_cnt": np.cumsum(g["cnt"].to_numpy(dtype=np.float64)),
        }
        for st in target_stats:
            if st in g.columns:
                entry[f"cum_{st}"] = np.cumsum(g[st].to_numpy(dtype=np.float64))
        index[(int(key[0]), int(key[1]), str(key[2]))] = entry
    return index
