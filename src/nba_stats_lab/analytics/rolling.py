import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple


def shrink_mean(
    values_sum: float, n: float, prior: float, strength: float
) -> float:
    """Empirical Bayes shrinkage of a sample mean toward a prior mean."""
    if n <= 0:
        return float(prior)
    return float((values_sum + strength * prior) / (n + strength))


def compute_prior_season_league_priors(
    df_pgl: pd.DataFrame, target_stats: list[str]
) -> Dict[Tuple[int, str, str], Tuple[float, float, float]]:
    """
    Computes per-(season_year, pos_group, stat) league priors (mean, std, per_min_rate)
    using strictly prior season data (season_year - 1). For the earliest season available,
    falls back to that season's positional defaults? No: returns empty for earliest season
    so caller falls back cleanly to safe neutral constants without lookahead leakage.
    """
    priors: Dict[Tuple[int, str, str], Tuple[float, float, float]] = {}
    if df_pgl.empty:
        return priors

    active = df_pgl[(~df_pgl["dnp"]) & (df_pgl["minutes"] >= 5.0)].copy()
    seasons = sorted(active["season_year"].unique())
    if not seasons:
        return priors

    for cur_s in seasons:
        prev_seasons = [s for s in seasons if s < cur_s]
        if not prev_seasons:
            continue
        prev = active[active["season_year"] == prev_seasons[-1]]
        if prev.empty:
            continue
        total_min_all = float(prev["minutes"].sum())
        for stat in target_stats:
            if stat not in prev.columns:
                continue
            all_mean = float(prev[stat].mean())
            all_std = float(prev[stat].std(ddof=0) or 1.0)
            all_pm = float(prev[stat].sum()) / total_min_all if total_min_all > 0 else 0.0
            priors[(int(cur_s), "ALL", stat)] = (all_mean, all_std, all_pm)
            for pg, grp in prev.groupby("position_group"):
                if len(grp) < 50:
                    continue
                g_min = float(grp["minutes"].sum())
                g_mean = float(grp[stat].mean())
                g_std = float(grp[stat].std(ddof=0) or all_std)
                g_pm = float(grp[stat].sum()) / g_min if g_min > 0 else all_pm
                priors[(int(cur_s), str(pg), stat)] = (g_mean, g_std, g_pm)
    return priors


def build_player_rolling_view(df_pgl: pd.DataFrame, player_id: int, season_year: int, before_date: str) -> pd.DataFrame:
    """Convenience summary table (Last 5 / 10 / 20 / Season) for CLI and Streamlit."""
    sub = df_pgl[
        (df_pgl["player_id"] == player_id)
        & (df_pgl["season_year"] == season_year)
        & (df_pgl["game_date"] < before_date)
        & (~df_pgl["dnp"])
    ].sort_values(["game_date", "game_id"])
    if sub.empty:
        return pd.DataFrame()

    rows = []
    cols = [c for c in ("minutes", "pts", "reb", "ast", "fg3m", "stl", "blk", "tov", "pra", "dk_pts") if c in sub.columns]
    for label, win in (("Last 5", 5), ("Last 10", 10), ("Last 20", 20), ("Season", len(sub))):
        w = sub.tail(win)
        entry = {"Split": label, "G": len(w)}
        for c in cols:
            entry[c.upper()] = round(float(w[c].mean()), 2)
        rows.append(entry)
    return pd.DataFrame(rows)
