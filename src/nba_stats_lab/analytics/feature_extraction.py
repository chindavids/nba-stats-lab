from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.stats import nbinom, norm, poisson
from sqlalchemy import text

from nba_stats_lab.analytics.arena_factors import (
    arena_factor_for,
    build_empirical_arena_factors,
)
from nba_stats_lab.analytics.defense import build_dvp_index, build_team_defense_index
from nba_stats_lab.analytics.matchups import (
    build_lagged_team_missing_min_index,
    lookup_lagged_missing_min,
)
from nba_stats_lab.analytics.rolling import (
    compute_prior_season_league_priors,
    shrink_mean,
)
from nba_stats_lab.analytics.splits import compute_rest_features
from nba_stats_lab.db.session import engine
from nba_stats_lab.ingest.scoring import MODEL_TARGET_STATS, TARGET_STATS

# Default fallback priors used only when no prior season exists (e.g., earliest season 2018)
DEFAULT_STAT_PRIORS: Dict[str, Tuple[float, float, float]] = {
    # stat: (mean, std, per_min_rate)
    "minutes": (24.0, 9.0, 1.0),
    "pts": (11.0, 7.5, 0.45),
    "reb": (4.3, 3.2, 0.18),
    "ast": (2.5, 2.4, 0.10),
    "fg3m": (1.1, 1.3, 0.045),
    "stl": (0.75, 0.9, 0.03),
    "blk": (0.48, 0.8, 0.02),
    "tov": (1.35, 1.3, 0.055),
    "pra": (17.8, 10.5, 0.73),
    "pr": (15.3, 9.5, 0.63),
    "pa": (13.5, 8.8, 0.55),
    "ra": (6.8, 4.6, 0.28),
    "dk_pts": (22.5, 13.0, 0.92),
}

COMMON_FEATURE_COLS = [
    "is_home",
    "is_starter_rate_l10",
    "rest_days",
    "is_b2b",
    "games_last_7d",
    "altitude_ft",
    "min_season",
    "min_l5",
    "min_l10",
    "min_l20",
    "min_std_l10",
    "usage_proxy_l10",
    "fg_pct_l10",
    "fg3_pct_l10",
    "ft_pct_l10",
    "opp_pace",
    "opp_def_rtg",
    "lagged_team_missing_min",
    "opp_missing_def_min_lagged",
]

META_COLS = [
    "game_id",
    "game_date",
    "season_year",
    "player_id",
    "player_name",
    "team_id",
    "opponent_team_id",
    "position_group",
]


def stat_feature_cols(stat: str, include_pred_min: bool = True) -> List[str]:
    """Returns exact ordered feature column names for a target stat."""
    cols = list(COMMON_FEATURE_COLS)
    if stat == "minutes":
        return cols
    if include_pred_min:
        cols.append("pred_min")
    cols.extend(
        [
            f"{stat}_season_mean",
            f"{stat}_season_games",
            f"{stat}_season_std",
            f"{stat}_l5_mean",
            f"{stat}_l10_mean",
            f"{stat}_l20_mean",
            f"{stat}_per_min_l10",
            f"{stat}_per_min_season",
            f"{stat}_home_away_split",
            f"{stat}_over_avg_rate_l20",
            f"{stat}_arena_factor",
            f"{stat}_opp_allowed",
            f"{stat}_dvp_allowed",
            f"{stat}_vs_opp_mean",
            f"{stat}_vs_opp_games",
        ]
    )
    return cols


def probability_over_line(
    stat: str,
    mu: float,
    line: float,
    sigma: float,
    nb_alpha: Optional[float] = None,
) -> float:
    """
    Computes calibrated P(Y >= line) using the stat's configured distribution:
      - low_count / count -> Negative Binomial (or Poisson if alpha <= 1e-6) with continuity correction
      - continuous / combo / dfs -> Normal(mu, sigma)
    """
    spec = TARGET_STATS.get(stat, {"distribution": "normal"})
    dist = spec["distribution"]
    mu_safe = max(1e-4, float(mu))

    if dist == "negbin":
        threshold = int(np.ceil(line))
        if threshold <= 0:
            return 1.0
        alpha = float(nb_alpha or 0.0)
        if alpha <= 1e-6:
            return float(poisson.sf(threshold - 1, mu_safe))
        # NegBin parameterization: mean = mu, var = mu + alpha * mu^2
        r = 1.0 / alpha
        p = r / (r + mu_safe)
        return float(nbinom.sf(threshold - 1, r, p))

    sigma_safe = max(0.5, float(sigma))
    return float(norm.sf(line, loc=mu_safe, scale=sigma_safe))


def load_regular_season_tables(seasons: List[int]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Bulk-loads regular-season PlayerGameLog + TeamGameStats with clean single-table queries
    and merges in pandas (avoiding slow SQL ORDER BY joins).
    """
    s_list = ", ".join(str(int(s)) for s in sorted(set(seasons)))

    games_sql = f"""
        SELECT
            g.espn_id AS game_id,
            g.date AS game_date,
            g.season_year,
            g.venue_id,
            g.home_team_id,
            g.away_team_id,
            g.spread,
            g.over_under,
            COALESCE(v.altitude_ft, 500.0) AS altitude_ft
        FROM games g
        LEFT JOIN venues v ON g.venue_id = v.espn_id
        WHERE g.season_year IN ({s_list})
          AND g.season_type = 2
          AND g.status = 'STATUS_FINAL'
    """
    df_games = pd.read_sql(text(games_sql), engine)

    players_sql = """
        SELECT espn_id AS player_id, full_name AS player_name, COALESCE(position_group, 'ALL') AS position_group
        FROM players
    """
    df_players = pd.read_sql(text(players_sql), engine)

    pgl_sql = f"""
        SELECT pgl.*
        FROM player_game_logs pgl
        JOIN games g ON pgl.game_id = g.espn_id
        WHERE g.season_year IN ({s_list})
          AND g.season_type = 2
    """
    df_pgl = pd.read_sql(text(pgl_sql), engine)

    tgs_sql = f"""
        SELECT tgs.*
        FROM team_game_stats tgs
        JOIN games g ON tgs.game_id = g.espn_id
        WHERE g.season_year IN ({s_list})
          AND g.season_type = 2
    """
    df_tgs = pd.read_sql(text(tgs_sql), engine)

    if not df_pgl.empty:
        df_pgl = (
            df_pgl.merge(df_games, on="game_id", how="inner")
            .merge(df_players, on="player_id", how="left")
            .sort_values(["game_date", "game_id", "player_id"])
            .reset_index(drop=True)
        )
        df_pgl["position_group"] = df_pgl["position_group"].fillna("ALL")
        df_pgl["dnp"] = df_pgl["dnp"].astype(bool)
        df_pgl["is_home"] = df_pgl["is_home"].astype(bool)
        df_pgl["started"] = df_pgl["started"].astype(bool)

    if not df_tgs.empty:
        df_tgs = (
            df_tgs.merge(
                df_games[["game_id", "game_date", "season_year"]],
                on="game_id",
                how="inner",
            )
            .sort_values(["game_date", "game_id", "team_id"])
            .reset_index(drop=True)
        )

    return df_pgl, df_tgs


def build_feature_matrix(
    df_pgl: pd.DataFrame,
    df_tgs: pd.DataFrame,
    target_rows: pd.DataFrame,
    stats: Optional[List[str]] = None,
    arena_factors: Optional[Dict] = None,
) -> pd.DataFrame:
    """
    Vectorized, strictly leak-free (< game_date) feature builder shared by BOTH
    `ml_pipeline.build_dataset` and `get_daily_features` (guaranteed train/serve parity).
    """
    stat_list = stats or list(MODEL_TARGET_STATS)
    all_needed = sorted(set(stat_list + ["minutes"]))

    if arena_factors is None:
        seasons = sorted(target_rows["season_year"].unique().tolist())
        arena_factors = build_empirical_arena_factors(seasons)

    priors = compute_prior_season_league_priors(df_pgl, all_needed)
    def_index = build_team_defense_index(df_tgs)
    dvp_index = build_dvp_index(df_pgl, all_needed)
    missing_min_index = build_lagged_team_missing_min_index(df_pgl)

    # Index team schedule dates for rest / B2B
    team_dates_index: Dict[int, np.ndarray] = {}
    if not df_tgs.empty:
        for tid, g in df_tgs.sort_values("game_date").groupby("team_id"):
            team_dates_index[int(tid)] = g["game_date"].unique()

    # Active player game logs (exclude DNP) for rolling & season stats
    active = df_pgl[(~df_pgl["dnp"]) & (df_pgl["minutes"] > 0)].sort_values(
        ["player_id", "season_year", "game_date", "game_id"]
    )
    player_season_index: Dict[Tuple[int, int], dict] = {}
    for (pid, sy), g in active.groupby(["player_id", "season_year"]):
        mins = g["minutes"].to_numpy(dtype=np.float64)
        valid_rate = mins >= 5.0
        entry = {
            "dates": g["game_date"].to_numpy(),
            "is_home": g["is_home"].to_numpy(dtype=np.int8),
            "started": g["started"].to_numpy(dtype=np.float64),
            "minutes": mins,
            "valid_rate": valid_rate,
            "fga": g["fga"].to_numpy(dtype=np.float64),
            "fgm": g["fgm"].to_numpy(dtype=np.float64),
            "fg3a": g["fg3a"].to_numpy(dtype=np.float64),
            "fg3m": g["fg3m"].to_numpy(dtype=np.float64),
            "fta": g["fta"].to_numpy(dtype=np.float64),
            "ftm": g["ftm"].to_numpy(dtype=np.float64),
            "tov": g["tov"].to_numpy(dtype=np.float64),
        }
        for st in all_needed:
            entry[st] = g[st].to_numpy(dtype=np.float64)
        player_season_index[(int(pid), int(sy))] = entry

    # Player-vs-opponent history (across all loaded seasons strictly before game_date)
    vs_opp_index: Dict[Tuple[int, int], dict] = {}
    for (pid, oid), g in active.sort_values("game_date").groupby(
        ["player_id", "opponent_team_id"]
    ):
        entry = {"dates": g["game_date"].to_numpy()}
        for st in all_needed:
            entry[st] = g[st].to_numpy(dtype=np.float64)
        vs_opp_index[(int(pid), int(oid))] = entry

    def _get_prior(sy: int, pg: str, st: str) -> Tuple[float, float, float]:
        val = priors.get((sy, pg, st)) or priors.get((sy, "ALL", st))
        return val if val is not None else DEFAULT_STAT_PRIORS[st]

    out_records = []
    for row in target_rows.itertuples(index=False):
        date_str = str(row.game_date)
        sy = int(row.season_year)
        pid = int(row.player_id)
        tid = int(row.team_id)
        oid = int(row.opponent_team_id)
        pg = str(row.position_group or "ALL")
        is_home = 1 if bool(row.is_home) else 0
        venue_id = int(row.venue_id) if pd.notna(row.venue_id) else None
        home_tid = int(row.home_team_id)
        altitude = float(row.altitude_ft) if pd.notna(row.altitude_ft) else 500.0

        t_dates = team_dates_index.get(tid, np.array([], dtype=object))
        rest_days, is_b2b, g7 = compute_rest_features(t_dates, date_str)

        lag_miss_team = lookup_lagged_missing_min(missing_min_index, tid, sy, date_str)
        lag_miss_opp = lookup_lagged_missing_min(missing_min_index, oid, sy, date_str)

        # Opponent team pace / def_rtg (last 15 games blended with season)
        opp_pace = 100.0
        opp_def_rtg = 113.0
        d_entry = def_index.get((oid, sy))
        d_end = 0
        if d_entry is not None:
            d_end = int(np.searchsorted(d_entry["dates"], date_str, side="left"))
            if d_end > 0:
                s15 = max(0, d_end - 15)
                opp_pace = shrink_mean(float(d_entry["pace"][s15:d_end].sum()), d_end - s15, 100.0, 5.0)
                opp_def_rtg = shrink_mean(float(d_entry["def_rtg"][s15:d_end].sum()), d_end - s15, 113.0, 5.0)

        p_entry = player_season_index.get((pid, sy))
        p_end = 0
        if p_entry is not None:
            p_end = int(np.searchsorted(p_entry["dates"], date_str, side="left"))

        min_prior_mean, min_prior_std, _ = _get_prior(sy, pg, "minutes")
        if p_end > 0:
            mins = p_entry["minutes"][:p_end]
            started_arr = p_entry["started"][:p_end]
            min_season = shrink_mean(float(mins.sum()), p_end, min_prior_mean, 10.0)
            min_l5 = shrink_mean(float(mins[-5:].sum()), min(5, p_end), min_season, 3.0)
            min_l10 = shrink_mean(float(mins[-10:].sum()), min(10, p_end), min_season, 5.0)
            min_l20 = shrink_mean(float(mins[-20:].sum()), min(20, p_end), min_season, 8.0)
            min_std_l10 = float(np.std(mins[-10:])) if p_end >= 2 else min_prior_std
            is_starter_rate_l10 = float(started_arr[-10:].mean())

            l10_min = float(mins[-10:].sum())
            fga10 = float(p_entry["fga"][:p_end][-10:].sum())
            fgm10 = float(p_entry["fgm"][:p_end][-10:].sum())
            fg3a10 = float(p_entry["fg3a"][:p_end][-10:].sum())
            fg3m10 = float(p_entry["fg3m"][:p_end][-10:].sum())
            fta10 = float(p_entry["fta"][:p_end][-10:].sum())
            ftm10 = float(p_entry["ftm"][:p_end][-10:].sum())
            tov10 = float(p_entry["tov"][:p_end][-10:].sum())
            usage_l10 = (fga10 + 0.44 * fta10 + tov10) / l10_min if l10_min > 0 else 0.35
            fg_pct_l10 = shrink_mean(fgm10, fga10, 0.46, 30.0)
            fg3_pct_l10 = shrink_mean(fg3m10, fg3a10, 0.36, 20.0)
            ft_pct_l10 = shrink_mean(ftm10, fta10, 0.78, 15.0)
        else:
            min_season = min_l5 = min_l10 = min_l20 = min_prior_mean
            min_std_l10 = min_prior_std
            is_starter_rate_l10 = 0.0
            usage_l10 = 0.35
            fg_pct_l10, fg3_pct_l10, ft_pct_l10 = 0.46, 0.36, 0.78

        rec = {
            "game_id": int(row.game_id),
            "game_date": date_str,
            "season_year": sy,
            "player_id": pid,
            "player_name": getattr(row, "player_name", ""),
            "team_id": tid,
            "opponent_team_id": oid,
            "position_group": pg,
            "is_home": is_home,
            "is_starter_rate_l10": round(is_starter_rate_l10, 4),
            "rest_days": rest_days,
            "is_b2b": is_b2b,
            "games_last_7d": g7,
            "altitude_ft": altitude,
            "min_season": round(min_season, 4),
            "min_l5": round(min_l5, 4),
            "min_l10": round(min_l10, 4),
            "min_l20": round(min_l20, 4),
            "min_std_l10": round(min_std_l10, 4),
            "usage_proxy_l10": round(usage_l10, 4),
            "fg_pct_l10": round(fg_pct_l10, 4),
            "fg3_pct_l10": round(fg3_pct_l10, 4),
            "ft_pct_l10": round(ft_pct_l10, 4),
            "opp_pace": round(opp_pace, 4),
            "opp_def_rtg": round(opp_def_rtg, 4),
            "lagged_team_missing_min": round(lag_miss_team, 4),
            "opp_missing_def_min_lagged": round(lag_miss_opp, 4),
        }

        # Actual targets (present during training / backtesting)
        for st in all_needed:
            if hasattr(row, st):
                rec[f"target_{st}"] = float(getattr(row, st))

        dvp_entry = dvp_index.get((oid, sy, pg))
        dvp_end = (
            int(np.searchsorted(dvp_entry["dates"], date_str, side="left"))
            if dvp_entry is not None
            else 0
        )

        for st in stat_list:
            k_s = TARGET_STATS[st]["shrink_k"]
            prior_mean, prior_std, prior_pm = _get_prior(sy, pg, st)

            if p_end > 0:
                vals = p_entry[st][:p_end]
                mins = p_entry["minutes"][:p_end]
                valid = p_entry["valid_rate"][:p_end]
                homes = p_entry["is_home"][:p_end]

                s_mean = shrink_mean(float(vals.sum()), p_end, prior_mean, k_s)
                raw_mean = float(vals.mean())
                s_std = shrink_mean(
                    float(np.std(vals)) * p_end if p_end >= 2 else 0.0,
                    p_end if p_end >= 2 else 0.0,
                    prior_std,
                    10.0,
                )
                l5 = shrink_mean(float(vals[-5:].sum()), min(5, p_end), s_mean, 5.0)
                l10 = shrink_mean(float(vals[-10:].sum()), min(10, p_end), s_mean, 10.0)
                l20 = shrink_mean(float(vals[-20:].sum()), min(20, p_end), s_mean, 15.0)

                tot_v_min = float(mins[valid].sum())
                tot_v_val = float(vals[valid].sum())
                pm_season = shrink_mean(tot_v_val, tot_v_min, prior_pm, 120.0)

                l10_valid = valid[-10:]
                l10_min_v = float(mins[-10:][l10_valid].sum())
                l10_val_v = float(vals[-10:][l10_valid].sum())
                pm_l10 = shrink_mean(l10_val_v, l10_min_v, pm_season, 80.0)

                ha_mask = homes == is_home
                ha_n = int(ha_mask.sum())
                ha_split = shrink_mean(float(vals[ha_mask].sum()), ha_n, s_mean, 15.0)

                over_avg_l20 = float((vals[-20:] >= s_mean).mean())
            else:
                s_mean = l5 = l10 = l20 = ha_split = prior_mean
                raw_mean = prior_mean
                s_std = prior_std
                pm_season = pm_l10 = prior_pm
                over_avg_l20 = 0.5

            arena_f = arena_factor_for(st, sy, venue_id, home_tid, arena_factors)

            opp_allowed = prior_mean
            if d_end > 0 and f"{st}_a" in d_entry:
                s15 = max(0, d_end - 15)
                # Team allowed / ~10 rotation players scaled to league positional mean
                opp_allowed = shrink_mean(
                    float(d_entry[f"{st}_a"][s15:d_end].sum()) / 10.0,
                    d_end - s15,
                    prior_mean,
                    15.0,
                )

            dvp_allowed = prior_mean
            if dvp_end > 0 and f"cum_{st}" in dvp_entry:
                c_cnt = float(dvp_entry["cum_cnt"][dvp_end - 1])
                c_val = float(dvp_entry[f"cum_{st}"][dvp_end - 1])
                dvp_allowed = shrink_mean(c_val, c_cnt, prior_mean, 25.0)

            vs_opp_mean = s_mean
            vs_opp_games = 0
            vo_entry = vs_opp_index.get((pid, oid))
            if vo_entry is not None:
                v_end = int(np.searchsorted(vo_entry["dates"], date_str, side="left"))
                if v_end > 0:
                    vs_opp_games = v_end
                    vs_opp_mean = shrink_mean(
                        float(vo_entry[st][:v_end].sum()), v_end, s_mean, 12.0
                    )

            rec[f"{st}_season_mean"] = round(s_mean, 4)
            rec[f"{st}_raw_mean"] = round(raw_mean, 4)
            rec[f"{st}_season_games"] = int(p_end)
            rec[f"{st}_season_std"] = round(s_std, 4)
            rec[f"{st}_l5_mean"] = round(l5, 4)
            rec[f"{st}_l10_mean"] = round(l10, 4)
            rec[f"{st}_l20_mean"] = round(l20, 4)
            rec[f"{st}_per_min_l10"] = round(pm_l10, 4)
            rec[f"{st}_per_min_season"] = round(pm_season, 4)
            rec[f"{st}_home_away_split"] = round(ha_split, 4)
            rec[f"{st}_over_avg_rate_l20"] = round(over_avg_l20, 4)
            rec[f"{st}_arena_factor"] = round(arena_f, 4)
            rec[f"{st}_opp_allowed"] = round(opp_allowed, 4)
            rec[f"{st}_dvp_allowed"] = round(dvp_allowed, 4)
            rec[f"{st}_vs_opp_mean"] = round(vs_opp_mean, 4)
            rec[f"{st}_vs_opp_games"] = int(vs_opp_games)

        out_records.append(rec)

    return pd.DataFrame(out_records)


def get_daily_features(target_date: str, stats: Optional[List[str]] = None) -> pd.DataFrame:
    """Builds live/backtest features for all players in scheduled/finalized games on target_date."""
    season_year = int(target_date[:4]) + (1 if int(target_date[4:6]) >= 10 else 0)
    history_seasons = sorted({season_year - 1, season_year})
    df_pgl, df_tgs = load_regular_season_tables(history_seasons)

    # Use actual rows on target_date when available (historical/completed slate)
    target_rows = df_pgl[(df_pgl["game_date"] == target_date) & (~df_pgl["dnp"])].copy()
    if target_rows.empty:
        # Upcoming scheduled slate: build projected rows from active team rosters
        slate_sql = text(
            """
            SELECT
                g.espn_id AS game_id,
                g.date AS game_date,
                g.season_year,
                g.venue_id,
                g.home_team_id,
                g.away_team_id,
                g.spread,
                g.over_under,
                COALESCE(v.altitude_ft, 500.0) AS altitude_ft,
                p.espn_id AS player_id,
                p.full_name AS player_name,
                p.team_id,
                COALESCE(p.position_group, 'ALL') AS position_group
            FROM games g
            LEFT JOIN venues v ON g.venue_id = v.espn_id
            JOIN players p ON p.active = 1 AND (p.team_id = g.home_team_id OR p.team_id = g.away_team_id)
            WHERE g.date = :target_date
              AND g.season_type = 2
            """
        )
        target_rows = pd.read_sql(slate_sql, engine, params={"target_date": target_date})
        if target_rows.empty:
            return pd.DataFrame()
        target_rows["is_home"] = target_rows["team_id"] == target_rows["home_team_id"]
        target_rows["opponent_team_id"] = np.where(
            target_rows["is_home"],
            target_rows["away_team_id"],
            target_rows["home_team_id"],
        )

    arena_factors = build_empirical_arena_factors([season_year])
    return build_feature_matrix(
        df_pgl, df_tgs, target_rows, stats=stats, arena_factors=arena_factors
    )
