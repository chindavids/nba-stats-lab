from typing import Dict, Optional, Tuple
from sqlalchemy import text

from nba_stats_lab.db.session import engine

ARENA_STATS = ("pts", "reb", "ast", "fg3m", "stl", "blk", "tov", "pace")


def build_empirical_arena_factors(
    target_seasons: list[int],
    shrink_games: float = 80.0,
    min_prior_games: int = 20,
) -> Dict[Tuple[str, int, int, str], float]:
    """
    Computes prior-season arena multipliers per stat keyed by:
      ('venue', venue_id, season_year, stat) or ('team', home_team_id, season_year, stat).

    Uses ONLY seasons strictly < target season (no leakage).
    Factor = (arena_per_game / league_per_game), shrunk toward 1.00.
    """
    targets = sorted({int(s) for s in target_seasons})
    if not targets:
        return {}

    max_target = targets[-1]
    query = text(
        """
        SELECT
            g.season_year,
            g.venue_id,
            g.home_team_id,
            COUNT(*) AS team_games,
            SUM(tgs.pts) AS pts,
            SUM(tgs.reb) AS reb,
            SUM(tgs.ast) AS ast,
            SUM(tgs.fg3m) AS fg3m,
            SUM(tgs.stl) AS stl,
            SUM(tgs.blk) AS blk,
            SUM(tgs.tov) AS tov,
            SUM(tgs.pace) AS pace
        FROM team_game_stats tgs
        JOIN games g ON tgs.game_id = g.espn_id
        WHERE g.season_type = 2
          AND g.season_year < :max_target
        GROUP BY g.season_year, g.venue_id, g.home_team_id
        """
    )

    with engine.connect() as conn:
        rows = conn.execute(query, {"max_target": max_target}).fetchall()

    if not rows:
        return {}

    venue_by_season: Dict[int, Dict[int, dict]] = {}
    team_by_season: Dict[int, Dict[int, dict]] = {}
    league_by_season: Dict[int, dict] = {}

    def _add(bucket: dict, n_games: float, vals: dict):
        bucket["n"] = bucket.get("n", 0.0) + n_games
        for s in ARENA_STATS:
            bucket[s] = bucket.get(s, 0.0) + float(vals[s] or 0.0)

    for r in rows:
        yr = int(r[0])
        v_id = int(r[1]) if r[1] is not None else None
        h_id = int(r[2]) if r[2] is not None else None
        n_g = float(r[3] or 0.0)
        vals = dict(zip(ARENA_STATS, r[4:]))

        _add(league_by_season.setdefault(yr, {}), n_g, vals)
        if v_id is not None:
            _add(venue_by_season.setdefault(yr, {}).setdefault(v_id, {}), n_g, vals)
        if h_id is not None:
            _add(team_by_season.setdefault(yr, {}).setdefault(h_id, {}), n_g, vals)

    factors: Dict[Tuple[str, int, int, str], float] = {}
    data_seasons = sorted(league_by_season)

    for season in targets:
        priors = [s for s in data_seasons if s < season]
        if not priors:
            continue

        lg_n = sum(league_by_season[s].get("n", 0.0) for s in priors)
        if lg_n <= 0:
            continue
        lg_rates = {
            st: sum(league_by_season[s].get(st, 0.0) for s in priors) / lg_n
            for st in ARENA_STATS
        }

        for kind, store in (("venue", venue_by_season), ("team", team_by_season)):
            keys = set()
            for s in priors:
                keys.update(store.get(s, {}).keys())
            for k_id in keys:
                n = sum(store.get(s, {}).get(k_id, {}).get("n", 0.0) for s in priors)
                if n < min_prior_games:
                    continue
                for st in ARENA_STATS:
                    lg_r = lg_rates[st]
                    if lg_r <= 0:
                        factors[(kind, k_id, season, st)] = 1.0
                        continue
                    tot = sum(store.get(s, {}).get(k_id, {}).get(st, 0.0) for s in priors)
                    raw = (tot / n) / lg_r
                    shrunk = (raw * n + 1.0 * shrink_games) / (n + shrink_games)
                    factors[(kind, k_id, season, st)] = round(float(shrunk), 4)

    return factors


def arena_factor_for(
    stat: str,
    season_year: int,
    venue_id: Optional[int],
    home_team_id: int,
    factors: Optional[Dict[Tuple[str, int, int, str], float]],
) -> float:
    """Looks up empirical arena factor for a stat, falling back to home_team_id then 1.0."""
    if not factors:
        return 1.0
    st = stat if stat in ARENA_STATS else "pts"
    if venue_id is not None:
        val = factors.get(("venue", int(venue_id), int(season_year), st))
        if val is not None:
            return float(val)
    val = factors.get(("team", int(home_team_id), int(season_year), st))
    return float(val) if val is not None else 1.0
