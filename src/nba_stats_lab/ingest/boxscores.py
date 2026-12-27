import asyncio
import json
from pathlib import Path
from typing import Dict, List, Optional
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn, TimeRemainingColumn
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import Session

from nba_stats_lab.client.espn_client import ESPNClient
from nba_stats_lab.config import ROOT_DIR
from nba_stats_lab.db.models import Game, IngestRun, Player, PlayerGameLog, TeamGameStats
from nba_stats_lab.ingest.scoring import (
    compute_combos,
    compute_dk_pts,
    compute_possessions,
    normalize_position_group,
    parse_made_attempted,
    parse_minutes,
    safe_int,
)

console = Console()


def parse_summary_boxscore(
    data: dict, game_id: int, home_team_id: int, away_team_id: int
) -> tuple[List[dict], List[dict], List[dict]]:
    """
    Parses an ESPN NBA /summary JSON payload into:
      (player_stubs, player_game_log_rows, team_game_stat_rows).
    Uses label names from ESPN's boxscore rather than hardcoded column positions.
    """
    boxscore = data.get("boxscore") or {}
    players_sections = boxscore.get("players") or []

    player_stubs: List[dict] = []
    pgl_rows: List[dict] = []
    team_totals: Dict[int, dict] = {}

    for section in players_sections:
        team_info = section.get("team") or {}
        team_id = int(team_info.get("id", 0) or 0)
        if not team_id:
            continue
        is_home = team_id == home_team_id
        opp_team_id = away_team_id if is_home else home_team_id

        statistics = section.get("statistics") or []
        if not statistics:
            continue
        stat_group = statistics[0] or {}
        labels = [str(lbl).strip().upper() for lbl in (stat_group.get("labels") or stat_group.get("keys") or [])]
        athletes = stat_group.get("athletes") or []

        totals = {
            "game_id": game_id,
            "team_id": team_id,
            "opponent_team_id": opp_team_id,
            "is_home": is_home,
            "pts": 0,
            "fgm": 0,
            "fga": 0,
            "fg3m": 0,
            "fg3a": 0,
            "ftm": 0,
            "fta": 0,
            "oreb": 0,
            "dreb": 0,
            "reb": 0,
            "ast": 0,
            "stl": 0,
            "blk": 0,
            "tov": 0,
        }

        for node in athletes:
            athlete = node.get("athlete") or {}
            p_id = int(athlete.get("id", 0) or 0)
            if not p_id:
                continue

            pos_info = athlete.get("position") or {}
            pos_abbr = pos_info.get("abbreviation") or pos_info.get("name")
            player_stubs.append(
                {
                    "espn_id": p_id,
                    "full_name": athlete.get("displayName") or athlete.get("shortName") or f"Player {p_id}",
                    "position": pos_abbr,
                    "position_group": normalize_position_group(pos_abbr),
                    "team_id": team_id,
                }
            )

            started = bool(node.get("starter", False))
            dnp = bool(node.get("didNotPlay", False))
            dnp_reason = node.get("reason")
            stats_arr = node.get("stats") or []

            if dnp or not stats_arr:
                pgl_rows.append(
                    {
                        "game_id": game_id,
                        "player_id": p_id,
                        "team_id": team_id,
                        "opponent_team_id": opp_team_id,
                        "is_home": is_home,
                        "started": started,
                        "dnp": True,
                        "dnp_reason": dnp_reason,
                        "minutes": 0.0,
                        "pts": 0,
                        "reb": 0,
                        "oreb": 0,
                        "dreb": 0,
                        "ast": 0,
                        "stl": 0,
                        "blk": 0,
                        "tov": 0,
                        "pf": 0,
                        "fgm": 0,
                        "fga": 0,
                        "fg3m": 0,
                        "fg3a": 0,
                        "ftm": 0,
                        "fta": 0,
                        "plus_minus": 0,
                        "pra": 0,
                        "pr": 0,
                        "pa": 0,
                        "ra": 0,
                        "dk_pts": 0.0,
                    }
                )
                continue

            stat_map = dict(zip(labels, stats_arr))
            minutes = parse_minutes(stat_map.get("MIN"))
            fgm, fga = parse_made_attempted(stat_map.get("FG"))
            fg3m, fg3a = parse_made_attempted(stat_map.get("3PT"))
            ftm, fta = parse_made_attempted(stat_map.get("FT"))
            oreb = safe_int(stat_map.get("OREB"))
            dreb = safe_int(stat_map.get("DREB"))
            reb = safe_int(stat_map.get("REB")) or (oreb + dreb)
            ast = safe_int(stat_map.get("AST"))
            stl = safe_int(stat_map.get("STL"))
            blk = safe_int(stat_map.get("BLK"))
            tov = safe_int(stat_map.get("TO", stat_map.get("TOV")))
            pf = safe_int(stat_map.get("PF"))
            plus_minus = safe_int(stat_map.get("+/-"))
            pts = safe_int(stat_map.get("PTS"))

            pra, pr, pa, ra = compute_combos(pts, reb, ast)
            dk_pts = compute_dk_pts(pts, fg3m, reb, ast, stl, blk, tov)

            pgl_rows.append(
                {
                    "game_id": game_id,
                    "player_id": p_id,
                    "team_id": team_id,
                    "opponent_team_id": opp_team_id,
                    "is_home": is_home,
                    "started": started,
                    "dnp": minutes <= 0.0,
                    "dnp_reason": dnp_reason,
                    "minutes": round(minutes, 2),
                    "pts": pts,
                    "reb": reb,
                    "oreb": oreb,
                    "dreb": dreb,
                    "ast": ast,
                    "stl": stl,
                    "blk": blk,
                    "tov": tov,
                    "pf": pf,
                    "fgm": fgm,
                    "fga": fga,
                    "fg3m": fg3m,
                    "fg3a": fg3a,
                    "ftm": ftm,
                    "fta": fta,
                    "plus_minus": plus_minus,
                    "pra": pra,
                    "pr": pr,
                    "pa": pa,
                    "ra": ra,
                    "dk_pts": dk_pts,
                }
            )

            totals["pts"] += pts
            totals["fgm"] += fgm
            totals["fga"] += fga
            totals["fg3m"] += fg3m
            totals["fg3a"] += fg3a
            totals["ftm"] += ftm
            totals["fta"] += fta
            totals["oreb"] += oreb
            totals["dreb"] += dreb
            totals["reb"] += reb
            totals["ast"] += ast
            totals["stl"] += stl
            totals["blk"] += blk
            totals["tov"] += tov

        team_totals[team_id] = totals

    # Finalize possessions, pace, offensive/defensive rating
    team_rows: List[dict] = []
    if len(team_totals) == 2:
        t_ids = list(team_totals.keys())
        t0, t1 = team_totals[t_ids[0]], team_totals[t_ids[1]]
        poss0 = compute_possessions(t0["fga"], t0["fta"], t0["oreb"], t0["tov"])
        poss1 = compute_possessions(t1["fga"], t1["fta"], t1["oreb"], t1["tov"])
        game_pace = (poss0 + poss1) / 2.0

        for cur, opp, poss in ((t0, t1, poss0), (t1, t0, poss1)):
            cur["pts_allowed"] = opp["pts"]
            cur["possessions"] = round(poss, 2)
            cur["pace"] = round(game_pace, 2)
            cur["off_rtg"] = round((cur["pts"] / poss) * 100.0, 2) if poss > 0 else 0.0
            cur["def_rtg"] = round((opp["pts"] / poss) * 100.0, 2) if poss > 0 else 0.0
            team_rows.append(cur)

    return player_stubs, pgl_rows, team_rows


def _persist_parsed_game(
    db: Session, player_stubs: List[dict], pgl_rows: List[dict], team_rows: List[dict]
):
    if player_stubs:
        db.execute(
            insert(Player)
            .values(player_stubs)
            .on_conflict_do_nothing(index_elements=["espn_id"])
        )
    if pgl_rows:
        stmt = insert(PlayerGameLog).values(pgl_rows)
        stmt = stmt.on_conflict_do_nothing(index_elements=["game_id", "player_id"])
        db.execute(stmt)
    if team_rows:
        stmt = insert(TeamGameStats).values(team_rows)
        stmt = stmt.on_conflict_do_nothing(index_elements=["game_id", "team_id"])
        db.execute(stmt)


def capture_sample_fixture(db: Session, client: ESPNClient, season_year: int) -> Path:
    """Fetches 1 real finalized regular-season game summary into tests/fixtures/."""
    game = (
        db.query(Game)
        .filter(
            Game.season_year == season_year,
            Game.season_type == 2,
            Game.status == "STATUS_FINAL",
        )
        .order_by(Game.date.desc())
        .first()
    )
    if not game:
        raise RuntimeError(
            f"No finalized regular-season game found for {season_year}. Run `ingest games` first."
        )
    data = client.get_game_summary(game.espn_id)
    out_path = ROOT_DIR / "tests" / "fixtures" / "espn_nba_summary_sample.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    console.print(f"[green]Saved sample fixture from game {game.espn_id} to {out_path}[/green]")
    return out_path


def ingest_boxscores_for_season(
    db: Session,
    client: ESPNClient,
    season_year: int,
    limit: Optional[int] = None,
    batch_size: int = 20,
    target_date: Optional[str] = None,
) -> int:
    """Fetches and persists boxscores for finalized regular-season games with checkpointing."""
    job_name = "boxscores"
    tracker = (
        db.query(IngestRun).filter_by(job_name=job_name, season=season_year).first()
    )
    if not tracker:
        tracker = IngestRun(
            job_name=job_name, season=season_year, last_cursor="", status="in_progress"
        )
        db.add(tracker)
        db.commit()

    query = db.query(Game).filter(
        Game.season_year == season_year,
        Game.season_type == 2,
        Game.status == "STATUS_FINAL",
    )
    if target_date:
        query = query.filter(Game.date == target_date)
    games = query.order_by(Game.date.asc(), Game.espn_id.asc()).all()

    existing_ids = {
        row[0]
        for row in db.query(PlayerGameLog.game_id)
        .join(Game, PlayerGameLog.game_id == Game.espn_id)
        .filter(Game.season_year == season_year)
        .distinct()
        .all()
    }
    pending = [g for g in games if g.espn_id not in existing_ids]
    if limit:
        pending = pending[:limit]

    if not pending:
        tracker.status = "completed"
        db.commit()
        console.print(f"[green]All boxscores for {season_year} already ingested.[/green]")
        return 0

    processed = 0
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(
            f"[cyan]Boxscores {season_year}[/cyan]", total=len(pending)
        )
        for i in range(0, len(pending), batch_size):
            batch = pending[i : i + batch_size]
            game_map = {g.espn_id: g for g in batch}
            results = asyncio.run(
                client.fetch_game_summaries_async([g.espn_id for g in batch])
            )
            for gid, data, err in results:
                if err is not None or data is None:
                    console.print(f"[red]Failed game {gid}: {err}[/red]")
                    progress.advance(task)
                    continue
                g = game_map[gid]
                stubs, pgl_rows, team_rows = parse_summary_boxscore(
                    data, gid, g.home_team_id, g.away_team_id
                )
                _persist_parsed_game(db, stubs, pgl_rows, team_rows)
                tracker.last_cursor = str(gid)
                processed += 1
                progress.advance(task)
            db.commit()

    if not limit and not target_date:
        tracker.status = "completed"
        db.commit()
    return processed
