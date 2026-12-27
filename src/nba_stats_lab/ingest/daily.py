import datetime
from typing import Dict, Set
from rich.console import Console
from sqlalchemy.orm import Session

from nba_stats_lab.client.espn_client import ESPNClient
from nba_stats_lab.ingest.boxscores import ingest_boxscores_for_season
from nba_stats_lab.ingest.games import ingest_games_for_date

console = Console()


def fetch_pregame_out_players(client: ESPNClient) -> Set[int]:
    """Returns ESPN player IDs currently listed as 'Out' on ESPN's injury report."""
    out_ids: Set[int] = set()
    try:
        data = client.get_injuries()
        for team_entry in data.get("injuries") or []:
            for inj in team_entry.get("injuries") or []:
                status = str(inj.get("status") or "").strip().lower()
                if status == "out":
                    athlete = inj.get("athlete") or {}
                    p_id = int(athlete.get("id", 0) or 0)
                    if p_id:
                        out_ids.add(p_id)
    except Exception as exc:
        console.print(f"[yellow]Could not fetch live injuries: {exc}[/yellow]")
    return out_ids


def run_daily_sync(db: Session, client: ESPNClient, target_date: str = None) -> Dict[str, int]:
    """Syncs yesterday's finalized boxscores and today's schedule/odds."""
    today = datetime.date.today()
    sync_date = target_date or (today - datetime.timedelta(days=1)).strftime("%Y%m%d")
    today_str = today.strftime("%Y%m%d")

    season_year = int(sync_date[:4]) + (1 if int(sync_date[4:6]) >= 10 else 0)
    today_season = int(today_str[:4]) + (1 if int(today_str[4:6]) >= 10 else 0)

    console.print(f"[cyan]Syncing scoreboard + boxscores for {sync_date}...[/cyan]")
    g_prev = ingest_games_for_date(db, client, sync_date, season_year)
    b_prev = ingest_boxscores_for_season(
        db, client, season_year, target_date=sync_date
    )

    g_today = 0
    if today_str != sync_date:
        console.print(f"[cyan]Syncing today's slate ({today_str})...[/cyan]")
        g_today = ingest_games_for_date(db, client, today_str, today_season)

    console.print(
        f"[green]Daily sync done: {g_prev} prev games, {b_prev} boxscores, {g_today} today games.[/green]"
    )
    return {"prev_games": g_prev, "boxscores": b_prev, "today_games": g_today}
