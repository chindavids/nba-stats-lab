from datetime import datetime, timedelta
from typing import List, Optional
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn, TimeRemainingColumn
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import Session

from nba_stats_lab.client.espn_client import ESPNClient
from nba_stats_lab.db.models import Game, IngestRun, Team, Venue
from nba_stats_lab.ingest.scoring import estimate_altitude_ft

console = Console()


def generate_nba_season_dates(season_year: int) -> List[str]:
    """Generates YYYYMMDD strings for an NBA season (Oct 1 of year-1 through Jun 30 of year)."""
    start_date = datetime(season_year - 1, 10, 1)
    end_date = datetime(season_year, 6, 30)
    today = datetime.now()
    if end_date > today + timedelta(days=7):
        end_date = today + timedelta(days=7)

    dates = []
    cur = start_date
    while cur <= end_date:
        dates.append(cur.strftime("%Y%m%d"))
        cur += timedelta(days=1)
    return dates


def _parse_odds(comp: dict) -> tuple[Optional[float], Optional[float]]:
    odds_list = comp.get("odds") or []
    if not odds_list:
        return None, None
    odds = odds_list[0] or {}
    spread = odds.get("spread")
    over_under = odds.get("overUnder")
    try:
        spread_val = float(spread) if spread is not None else None
    except (TypeError, ValueError):
        spread_val = None
    try:
        ou_val = float(over_under) if over_under is not None else None
    except (TypeError, ValueError):
        ou_val = None
    return spread_val, ou_val


def _upsert_venue(db: Session, venue_info: dict) -> Optional[int]:
    if not venue_info:
        return None
    v_id = int(venue_info.get("id", 0) or 0)
    if not v_id:
        return None
    addr = venue_info.get("address") or {}
    city = addr.get("city")
    state = addr.get("state")
    name = venue_info.get("fullName") or venue_info.get("name") or f"Venue {v_id}"
    indoor = bool(venue_info.get("indoor", True))
    altitude_ft = estimate_altitude_ft(city, name)

    stmt = insert(Venue).values(
        espn_id=v_id,
        name=name,
        city=city,
        state=state,
        indoor=indoor,
        altitude_ft=altitude_ft,
    )
    stmt = stmt.on_conflict_do_update(
        index_elements=["espn_id"],
        set_={
            "name": stmt.excluded.name,
            "city": stmt.excluded.city,
            "state": stmt.excluded.state,
            "altitude_ft": stmt.excluded.altitude_ft,
        },
    )
    db.execute(stmt)
    return v_id


def ingest_games_for_date(db: Session, client: ESPNClient, date_str: str, fallback_season_year: int) -> int:
    """Fetches and upserts all games for a single YYYYMMDD scoreboard."""
    data = client.get_scoreboard(date_str)
    events = data.get("events") or []
    count = 0

    for event in events:
        game_id = int(event.get("id", 0) or 0)
        if not game_id:
            continue

        season_info = event.get("season") or {}
        season_year = int(season_info.get("year") or fallback_season_year)
        season_type = int(season_info.get("type") or 2)

        status_type = (event.get("status") or {}).get("type") or {}
        status_name = status_type.get("name", "STATUS_UNKNOWN")
        period = int((event.get("status") or {}).get("period") or 4)
        overtime = period > 4

        competitions = event.get("competitions") or []
        if not competitions:
            continue
        comp = competitions[0]

        venue_id = _upsert_venue(db, comp.get("venue") or {})
        spread, over_under = _parse_odds(comp)

        home_team_id, away_team_id = None, None
        home_score, away_score = 0, 0
        for c in comp.get("competitors") or []:
            team_info = c.get("team") or {}
            t_id = int(team_info.get("id", 0) or 0)
            if not t_id:
                continue
            # Ensure team stub exists for historical games
            db.execute(
                insert(Team)
                .values(
                    espn_id=t_id,
                    abbreviation=team_info.get("abbreviation", "UNK"),
                    display_name=team_info.get("displayName", "Unknown Team"),
                )
                .on_conflict_do_nothing(index_elements=["espn_id"])
            )
            score_raw = c.get("score")
            try:
                score_val = int(score_raw) if score_raw is not None else 0
            except (TypeError, ValueError):
                score_val = 0
            if c.get("homeAway") == "home":
                home_team_id = t_id
                home_score = score_val
            else:
                away_team_id = t_id
                away_score = score_val

        if not home_team_id or not away_team_id:
            continue

        stmt = insert(Game).values(
            espn_id=game_id,
            date=date_str,
            season_year=season_year,
            season_type=season_type,
            status=status_name,
            venue_id=venue_id,
            home_team_id=home_team_id,
            away_team_id=away_team_id,
            home_score=home_score,
            away_score=away_score,
            overtime=overtime,
            spread=spread,
            over_under=over_under,
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=["espn_id"],
            set_={
                "status": stmt.excluded.status,
                "venue_id": stmt.excluded.venue_id,
                "home_score": stmt.excluded.home_score,
                "away_score": stmt.excluded.away_score,
                "overtime": stmt.excluded.overtime,
                "spread": stmt.excluded.spread,
                "over_under": stmt.excluded.over_under,
            },
        )
        db.execute(stmt)
        count += 1

    db.commit()
    return count


def ingest_games_for_season(
    db: Session, client: ESPNClient, season_year: int, resume: bool = True
) -> int:
    """Fetches daily scoreboards for an NBA season with YYYYMMDD checkpointing."""
    job_name = "games"
    tracker = (
        db.query(IngestRun).filter_by(job_name=job_name, season=season_year).first()
    )
    if not tracker:
        tracker = IngestRun(
            job_name=job_name, season=season_year, last_cursor="", status="in_progress"
        )
        db.add(tracker)
        db.commit()
    elif resume and tracker.status == "completed" and season_year < datetime.now().year + 1:
        console.print(f"[green]Games for {season_year} already completed.[/green]")
        return 0

    dates = generate_nba_season_dates(season_year)
    if resume and tracker.last_cursor:
        dates = [d for d in dates if d > tracker.last_cursor]

    if not dates:
        console.print(f"[green]No remaining dates to fetch for {season_year}.[/green]")
        return 0

    total_games = 0
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(
            f"[cyan]Games {season_year}[/cyan]", total=len(dates)
        )
        for date_str in dates:
            progress.update(
                task,
                description=f"[cyan]NBA {season_year}: {date_str[:4]}-{date_str[4:6]}-{date_str[6:]}[/cyan]",
            )
            try:
                total_games += ingest_games_for_date(db, client, date_str, season_year)
                tracker.last_cursor = date_str
                tracker.status = "in_progress"
                db.commit()
            except Exception as exc:
                db.rollback()
                console.print(f"[red]Error on {date_str}: {exc}[/red]")
            progress.advance(task)

    tracker.status = "completed"
    db.commit()
    return total_games
