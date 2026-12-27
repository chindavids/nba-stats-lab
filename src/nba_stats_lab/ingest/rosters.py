from rich.console import Console
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import Session

from nba_stats_lab.client.espn_client import ESPNClient
from nba_stats_lab.db.models import Player, Team
from nba_stats_lab.ingest.scoring import normalize_position_group

console = Console()


def ingest_rosters(db: Session, client: ESPNClient) -> int:
    """Fetches active rosters for all teams in the database and upserts players."""
    teams = db.query(Team.espn_id).all()
    if not teams:
        console.print("[yellow]No teams found. Run `ingest teams` first.[/yellow]")
        return 0

    total = 0
    for (team_id,) in teams:
        try:
            data = client.get_team_roster(team_id)
            athletes = data.get("athletes") or []
            # ESPN NBA rosters may be a flat list of athletes or grouped by position
            items = []
            for entry in athletes:
                if "items" in entry and isinstance(entry["items"], list):
                    items.extend(entry["items"])
                else:
                    items.append(entry)

            for player_info in items:
                p_id = int(player_info.get("id", 0))
                if not p_id:
                    continue
                full_name = (
                    player_info.get("displayName")
                    or player_info.get("fullName")
                    or "Unknown Player"
                )
                pos_info = player_info.get("position") or {}
                pos_abbr = pos_info.get("abbreviation") or pos_info.get("name")
                pos_group = normalize_position_group(pos_abbr)
                height_in = player_info.get("height")
                weight_lb = player_info.get("weight")

                stmt = insert(Player).values(
                    espn_id=p_id,
                    full_name=full_name,
                    position=pos_abbr,
                    position_group=pos_group,
                    team_id=team_id,
                    height_in=float(height_in) if height_in else None,
                    weight_lb=float(weight_lb) if weight_lb else None,
                    active=True,
                )
                stmt = stmt.on_conflict_do_update(
                    index_elements=["espn_id"],
                    set_={
                        "full_name": stmt.excluded.full_name,
                        "position": stmt.excluded.position,
                        "position_group": stmt.excluded.position_group,
                        "team_id": stmt.excluded.team_id,
                        "height_in": stmt.excluded.height_in,
                        "weight_lb": stmt.excluded.weight_lb,
                        "active": True,
                    },
                )
                db.execute(stmt)
                total += 1
            db.commit()
        except Exception as exc:
            db.rollback()
            console.print(f"[red]Error fetching roster for team {team_id}: {exc}[/red]")

    return total
