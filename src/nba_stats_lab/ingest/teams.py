from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import Session

from nba_stats_lab.client.espn_client import ESPNClient
from nba_stats_lab.db.models import Team


def ingest_teams(db: Session, client: ESPNClient) -> int:
    """Fetches all NBA teams from ESPN and upserts them into the database."""
    data = client.get_teams()
    try:
        teams_data = data["sports"][0]["leagues"][0]["teams"]
    except (KeyError, IndexError, TypeError):
        return 0

    count = 0
    for item in teams_data:
        t_info = item.get("team") or {}
        espn_id = int(t_info.get("id", 0))
        if not espn_id:
            continue

        stmt = insert(Team).values(
            espn_id=espn_id,
            abbreviation=t_info.get("abbreviation", "UNK"),
            display_name=t_info.get("displayName", "Unknown Team"),
            conference=None,
            division=None,
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=["espn_id"],
            set_={
                "abbreviation": stmt.excluded.abbreviation,
                "display_name": stmt.excluded.display_name,
            },
        )
        db.execute(stmt)
        count += 1

    db.commit()
    return count
