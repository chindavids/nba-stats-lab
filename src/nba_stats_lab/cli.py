import argparse
from rich.console import Console
from sqlalchemy import func

from nba_stats_lab.analytics.backtest import run_backtest
from nba_stats_lab.analytics.ml_pipeline import build_dataset, train_models
from nba_stats_lab.analytics.predict_today import predict_slate
from nba_stats_lab.client.espn_client import ESPNClient
from nba_stats_lab.db.models import Game, Player, PlayerGameLog, Team, TeamGameStats, Venue, init_db
from nba_stats_lab.db.session import SessionLocal
from nba_stats_lab.ingest.boxscores import capture_sample_fixture, ingest_boxscores_for_season
from nba_stats_lab.ingest.daily import run_daily_sync
from nba_stats_lab.ingest.games import ingest_games_for_season
from nba_stats_lab.ingest.rosters import ingest_rosters
from nba_stats_lab.ingest.teams import ingest_teams

console = Console()


def cmd_status():
    db = SessionLocal()
    try:
        console.print("[bold cyan]NBA Stats Lab DB Status:[/bold cyan]")
        console.print(f"  Teams:           {db.query(func.count(Team.espn_id)).scalar():,}")
        console.print(f"  Venues:          {db.query(func.count(Venue.espn_id)).scalar():,}")
        console.print(f"  Players:         {db.query(func.count(Player.espn_id)).scalar():,}")
        console.print(f"  Games:           {db.query(func.count(Game.espn_id)).scalar():,}")
        console.print(f"  PlayerGameLogs:  {db.query(func.count(PlayerGameLog.id)).scalar():,}")
        console.print(f"  TeamGameStats:   {db.query(func.count(TeamGameStats.id)).scalar():,}")
        rows = (
            db.query(
                Game.season_year,
                func.count(Game.espn_id),
                func.min(Game.date),
                func.max(Game.date),
            )
            .filter(Game.season_type == 2, Game.status == "STATUS_FINAL")
            .group_by(Game.season_year)
            .order_by(Game.season_year)
            .all()
        )
        for yr, cnt, dmin, dmax in rows:
            console.print(f"    Season {yr}: {cnt:,} final regular-season games ({dmin}..{dmax})")
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description="NBA Stats Lab CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="Create database tables")
    sub.add_parser("status", help="Print database counts")

    ingest_p = sub.add_parser("ingest", help="Ingest data from ESPN NBA API")
    isub = ingest_p.add_subparsers(dest="target", required=True)
    isub.add_parser("teams")
    isub.add_parser("rosters")

    ig = isub.add_parser("games")
    ig.add_argument("--season", type=int, required=True)

    ib = isub.add_parser("boxscores")
    ib.add_argument("--season", type=int, required=True)
    ib.add_argument("--limit", type=int, default=None)
    ib.add_argument("--batch-size", type=int, default=20)

    ifx = isub.add_parser("fixture")
    ifx.add_argument("--season", type=int, required=True)

    idly = isub.add_parser("daily")
    idly.add_argument("--date", "-d", type=str, default=None)

    bld = sub.add_parser("build", help="Build Parquet feature dataset")
    bld.add_argument("--start", type=str, default="20171017")
    bld.add_argument("--end", type=str, default="20270630")

    trn = sub.add_parser("train", help="Train XGBoost models")
    trn.add_argument("--stat", type=str, default="all")
    trn.add_argument("--start", type=str, default=None)
    trn.add_argument("--end", type=str, default=None)
    trn.add_argument("--recency-half-life", type=float, default=None)

    prd = sub.add_parser("predict", help="Predict today's props")
    prd.add_argument("--date", "-d", type=str, default=None)
    prd.add_argument("--stat", "-s", type=str, default="pts")
    prd.add_argument("--lines", type=str, default=None)
    prd.add_argument("--top-n", type=int, default=25)
    prd.add_argument("--min-minutes", type=float, default=15.0)
    prd.add_argument("--min-games", type=int, default=5)

    bkt = sub.add_parser("backtest", help="Run chronological test-set audit")
    bkt.add_argument("--stat", "-s", type=str, default="pts")

    args = parser.parse_args()

    if args.command == "init-db":
        init_db()
        console.print("[green]Database initialized.[/green]")
    elif args.command == "status":
        cmd_status()
    elif args.command == "build":
        build_dataset(args.start, args.end)
    elif args.command == "train":
        train_models(args.stat, args.start, args.end, args.recency_half_life)
    elif args.command == "predict":
        predict_slate(args.date, args.stat, args.lines, args.top_n, args.min_minutes, args.min_games)
    elif args.command == "backtest":
        run_backtest(args.stat)
    elif args.command == "ingest":
        db = SessionLocal()
        client = ESPNClient()
        try:
            if args.target == "teams":
                console.print(f"[green]Upserted {ingest_teams(db, client)} teams.[/green]")
            elif args.target == "rosters":
                console.print(f"[green]Upserted {ingest_rosters(db, client)} players.[/green]")
            elif args.target == "games":
                console.print(f"[green]Upserted {ingest_games_for_season(db, client, args.season)} games.[/green]")
            elif args.target == "boxscores":
                console.print(
                    f"[green]Ingested {ingest_boxscores_for_season(db, client, args.season, limit=args.limit, batch_size=args.batch_size)} boxscores.[/green]"
                )
            elif args.target == "fixture":
                capture_sample_fixture(db, client, args.season)
            elif args.target == "daily":
                run_daily_sync(db, client, args.date)
        finally:
            db.close()
            client.close()


if __name__ == "__main__":
    main()
