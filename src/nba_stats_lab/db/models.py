from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.sql import func

from nba_stats_lab.db.session import Base, engine


class Team(Base):
    __tablename__ = "teams"

    espn_id = Column(Integer, primary_key=True, index=True)
    abbreviation = Column(String, nullable=False)
    display_name = Column(String, nullable=False)
    conference = Column(String)
    division = Column(String)


class Venue(Base):
    __tablename__ = "venues"

    espn_id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False)
    city = Column(String)
    state = Column(String)
    indoor = Column(Boolean, default=True)
    altitude_ft = Column(Float, default=500.0)


class Player(Base):
    __tablename__ = "players"

    espn_id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String, nullable=False)
    position = Column(String)
    position_group = Column(String, index=True)  # 'G', 'F', or 'C'
    team_id = Column(Integer, ForeignKey("teams.espn_id"), index=True)
    height_in = Column(Float)
    weight_lb = Column(Float)
    active = Column(Boolean, default=True)


class Game(Base):
    __tablename__ = "games"

    espn_id = Column(Integer, primary_key=True, index=True)
    date = Column(String, nullable=False)  # YYYYMMDD
    season_year = Column(Integer, nullable=False)  # Ending year (e.g., 2026 = 2025-26)
    season_type = Column(Integer, nullable=False)  # 1=pre, 2=regular, 3=post
    status = Column(String)
    venue_id = Column(Integer, ForeignKey("venues.espn_id"), index=True)
    home_team_id = Column(Integer, ForeignKey("teams.espn_id"), index=True)
    away_team_id = Column(Integer, ForeignKey("teams.espn_id"), index=True)
    home_score = Column(Integer)
    away_score = Column(Integer)
    overtime = Column(Boolean, default=False)
    spread = Column(Float)  # Home spread when available from ESPN odds
    over_under = Column(Float)  # Game total when available from ESPN odds

    __table_args__ = (
        Index("ix_games_season_date", "season_year", "date"),
        Index("ix_games_date_type", "date", "season_type"),
    )


class PlayerGameLog(Base):
    __tablename__ = "player_game_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    game_id = Column(Integer, ForeignKey("games.espn_id"), nullable=False, index=True)
    player_id = Column(Integer, ForeignKey("players.espn_id"), nullable=False, index=True)
    team_id = Column(Integer, ForeignKey("teams.espn_id"), nullable=False, index=True)
    opponent_team_id = Column(Integer, ForeignKey("teams.espn_id"), nullable=False, index=True)
    is_home = Column(Boolean, default=False)
    started = Column(Boolean, default=False)
    dnp = Column(Boolean, default=False)
    dnp_reason = Column(String)

    # Typed numeric boxscore columns
    minutes = Column(Float, default=0.0)
    pts = Column(Integer, default=0)
    reb = Column(Integer, default=0)
    oreb = Column(Integer, default=0)
    dreb = Column(Integer, default=0)
    ast = Column(Integer, default=0)
    stl = Column(Integer, default=0)
    blk = Column(Integer, default=0)
    tov = Column(Integer, default=0)
    pf = Column(Integer, default=0)
    fgm = Column(Integer, default=0)
    fga = Column(Integer, default=0)
    fg3m = Column(Integer, default=0)
    fg3a = Column(Integer, default=0)
    ftm = Column(Integer, default=0)
    fta = Column(Integer, default=0)
    plus_minus = Column(Integer, default=0)

    # Derived combo & DraftKings DFS columns
    pra = Column(Integer, default=0)
    pr = Column(Integer, default=0)
    pa = Column(Integer, default=0)
    ra = Column(Integer, default=0)
    dk_pts = Column(Float, default=0.0)

    __table_args__ = (
        UniqueConstraint("game_id", "player_id", name="uq_pgl_game_player"),
        Index("ix_pgl_player_game", "player_id", "game_id"),
        Index("ix_pgl_team_game", "team_id", "game_id"),
        Index("ix_pgl_opp_game", "opponent_team_id", "game_id"),
    )


class TeamGameStats(Base):
    __tablename__ = "team_game_stats"

    id = Column(Integer, primary_key=True, autoincrement=True)
    game_id = Column(Integer, ForeignKey("games.espn_id"), nullable=False, index=True)
    team_id = Column(Integer, ForeignKey("teams.espn_id"), nullable=False, index=True)
    opponent_team_id = Column(Integer, ForeignKey("teams.espn_id"), nullable=False, index=True)
    is_home = Column(Boolean, default=False)

    pts = Column(Integer, default=0)
    pts_allowed = Column(Integer, default=0)
    fgm = Column(Integer, default=0)
    fga = Column(Integer, default=0)
    fg3m = Column(Integer, default=0)
    fg3a = Column(Integer, default=0)
    ftm = Column(Integer, default=0)
    fta = Column(Integer, default=0)
    oreb = Column(Integer, default=0)
    dreb = Column(Integer, default=0)
    reb = Column(Integer, default=0)
    ast = Column(Integer, default=0)
    stl = Column(Integer, default=0)
    blk = Column(Integer, default=0)
    tov = Column(Integer, default=0)

    possessions = Column(Float, default=0.0)
    pace = Column(Float, default=0.0)
    off_rtg = Column(Float, default=0.0)
    def_rtg = Column(Float, default=0.0)

    __table_args__ = (
        UniqueConstraint("game_id", "team_id", name="uq_tgs_game_team"),
        Index("ix_tgs_team_game", "team_id", "game_id"),
    )


class IngestRun(Base):
    __tablename__ = "ingest_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_name = Column(String, nullable=False)
    season = Column(Integer, nullable=False)
    last_cursor = Column(String)
    status = Column(String)  # 'in_progress', 'completed', 'failed'
    updated_at = Column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    __table_args__ = (
        Index("ix_ingest_job_season", "job_name", "season", unique=True),
    )


def init_db():
    """Creates all tables in the configured database."""
    Base.metadata.create_all(bind=engine)
