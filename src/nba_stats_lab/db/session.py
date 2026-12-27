from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from nba_stats_lab.config import DATABASE_URL

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, echo=False)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """Generator providing a transactional database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
