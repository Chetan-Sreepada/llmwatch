import os
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

# Default: D:\llmwatch\database\llmwatch.db
# Tests set LLMWATCH_DB_PATH so they use a throwaway database instead.
DB_PATH = Path(os.getenv("LLMWATCH_DB_PATH") or Path(__file__).resolve().parent / "llmwatch.db")

engine = create_engine(
    f"sqlite:///{DB_PATH}",
    connect_args={"check_same_thread": False},  # FastAPI uses multiple threads
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


def get_db():
    """Give each request its own database session, and close it afterwards."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()