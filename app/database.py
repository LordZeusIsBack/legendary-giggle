# PROMPT: Create database connection module (database.py) for the FastAPI Retail Store Intelligence platform. It must use SQLAlchemy, connect to a SQLite DB, optimize it with WAL mode for concurrency, configure timeouts, and expose session helpers.
# CHANGES MADE: Added explicit WAL mode pragma, synchronous normal, and temp_store memory optimizations to SQLite engine creation, custom thread-safe SessionLocal setup, and Base declarative model class.

import os
from sqlalchemy import create_engine, event
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./store_intelligence.db")

# Enable multithreaded sharing and configure timeouts for SQLite
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False, "timeout": 30}
)

# Optimize SQLite performance with WAL mode
@event.listens_for(engine, "connect")
def set_sqlite_pragma(dbapi_connection, connection_record):
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.execute("PRAGMA cache_size=-64000")  # 64MB cache
    cursor.execute("PRAGMA temp_store=MEMORY")
    cursor.close()

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_db():
    """
    SQLAlchemy dependency injection helper.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
