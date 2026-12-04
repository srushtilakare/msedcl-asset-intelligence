
from sqlalchemy import URL, create_engine, event
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from backend.app.core.config import settings


# Ensure database directory exists
settings.database_path.parent.mkdir(
    parents=True,
    exist_ok=True,
)


# SQLite database connection URL
DATABASE_URL = URL.create(
    drivername="sqlite",
    database=str(settings.database_path),
)


# Database engine
engine = create_engine(
    DATABASE_URL,
    connect_args={
        "check_same_thread": False,
        "timeout": 30,
    },
)


# SQLite configuration
@event.listens_for(engine, "connect")
def configure_sqlite(dbapi_connection, connection_record):

    cursor = dbapi_connection.cursor()

    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA busy_timeout=30000")

    cursor.close()


# Database session factory
SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False,
)


# Base class for database models
class Base(DeclarativeBase):
    pass


# Database dependency for FastAPI
def get_db():

    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()
