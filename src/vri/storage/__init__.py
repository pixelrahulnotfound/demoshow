"""Storage repository abstractions and backends (SQLite+NumPy dev, PostgreSQL+pgvector prod)."""

from vri.storage.base import (
    APIKeyRecord,
    CreditLedgerEntry,
    Repository,
    TeamRecord,
    UserRecord,
)
from vri.storage.postgres_repo import PostgresPgVectorRepository
from vri.storage.sqlite_repo import SQLiteNumpyRepository


def create_repository(database_url: str) -> Repository:
    """Instantiate the appropriate repository backend for the configured database URL."""
    if database_url.startswith(("postgresql://", "postgres://")):
        return PostgresPgVectorRepository(database_url)
    path = database_url
    if path.startswith("sqlite:///"):
        path = path[len("sqlite:///") :]
    return SQLiteNumpyRepository(path)


__all__ = [
    "APIKeyRecord",
    "CreditLedgerEntry",
    "PostgresPgVectorRepository",
    "Repository",
    "SQLiteNumpyRepository",
    "TeamRecord",
    "UserRecord",
    "create_repository",
]
