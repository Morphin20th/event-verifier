from contextlib import contextmanager
from typing import Generator

import psycopg
from pgvector.psycopg import register_vector

from src.settings.settings import settings


def init_schema() -> None:
    """Apply SQL schema and create extensions/indexes."""
    sql = settings.schema_sql_path.read_text(encoding="utf-8")
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        conn.execute(sql)


@contextmanager
def get_connection() -> Generator[psycopg.Connection, None, None]:
    """Yield a psycopg connection with pgvector registered."""
    with psycopg.connect(settings.database_url) as conn:
        register_vector(conn)
        yield conn
