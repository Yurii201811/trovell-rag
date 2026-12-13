"""
tests/pg_live.py

Shared helpers for the live pgvector tests.

The live tests need a real Postgres with the pgvector extension, and
they need to be able to write to it. They must not write to the
server's own `public` schema: the schema-version probe test used to
drop the `chunks` table there, which is the table the running
deployment uses — so running the test suite against a server with a
corpus in it destroyed that corpus.

So every live pgvector test works in a schema of its own, and the
server's `chunks` table is never touched.
"""

from __future__ import annotations

import os

# The schema the live tests work in. It is created on demand and
# dropped when the tests are done with it.
PG_SCHEMA = "trovell_live_test"


def pg_conn() -> str:
    """The server's DSN, from the environment."""
    return os.environ.get(
        "PG_CONN", "postgresql://user:pass@localhost:5432/db"
    )


def live_dsn() -> str:
    """The server's DSN with the test schema first in the path.

    The `vector` type has to be reachable from that schema. The
    extension normally lives in `public`; when it is not installed at
    all, the adapter installs it into the first schema of the path,
    which is the test schema — so both are in the path.
    """
    from psycopg.conninfo import make_conninfo

    return make_conninfo(
        pg_conn(), options=f"-c search_path={PG_SCHEMA},public"
    )


def ensure_schema() -> None:
    """Create the test schema, and the extension if it is missing."""
    import psycopg

    with psycopg.connect(pg_conn(), connect_timeout=5, autocommit=True) as conn:
        conn.execute(f'CREATE SCHEMA IF NOT EXISTS "{PG_SCHEMA}"')
        installed = conn.execute(
            "SELECT 1 FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
        if not installed:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")


def drop_chunks_table(dsn: str) -> None:
    """Drop the `chunks` table — the test schema's, and only that."""
    import psycopg

    with psycopg.connect(dsn, connect_timeout=5, autocommit=True) as conn:
        conn.execute(f'DROP TABLE IF EXISTS "{PG_SCHEMA}"."chunks"')


def pg_available() -> bool:
    """Is there a server to test against?"""
    try:
        import psycopg

        with psycopg.connect(pg_conn(), connect_timeout=3) as conn:
            conn.execute("SELECT 1")
        return True
    except Exception:
        return False
