"""
tests/test_schema_version_probe_live.py

The schema-version probe against real Postgres and Qdrant servers.

The mock-based tests in `test_schema_version_probe.py` pin what the
adapters *ask* for. They cannot check that the servers *accept* it —
and that distinction earned its own bug: the pgvector index DDL was
written `ON chunks (expr)`, which Postgres reads as a column list and
rejects with a syntax error. Every mocked test passed; the index was
never created on a real server, and the probe silently went back to
scanning the table.

So these tests run the real DDL and the real queries against a live
server, when one is reachable. They skip when it is not — the
alternative is not running them at all, which is the state the audit
found the rest of the backend coverage in.

Enable them with:

    PG_CONN=postgresql://user:pass@localhost:5432/db \\
    QDRANT_HOST=localhost pytest tests/test_schema_version_probe_live.py

The pgvector tests need the `vector` extension, so a plain Postgres
will not do — the project's own compose profile does:

    docker compose --profile pgvector up -d pgvector

They work in a schema of their own (`trovell_live_test`), so the
server's own `chunks` table — the one a running deployment uses — is
never touched. The test used to drop it, which destroyed the corpus
of any server the suite was run against.
"""

from __future__ import annotations

import os
import uuid

import pytest

from tests.pg_live import (
    drop_chunks_table,
    ensure_schema,
    live_dsn,
    pg_available,
    pg_conn,
)
from trovell.models import ChunkRecord, SourceMetadata

# The collection the Qdrant adapter's probe reads. It is hardcoded
# there, so the live test has to use the same name.
QDRANT_COLLECTION = "documents"


def _pg_conn() -> str:
    return pg_conn()


def _pg_available() -> bool:
    return pg_available()


def _qdrant_available() -> bool:
    try:
        from qdrant_client import QdrantClient

        client = QdrantClient(
            host=os.environ.get("QDRANT_HOST", "localhost"),
            port=int(os.environ.get("QDRANT_PORT", "6333")),
            timeout=3,
        )
        client.get_collections()
        return True
    except Exception:
        return False


def _record(schema_version: int, dim: int = 4) -> ChunkRecord:
    return ChunkRecord(
        doc_id="live-doc",
        chunk_id=str(uuid.uuid4()),
        ingest_run_id="live-run",
        text="probe chunk",
        embed_text="probe chunk",
        element_type="paragraph",
        source=SourceMetadata(file_name="live.txt", page_number=1),
        char_span=(0, 1),
        content_hash="h",
        schema_version=schema_version,
        is_parent=False,
        child_ids=[],
        embedding=[0.1] * dim,
    )


# ---------------------------------------------------------------------------
# pgvector.
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _pg_available(), reason="no live Postgres at PG_CONN")
class TestPgVectorLive:
    @pytest.fixture
    def adapter(self):
        from trovell.adapters import PgVectorAdapter

        ensure_schema()
        dsn = live_dsn()
        # The test schema's table only. The server's own `chunks`
        # table belongs to whoever is running against it.
        drop_chunks_table(dsn)
        adapter = PgVectorAdapter(conn_info=dsn)
        yield adapter
        drop_chunks_table(dsn)

    def test_the_index_ddl_is_accepted_by_postgres(self, adapter):
        """The DDL has to run on a real server.

        `ON chunks (expr)` is a column list to Postgres; an
        expression index needs `ON chunks ((expr))`. The mock cannot
        tell the difference — only the server can.
        """
        adapter.ensure_collection("documents", 4)

    def test_the_probe_reads_the_index(self, adapter):
        adapter.ensure_collection("documents", 4)
        adapter.upsert([_record(0) for _ in range(20)])

        with adapter.pool.connection() as conn:
            plan = " ".join(
                row[0] for row in conn.execute(
                    "EXPLAIN SELECT MAX((CASE WHEN payload->>'schema_version'"
                    " ~ '^[0-9]+$' THEN (payload->>'schema_version')::int END))"
                    " FROM chunks"
                )
            )
        assert "idx_chunks_schema_version" in plan

    def test_a_v0_corpus_reads_as_v0(self, adapter):
        adapter.ensure_collection("documents", 4)
        adapter.upsert([_record(0) for _ in range(20)])
        assert adapter.collection_schema_version() == 0

    def test_a_v1_corpus_reads_as_v1(self, adapter):
        adapter.ensure_collection("documents", 4)
        adapter.upsert([_record(0) for _ in range(20)])
        adapter.upsert([_record(1)])
        assert adapter.collection_schema_version() == 1

    def test_a_non_numeric_schema_version_does_not_break_the_probe(self, adapter):
        """A row Postgres cannot cast must not fail the whole probe.

        The caller reads a failed probe as "this corpus is flat", so
        one bad row would silently drop the corpus's parent
        resolution.
        """
        adapter.ensure_collection("documents", 4)
        adapter.upsert([_record(1) for _ in range(5)])
        with adapter.pool.connection() as conn:
            conn.execute(
                "INSERT INTO chunks (chunk_id, doc_id, ingest_run_id, embedding,"
                " payload) VALUES (%s, 'd', 'r', %s::vector, %s::jsonb)",
                (
                    str(uuid.uuid4()),
                    "[0.1,0.1,0.1,0.1]",
                    '{"schema_version": "not-a-number"}',
                ),
            )
        assert adapter.collection_schema_version() == 1


# ---------------------------------------------------------------------------
# Qdrant.
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _qdrant_available(), reason="no live Qdrant")
class TestQdrantLive:
    @pytest.fixture
    def adapter(self):
        from trovell.adapters import QdrantAdapter

        adapter = QdrantAdapter(
            host=os.environ.get("QDRANT_HOST", "localhost"),
            port=int(os.environ.get("QDRANT_PORT", "6333")),
        )
        # The adapter hardcodes the collection name, so the test
        # cannot work in one of its own — and deleting the
        # collection at the end would take a real deployment's
        # corpus with it. So the test refuses to run against a
        # server that already has one.
        if adapter.client.collection_exists(QDRANT_COLLECTION):
            pytest.skip(
                f"the Qdrant server already has a {QDRANT_COLLECTION!r} "
                f"collection; this test would delete it"
            )
        yield adapter
        if adapter.client.collection_exists(QDRANT_COLLECTION):
            adapter.client.delete_collection(QDRANT_COLLECTION)

    def test_the_payload_index_is_created(self, adapter):
        adapter.ensure_collection(QDRANT_COLLECTION, 4)
        schema = adapter.client.get_collection(QDRANT_COLLECTION).payload_schema
        assert "schema_version" in (schema or {})

    def test_a_v0_corpus_reads_as_v0(self, adapter):
        adapter.ensure_collection(QDRANT_COLLECTION, 4)
        adapter.upsert([_record(0) for _ in range(20)])
        assert adapter.collection_schema_version() == 0

    def test_a_v1_corpus_reads_as_v1(self, adapter):
        adapter.ensure_collection(QDRANT_COLLECTION, 4)
        adapter.upsert([_record(0) for _ in range(20)])
        adapter.upsert([_record(1)])
        assert adapter.collection_schema_version() == 1

    def test_a_legacy_point_without_the_field_reads_as_v0(self, adapter):
        """A point written before `schema_version` existed.

        It has no such field, so it cannot be a v1 point — and the
        probe must say so rather than fail.
        """
        adapter.ensure_collection(QDRANT_COLLECTION, 4)
        from qdrant_client.models import PointStruct

        adapter.client.upsert(
            collection_name=QDRANT_COLLECTION,
            points=[
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=[0.1] * 4,
                    payload={"doc_id": "legacy", "text": "legacy chunk"},
                )
            ],
            wait=True,
        )
        assert adapter.collection_schema_version() == 0
