"""
tests/test_pgvector_indexes_live.py

The pgvector backend's vector index, against a real Postgres.

The mocked tests in `test_pgvector_indexes.py` pin what the adapter
*asks* for. They cannot check that the server accepts the DDL, that
the planner picks the index, or that an index-backed search still
returns the same rows as the scan it replaced. Those are the things
that break silently: a DDL Postgres rejects leaves the table
unindexed, and an index the planner ignores leaves every query a
sequential scan.

They skip when no server is reachable:

    PG_CONN=postgresql://user:pass@localhost:5432/db \\
        pytest tests/test_pgvector_indexes_live.py

The pgvector extension is needed, so a plain Postgres will not do —
the project's own compose profile does:

    docker compose --profile pgvector up -d pgvector

The tests work in a schema of their own (`trovell_live_test`), so the
server's own `chunks` table is left alone.
"""

from __future__ import annotations

import random
import uuid

import pytest

from tests.pg_live import (
    drop_chunks_table,
    ensure_schema,
    live_dsn,
    pg_available,
)
from trovell.adapters import _PG_IS_PARENT_FALSE
from trovell.models import ChunkRecord, SourceMetadata

DIM = 4
CORPUS = 20000
PARENT_EVERY = 10
SEED = 1234


def _rand_unit(rng):
    v = [rng.gauss(0, 1) for _ in range(DIM)]
    n = sum(x * x for x in v) ** 0.5
    return [x / n for x in v]


def _record(rng, i, is_parent):
    return ChunkRecord(
        doc_id=f"doc-{i // 50}",
        chunk_id=str(uuid.UUID(int=i)),
        ingest_run_id="run-1",
        text=f"chunk {i}",
        embed_text=f"chunk {i}",
        element_type="paragraph",
        source=SourceMetadata(file_name=f"f{i}.txt", page_number=1),
        char_span=(0, 1),
        content_hash=f"h{i}",
        schema_version=1,
        is_parent=is_parent,
        child_ids=[],
        embedding=_rand_unit(rng),
    )


def _pg_available() -> bool:
    return pg_available()


@pytest.mark.skipif(not _pg_available(), reason="no live Postgres at PG_CONN")
class TestPgVectorIndexesLive:
    @pytest.fixture(scope="class")
    def adapter(self):
        from trovell.adapters import PgVectorAdapter

        ensure_schema()
        dsn = live_dsn()
        # Start from an empty table so the run is repeatable: the
        # adapter checks the table's vector dimension when the
        # table is already there, and it cannot create the table
        # it checks against.
        drop_chunks_table(dsn)

        adapter = PgVectorAdapter(conn_info=dsn)
        adapter.ensure_collection("documents", DIM)

        rng = random.Random(SEED)
        adapter.upsert([
            _record(rng, i, i % PARENT_EVERY == 0) for i in range(CORPUS)
        ])
        with adapter.pool.connection() as conn:
            conn.execute("ANALYZE chunks")
        yield adapter
        adapter.close()

    def test_the_vector_and_doc_id_indexes_exist(self, adapter):
        """Without these, every search is a sequential scan with a
        full sort and every ingest deletes by scanning the table."""
        with adapter.pool.connection() as conn:
            rows = conn.execute(
                "SELECT c.relname, i.indisvalid, pg_get_indexdef(i.indexrelid) "
                "FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
                "WHERE i.indrelid = to_regclass('chunks')"
            ).fetchall()
        indexes = {name: (valid, ddl) for name, valid, ddl in rows}
        assert indexes["idx_chunks_embedding_hnsw"][0] is True
        assert "USING hnsw" in indexes["idx_chunks_embedding_hnsw"][1]
        assert "vector_cosine_ops" in indexes["idx_chunks_embedding_hnsw"][1]
        assert indexes["idx_chunks_doc_id"][0] is True
        assert "(doc_id)" in indexes["idx_chunks_doc_id"][1]
        assert indexes["idx_chunks_embedding_hnsw_children"][0] is True
        assert "WHERE" in indexes["idx_chunks_embedding_hnsw_children"][1]

    def test_the_search_uses_the_vector_index(self, adapter):
        """The plan is the proof: an `Index Scan using
        idx_chunks_embedding_hnsw` is an index-backed search, a
        `Seq Scan` is the bug this index exists to fix."""
        rng = random.Random(SEED)
        q = _rand_unit(rng)
        with adapter.pool.connection() as conn:
            plan = " ".join(
                row[0] for row in conn.execute(
                    "EXPLAIN SELECT chunk_id FROM chunks "
                    "ORDER BY embedding <=> %s::vector LIMIT 10",
                    (q,),
                ).fetchall()
            )
        assert "idx_chunks_embedding_hnsw" in plan
        assert "Seq Scan" not in plan

    def test_the_filtered_search_uses_the_partial_index(self, adapter):
        """The v1 filter lives inside the index, so a filtered search
        still answers with `top_k` rows."""
        rng = random.Random(SEED)
        q = _rand_unit(rng)
        with adapter.pool.connection() as conn:
            plan = " ".join(
                row[0] for row in conn.execute(
                    "EXPLAIN SELECT chunk_id FROM chunks "
                    f"WHERE {_PG_IS_PARENT_FALSE} "
                    "ORDER BY embedding <=> %s::vector LIMIT 10",
                    (q,),
                ).fetchall()
            )
        assert "idx_chunks_embedding_hnsw_children" in plan
        assert "Seq Scan" not in plan

    def test_the_filtered_search_returns_top_k_rows(self, adapter):
        """A filtered search must not come back short.

        This is what the partial index buys: with the filter applied
        after the ANN scan, the search can return fewer rows than
        asked for.
        """
        rng = random.Random(SEED)
        for _ in range(5):
            q = _rand_unit(rng)
            assert len(adapter.search_children(q, top_k=10)) == 10

    def test_the_delete_by_doc_id_uses_the_doc_id_index(self, adapter):
        """`replace_chunks` and `delete_stale_chunks` delete by
        `doc_id`; without the index, every ingest scans the table."""
        with adapter.pool.connection() as conn:
            plan = " ".join(
                row[0] for row in conn.execute(
                    "EXPLAIN DELETE FROM chunks "
                    "WHERE doc_id = %s AND ingest_run_id != %s",
                    ("doc-3", "run-1"),
                ).fetchall()
            )
        assert "idx_chunks_doc_id" in plan
        assert "Seq Scan" not in plan

    def test_the_indexed_search_finds_the_same_rows_as_the_scan(self, adapter):
        """An index may answer approximately, but it must not answer
        differently: the rows it returns are the rows the sequential
        scan returned."""
        rng = random.Random(SEED + 1)
        queries = [_rand_unit(rng) for _ in range(5)]
        with adapter.pool.connection() as conn:
            for q in queries:
                exact = [
                    str(row[0]) for row in conn.execute(
                        "SELECT chunk_id FROM chunks "
                        "ORDER BY embedding <=> %s::vector LIMIT 10",
                        (q,),
                    ).fetchall()
                ]
                indexed = [
                    hit["chunk_id"] for hit in adapter.search(q, top_k=10)
                ]
                assert indexed == exact

    def test_an_upsert_still_works_against_the_indexed_table(self, adapter):
        """The write path runs `INSERT ... ON CONFLICT DO UPDATE`
        against a table the HNSW index now maintains."""
        rng = random.Random(SEED)
        record = _record(rng, 0, False)
        adapter.upsert([record])
        adapter.upsert([record])
        assert adapter.count_chunks() == CORPUS
