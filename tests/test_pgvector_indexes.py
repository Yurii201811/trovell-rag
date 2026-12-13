"""
tests/test_pgvector_indexes.py

The pgvector backend's indexes.

Without them every search is a sequential scan over the whole table
with a full sort, and every ingest deletes by scanning the whole
table too. The index names and their SQL are pinned here, because the
DDL is easy to get subtly wrong in a way that only shows up against a
real server — the live tests in `test_pgvector_indexes_live.py` check
that this server accepts it and that the planner uses it.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from trovell.adapters import (
    _PG_INDEXES,
    _PG_IS_PARENT_FALSE,
    PgVectorAdapter,
)


def _make_pg_adapter():
    """A PgVectorAdapter over a MagicMock pool (no real socket)."""
    pool = MagicMock()
    conn = MagicMock()
    conn.__enter__.return_value = conn
    conn.__exit__.return_value = False
    conn.execute.return_value.fetchone.return_value = None
    cm = MagicMock()
    cm.__enter__.return_value = conn
    cm.__exit__.return_value = False
    pool.connection.return_value = cm
    adapter = PgVectorAdapter.__new__(PgVectorAdapter)
    adapter.pool = pool
    return adapter, conn


def _statements(conn):
    return [
        call.args[0]
        for call in conn.execute.call_args_list
        if call.args and isinstance(call.args[0], str)
    ]


class TestPgVectorIndexDDL:
    def test_a_vector_index_is_created(self):
        """The search orders by `embedding <=> q`; without an index on
        `embedding` with the matching operator class, Postgres has to
        scan and sort the whole table for every query."""
        adapter, conn = _make_pg_adapter()
        adapter.ensure_collection("documents", 4)
        ddl = [
            s for s in _statements(conn)
            if '"idx_chunks_embedding_hnsw"' in s
            and "CREATE INDEX" in s
        ]
        assert ddl, "no vector index was created"
        assert any(
            "USING hnsw (embedding vector_cosine_ops)" in s
            for s in ddl
        ), ddl

    def test_a_doc_id_index_is_created(self):
        """`replace_chunks` and `delete_stale_chunks` delete by
        `doc_id`. Without an index on it, every ingest scans the whole
        table."""
        adapter, conn = _make_pg_adapter()
        adapter.ensure_collection("documents", 4)
        assert any(
            "idx_chunks_doc_id" in s and "ON chunks (doc_id)" in s
            for s in _statements(conn)
        )

    def test_the_indexes_are_built_concurrently(self):
        """`CREATE INDEX CONCURRENTLY` cannot run inside a
        transaction, so it keeps the table writable while a large
        corpus is indexed."""
        adapter, conn = _make_pg_adapter()
        adapter.ensure_collection("documents", 4)
        statements = _statements(conn)
        for name, _ddl, _needs in _PG_INDEXES:
            built = [s for s in statements if name in s and "CREATE INDEX" in s]
            assert built, name
            assert all("CONCURRENTLY" in s for s in built), built

    def test_the_children_index_is_partial(self):
        """The v1 filter belongs *inside* the index.

        A plain HNSW index has the filter applied after the ANN scan,
        so a filtered search can come back with fewer than `top_k`
        rows. The partial index holds only the rows the filter
        accepts, so it cannot under-fill.
        """
        adapter, conn = _make_pg_adapter()
        adapter.ensure_collection("documents", 4)
        assert any(
            "idx_chunks_embedding_hnsw_children" in s
            and "WHERE" in s
            and _PG_IS_PARENT_FALSE in s
            for s in _statements(conn)
        )

    def test_the_index_predicate_and_the_query_filter_are_the_same(self):
        """Postgres only uses a partial index when the query's
        predicate matches the indexed one. If the two drift apart the
        index is silently unused and the search goes back to
        scanning."""
        adapter, conn = _make_pg_adapter()
        adapter.ensure_collection("documents", 4)
        index_ddl = next(
            s for s in _statements(conn)
            if "idx_chunks_embedding_hnsw_children" in s
        )
        cursor = MagicMock()
        cursor.fetchall.return_value = []
        conn.cursor.return_value.__enter__.return_value = cursor
        adapter.search_children([0.0] * 4, top_k=5)
        query_sql = cursor.execute.call_args.args[0]
        assert _PG_IS_PARENT_FALSE in index_ddl
        assert _PG_IS_PARENT_FALSE in query_sql

    def test_a_failed_index_build_is_logged_and_startup_continues(self, caplog):
        """A missing index is a performance problem, not a correctness
        one — the searches still answer, they just scan. So the
        failure is logged, not raised."""
        adapter, conn = _make_pg_adapter()

        def execute(statement, *args, **kwargs):
            if isinstance(statement, str) and "CONCURRENTLY" in statement:
                raise RuntimeError("could not obtain lock on relation")
            result = MagicMock()
            result.fetchone.return_value = None
            result.fetchall.return_value = []
            return result

        conn.execute.side_effect = execute
        with caplog.at_level("WARNING", logger="ingest.adapters"):
            adapter.ensure_collection("documents", 4)
        assert any("index" in record.message for record in caplog.records)

    def test_a_lost_race_with_another_process_is_not_an_error(self, caplog):
        """The API and the worker both prepare the store at startup,
        and they can reach the same index at the same moment. The one
        that loses the race has failed to build an index that the
        other one built — which is the index we wanted."""
        adapter, conn = _make_pg_adapter()

        def execute(statement, *args, **kwargs):
            if isinstance(statement, str) and "CREATE INDEX CONCURRENTLY" in statement:
                raise RuntimeError('relation "idx_chunks_doc_id" already exists')
            result = MagicMock()
            result.fetchone.return_value = None
            result.fetchall.return_value = [(True,)]
            return result

        conn.execute.side_effect = execute
        with caplog.at_level("WARNING", logger="ingest.adapters"):
            adapter.ensure_collection("documents", 4)
        assert not any("index" in record.message for record in caplog.records)

    def test_the_pooled_connection_keeps_its_autocommit_setting(self):
        """The concurrent build needs an autocommit connection. The
        connection goes back to the pool afterwards, and a pool that
        hands out autocommit connections breaks every other user of
        it."""
        adapter, conn = _make_pg_adapter()
        conn.autocommit = False
        adapter.ensure_collection("documents", 4)
        assert conn.autocommit is False

    def test_every_declared_index_is_created(self):
        adapter, conn = _make_pg_adapter()
        adapter.ensure_collection("documents", 4)
        statements = _statements(conn)
        for name, _ddl, _needs in _PG_INDEXES:
            assert any(name in s for s in statements), name

    def test_the_indexes_are_built_even_when_the_dimension_check_fails(self):
        """A corpus that is already there still needs its indexes.

        The dimension check aborts the startup, and the operator
        fixes the dimension and starts again — the indexes should
        already be there by then, not be built only on the next run
        after the fix.
        """
        adapter, conn = _make_pg_adapter()
        conn.execute.return_value.fetchone.return_value = (768,)  # dim 768
        with pytest.raises(ValueError):
            adapter.ensure_collection("documents", 1024)
        statements = _statements(conn)
        for name, _ddl, _needs in _PG_INDEXES:
            assert any(name in s for s in statements), name

    def test_an_old_pgvector_skips_the_vector_index(self, caplog):
        """pgvector 0.5 is where hnsw arrived.

        On an older server the vector index cannot be built at all,
        and the operator has to be told why — not left with a
        cryptic SQL error, and not left with the service refusing to
        start.
        """
        adapter, conn = _make_pg_adapter()

        def execute(statement, *args, **kwargs):
            if isinstance(statement, str) and "extversion" in statement:
                result = MagicMock()
                result.fetchone.return_value = ("0.4.2",)
                return result
            result = MagicMock()
            result.fetchone.return_value = None
            result.fetchall.return_value = []
            return result

        conn.execute.side_effect = execute
        with caplog.at_level("WARNING", logger="ingest.adapters"):
            adapter.ensure_collection("documents", 4)
        statements = _statements(conn)
        # The doc_id index is a btree — it needs no extension
        # features, so it is still built.
        assert any("idx_chunks_doc_id" in s for s in statements)
        assert not any("idx_chunks_embedding_hnsw" in s for s in statements)
        assert any("pgvector" in record.message for record in caplog.records)
