"""
trovell/adapters.py

Embedding and vector-DB adapters behind small protocols. Implementations:
- OpenAICompatibleEmbedder (Ollama, OpenAI, vLLM, LM Studio, TEI — anything
  OpenAI-shaped).
- QdrantAdapter and PgVectorAdapter for storage; both implement the
  VectorDBAdapter protocol, so callers swap backends without touching
  pipeline code.
"""

import json
import logging
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Protocol, Tuple

from tenacity import retry, stop_after_attempt, wait_exponential

from trovell.config import DEFAULTS, data_path
from trovell.models import ChunkRecord, source_fields

log = logging.getLogger("ingest.adapters")

# The vector-store client libraries are imported *inside* the adapter
# that uses them, not here at module scope.
#
# `qdrant_client` costs ~300 ms to import (its generated HTTP client
# is most of it) and `psycopg_pool` ~65 ms. A pgvector deployment
# should not pay for the Qdrant client, a Qdrant deployment should
# not pay for the Postgres pool, and neither should a process that
# only imports `trovell.adapters` for the embedder. The trade is a
# local import in a handful of methods; the win is a cold start that
# only loads the backend you actually configured.
#
# The three client entry points the test suite patches
# (`QdrantClient`, `ConnectionPool`, `register_vector`) are resolved
# through the helpers below instead of a bare local import, so
# `patch("trovell.adapters.QdrantClient")` still works: mock writes a
# real module attribute, and the helpers prefer a module attribute
# over the real import.


def __getattr__(name: str):
    """Resolve the heavy vector-DB client classes on first access.
       Keeps them out of the import path without removing
    them from the module's public surface."""
    if name == "QdrantClient":
        from qdrant_client import QdrantClient
        return QdrantClient
    if name == "ConnectionPool":
        from psycopg_pool import ConnectionPool
        return ConnectionPool
    if name == "register_vector":
        from pgvector.psycopg import register_vector
        return register_vector
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _qdrant_search(client, **kwargs):
    """Vector search, across qdrant-client's API rename.

    qdrant-client renamed ``search()`` to ``query_points()`` in 1.10
    and removed the old name in 1.20. Since ``pip install trovell-rag``
    resolves the dependency to the newest release, an adapter that
    only spoke ``search()`` breaks the moment anyone installs it —
    every ``/search`` returns 503 with
    ``'QdrantClient' object has no attribute 'search'``.

    Both spellings take the same arguments and return the same
    points; ``query_points`` wraps them in a response object with a
    ``.points`` attribute, so unwrap it.

    Found by the performance measurement, which installs the package
    from the built wheel rather than from this working tree.
    """
    query_points = getattr(client, "query_points", None)
    if query_points is not None:
        # `search()` took `query_vector=`; `query_points()` takes `query=`.
        # Everything else (query_filter, limit, score_threshold) is
        # spelled the same in both.
        if "query_vector" in kwargs:
            kwargs = dict(kwargs, query=kwargs.pop("query_vector"))
        response = query_points(**kwargs)
        return getattr(response, "points", response)
    return client.search(**kwargs)


def _qdrant_client_cls():
    """The Qdrant client class — a patched module attribute wins."""
    cls = globals().get("QdrantClient")
    if cls is not None:
        return cls
    from qdrant_client import QdrantClient as cls
    return cls


def _connection_pool_cls():
    """The psycopg pool class — a patched module attribute wins."""
    cls = globals().get("ConnectionPool")
    if cls is not None:
        return cls
    from psycopg_pool import ConnectionPool as cls
    return cls


def _register_vector_fn():
    """The pgvector psycopg registration helper — a patched module
    attribute wins."""
    fn = globals().get("register_vector")
    if fn is not None:
        return fn
    from pgvector.psycopg import register_vector as fn
    return fn


# The schema version of a chunk, as an expression over its stored
# payload. The same expression is used to build the index and to read
# it, and the two must match exactly or the index is not used.
#
# The `~ '^[0-9]+$'` guard is what makes it safe: a payload whose
# `schema_version` is not a number (a string, say) would make the
# bare `::int` cast raise, and one such row would take the whole
# probe down with it. The caller reads a failed probe as "this corpus
# has no v1 chunks", which silently downgrades the corpus to flat
# retrieval. With the guard, an unreadable row contributes nothing and
# the rest of the corpus still answers.
_PG_SCHEMA_VERSION_EXPR = (
    "(CASE WHEN payload->>'schema_version' ~ '^[0-9]+$' "
    "THEN (payload->>'schema_version')::int END)"
)

# The v1 filter: a chunk is a child unless the payload says it is a
# parent. The same expression builds the partial vector index and
# filters the query, and the two must match exactly or the index is
# not used.
_PG_IS_PARENT_FALSE = "COALESCE((payload->>'is_parent')::boolean, false) = false"

# The pgvector version that introduced the hnsw index. An older
# server has the vector type but no way to index it, and the adapter
# says so instead of failing the startup.
_PG_HNSW_MIN_VERSION = (0, 5)

# The indexes the pgvector backend needs and does not have.
#
# `hnsw` needs pgvector >= 0.5, and `vector_cosine_ops` matches the
# cosine distance (`<=>`) that `_vector_search` orders by. Without an
# index, every search is a sequential scan over the whole table with a
# full sort, and every ingest deletes by scanning the whole table too.
#
# The children index is *partial*: it holds only the rows the v1
# filter accepts. A plain HNSW index has the filter applied after the
# ANN scan, so a filtered search can come back with fewer than
# `top_k` rows; with the filter inside the index it cannot.
#
# `doc_id` is what `replace_chunks` and `delete_stale_chunks` delete
# by — without it, replacing one document scans every row.
#
# The third field is the pgvector version the index needs, or None
# when it needs nothing beyond a btree.
_PG_INDEXES = (
    ("idx_chunks_doc_id", "ON chunks (doc_id)", None),
    (
        "idx_chunks_embedding_hnsw",
        "ON chunks USING hnsw (embedding vector_cosine_ops)",
        _PG_HNSW_MIN_VERSION,
    ),
    (
        "idx_chunks_embedding_hnsw_children",
        "ON chunks USING hnsw (embedding vector_cosine_ops) "
        f"WHERE {_PG_IS_PARENT_FALSE}",
        _PG_HNSW_MIN_VERSION,
    ),
)


def _pgvector_version(conn) -> Optional[Tuple[int, int]]:
    """The installed pgvector version as (major, minor), or None.

    None means "do not know" — the extension is missing, the catalog
    cannot be read, or the version string is not a version. The
    caller then tries the build and lets the server decide.
    """
    try:
        row = conn.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
    except Exception:
        return None
    if not row:
        return None
    parts = str(row[0]).split(".")
    try:
        return (int(parts[0]), int(parts[1]) if len(parts) > 1 else 0)
    except ValueError:
        return None


def _pg_index_valid(conn, name: str) -> Optional[bool]:
    """Is the index there, and is it usable?

    True if the index exists and is valid, False if it exists but is
    invalid, None if it does not exist — or if the catalog cannot be
    read, which is treated as "do not know" and left to the build to
    sort out.
    """
    try:
        rows = conn.execute(
            "SELECT i.indisvalid FROM pg_index i "
            "JOIN pg_class c ON c.oid = i.indexrelid "
            "WHERE i.indrelid = to_regclass('chunks') "
            "AND c.relname = %s",
            (name,),
        ).fetchall()
    except Exception:
        return None
    if not rows:
        return None
    return bool(rows[0][0])


def _require_embedding(chunk: ChunkRecord) -> List[float]:
    """The chunk's embedding, or a loud failure.

    `ChunkRecord.embedding` is optional because a chunk exists before
    the embedder has run, but by the time a chunk reaches a vector
    store it must have been embedded. Qdrant's `PointStruct` rejects
    a missing vector anyway, so this raises the same kind of error
    earlier and with a message that names the chunk — and it keeps
    that failure from being papered over by passing an empty vector,
    which Qdrant accepts silently.
    """
    embedding = chunk.embedding
    if not embedding:
        raise ValueError(
            f"chunk {chunk.chunk_id!r} has no embedding; it was never "
            "embedded, so it cannot be stored"
        )
    return embedding


# Protocols


class VisionAdapter(Protocol):
    def describe_image(self, image_bytes: bytes, mime_type: str = "image/png") -> str: ...
    def health(self) -> bool: ...

class EmbeddingAdapter(Protocol):
    def embed(self, texts: List[str]) -> List[List[float]]: ...
    @property
    def dimension(self) -> int: ...
    def health(self) -> bool: ...

class VectorDBAdapter(Protocol):
    def ensure_collection(self, name: str, dim: int) -> None: ...
    def upsert(self, chunks: List[ChunkRecord], batch_size: int = 100) -> None: ...
    def delete_stale_chunks(self, doc_id: str, current_run_id: str) -> None: ...
    def replace_chunks(
        self,
        doc_id: str,
        chunks: List[ChunkRecord],
        current_run_id: str,
        batch_size: int = 100,
    ) -> None: ...
    def count_chunks(self) -> int: ...
    def list_chunks(self) -> List[Dict[str, Any]]: ...
    def close(self) -> None: ...
    def health(self) -> bool: ...
    def collection_schema_version(self) -> int: ...
    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        score_threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]: ...
    def search_children(
        self,
        query_vector: List[float],
        top_k: int = 5,
        score_threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]: ...
    def retrieve_parents(
        self, parent_ids: List[str]
    ) -> Dict[str, Dict[str, Any]]: ...

# ---------------------------------------------------------------------------
# The store factory
# ---------------------------------------------------------------------------
#
# One function decides which vector store the configuration names, and
# every process that needs a store calls it. It used to be three
# copies of the same if/elif — and they had drifted: the API knew
# about the local SQLite store and the worker did not, so with the
# default `VECTOR_DB=sqlite` the worker built a Postgres adapter and
# the two halves of the system wrote to different databases.
#
# The supported values are the same everywhere, the resolution is the
# same everywhere, and an unknown value fails the same way everywhere.


def build_store(kind: Optional[str] = None) -> VectorDBAdapter:
    """The vector store the configuration names.

    `kind` defaults to `VECTOR_DB`. Raises `ValueError` naming the
    supported values for anything else, rather than silently falling
    through to a default the operator did not ask for.
    """
    from trovell.config import env_int, env_str

    name = (kind if kind is not None else env_str("VECTOR_DB") or "sqlite").strip().lower()
    if name in ("sqlite", "local", "file"):
        from trovell.local_store import SqliteAdapter
        return SqliteAdapter(path=str(data_path("LOCAL_DB_PATH","trovell_local.db")))
    if name == "qdrant":
        return QdrantAdapter(
            host=env_str("QDRANT_HOST") or "localhost",
            port=env_int("QDRANT_PORT") or 6333,
        )
    if name == "pgvector":
        return PgVectorAdapter(conn_info=env_str("PG_CONN"))
    raise ValueError(
        f"unknown VECTOR_DB {name!r}; expected one of: sqlite, qdrant, pgvector"
    )

class OpenAICompatibleEmbedder:
    """Any server that speaks the OpenAI `/v1/embeddings` API.

    The base URL is the only thing that changes between Ollama, OpenAI,
    vLLM, LM Studio, TEI and Together. An API key is sent when one is
    configured; local servers ignore it.

    Failures raise `TrovellSetupError` with the ways out, because a
    missing server is a setup problem and not a bug.
    """

    def __init__(
        self,
        base_url: str,
        model: str = "bge-large",
        dim: int = 1024,
        api_key: str = "",
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        # The *declared* dimension: what the configuration says the
        # endpoint returns. It is not a measurement — only the endpoint
        # knows that — so it is checked against what actually comes
        # back, in `embed()`.
        self._dim = int(dim or 0)
        self.api_key = api_key or ""

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def embed(self, texts: List[str]) -> List[List[float]]:
        import httpx  # deferred; ~48 ms, and only the embedder needs it.

        from trovell.errors import TrovellSetupError

        try:
            with httpx.Client(timeout=120.0) as client:
                resp = client.post(
                    f"{self.base_url}/embeddings",
                    headers=self._headers(),
                    json={"input": texts, "model": self.model},
                )
                resp.raise_for_status()
                data = resp.json()["data"]
        except httpx.ConnectError as exc:
            raise TrovellSetupError(
                f"The embedding endpoint at {self.base_url} is not answering.",
                hints=(
                    "Start it, or pick another endpoint: `trovell init`",
                    "For a local server: `ollama serve`, then "
                    "`ollama pull " + self.model + "`",
                ),
            ) from exc
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status in (401, 403):
                raise TrovellSetupError(
                    f"The embedding endpoint at {self.base_url} rejected the "
                    f"API key (HTTP {status}).",
                    hints=(
                        "Set EMBED_API_KEY in .env, or point at a server that "
                        "needs no key",
                    ),
                ) from exc
            if status == 404:
                raise TrovellSetupError(
                    f"The embedding endpoint at {self.base_url} has no "
                    f"`/embeddings` route (HTTP 404).",
                    hints=(
                        "Check the URL ends at the API root, e.g. "
                        "http://localhost:11434/v1",
                    ),
                ) from exc
            raise TrovellSetupError(
                f"The embedding endpoint at {self.base_url} returned HTTP "
                f"{status} for model \"{self.model}\".",
                hints=(
                    "Check the model name against the ones the endpoint "
                    "offers: `curl " + self.base_url + "/models`",
                ),
            ) from exc

        return self._vectors_from(data, texts)

    def _vectors_from(self, data: List[Any], texts: List[str]) -> List[List[float]]:
        from trovell.errors import TrovellSetupError

        if len(data) != len(texts):
            raise TrovellSetupError(
                f"The embedding endpoint at {self.base_url} returned "
                f"{len(data)} vectors for {len(texts)} texts.",
                hints=(
                    "The endpoint is dropping results — check its logs "
                    "and its batch size limit",
                ),
            )

        vectors = [item["embedding"] for item in data]
        self._check_dimension(vectors)
        return vectors

    def _check_dimension(self, vectors: List[List[float]]) -> None:
        from trovell.errors import TrovellSetupError

        if not vectors:
            return
        expected = self._dim if self._dim > 0 else int(DEFAULTS.get("EMBED_DIM", "1024"))
        actual = next((len(vector) for vector in vectors if len(vector) != expected), expected)
        if actual != expected:
            declared = (
                f"EMBED_DIM says {expected}"
                if self._dim > 0
                else f"EMBED_DIM is not set (the default is {expected})"
            )
            error = TrovellSetupError(
                f'The model "{self.model}" at {self.base_url} returned '
                f"{actual}-dimension vectors, but {declared}.",
                hints=(
                    f"Set EMBED_DIM={actual} in .env, or change EMBED_MODEL "
                    f"to one that returns {expected} dimensions",
                    "The vector store's collection may have to be re-created "
                    "at the new dimension",
                ),
                actual_dim=actual,
                expected_dim=expected,
            )
            raise error

    @property
    def dimension(self) -> int:
        if self._dim > 0:
            return self._dim
        return int(DEFAULTS.get("EMBED_DIM", "1024"))

    def health(self) -> bool:
        return self.probe()[0]

    def probe(self) -> tuple:
        """(reachable, detail) — what the endpoint says about itself.

        The detail is what `trovell doctor` and the setup wizard print,
        so it names the reason rather than answering yes or no.
        """
        import httpx  # deferred; see above.

        try:
            with httpx.Client(timeout=3.0) as client:
                resp = client.get(f"{self.base_url}/models", headers=self._headers())
            if resp.status_code >= 400:
                return False, f"HTTP {resp.status_code}"
            payload = resp.json()
            models = [
                item.get("id", "")
                for item in (payload.get("data") or [])
                if item.get("id")
            ]
            if models:
                return True, ", ".join(models[:8])
            return True, "no models listed"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

# Vector DBs -- both implementations of VectorDBAdapter. Tenacity retries
# on transient failures, dim mismatch checked at collection ensure.


@contextmanager
def _quiet_pool_logs():
    """Silence the connection pool while a probe runs.

    The pool retries in the background and logs every attempt, so a
    health check against a database that is not there prints the same
    connection error nine times. The operator needs to be told once.
    """
    import logging

    loggers = [logging.getLogger("psycopg.pool"), logging.getLogger("psycopg")]
    previous = [logger.level for logger in loggers]
    for logger in loggers:
        logger.setLevel(logging.CRITICAL)
    try:
        yield
    finally:
        for logger, level in zip(loggers, previous):
            logger.setLevel(level)


class QdrantAdapter:
    def __init__(self, host: str, port: int = 6333):
        self.client = _qdrant_client_cls()(host=host, port=port)

    def ensure_collection(self, name: str, dim: int) -> None:
        from qdrant_client.models import Distance, VectorParams

        if self.client.collection_exists(name):
            col = self.client.get_collection(name)
            if col.config.params.vectors.size != dim:
                raise ValueError(f"Qdrant collection '{name}' exists with dim {col.config.params.vectors.size}, but config requests {dim}. Aborting to prevent corruption.")
        else:
            self.client.create_collection(collection_name=name, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))
        self._ensure_schema_version_index(name)

    def _ensure_schema_version_index(self, name: str) -> None:
        """Index the payload's schema version, so the probe is a seek.

        `collection_schema_version()` filters on this field on every
        search, on the 'documents' collection — every caller of
        `ensure_collection` passes that name, so `name` is the
        collection the probe reads. Without a payload index Qdrant
        scans the whole collection to answer it — 264 ms at 500k
        points, against a search that takes single-digit milliseconds.

        Best-effort: a server that refuses the index (an old version,
        a restricted user) still answers the probe correctly, just
        slowly, so a failure here must not stop the service from
        starting. It is logged, because a probe that silently
        degrades into a collection scan is exactly the defect this
        index exists to remove.
        """
        from qdrant_client.models import PayloadSchemaType

        try:
            self.client.create_payload_index(
                collection_name=name,
                field_name="schema_version",
                field_schema=PayloadSchemaType.INTEGER,
            )
        except Exception as exc:
            log.warning(
                "could not create the schema_version payload index on %r "
                "(%s: %s); the per-query schema probe will scan the "
                "collection instead of seeking",
                name, type(exc).__name__, exc,
            )

    @retry(wait=wait_exponential(multiplier=1, min=2, max=10), stop=stop_after_attempt(3))
    def upsert(self, chunks: List[ChunkRecord], batch_size: int = 100) -> None:
        from qdrant_client.models import PointStruct

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i+batch_size]
            points = [
                PointStruct(
                    id=c.chunk_id,
                    vector=_require_embedding(c),
                    payload=c.model_dump(exclude={"embedding"}),
                )
                for c in batch
            ]
            self.client.upsert(collection_name="documents", points=points)

    @retry(wait=wait_exponential(multiplier=1, min=2, max=10), stop=stop_after_attempt(3))
    def delete_stale_chunks(self, doc_id: str, current_run_id: str) -> None:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        # Delete points belonging to this doc_id that DO NOT match the new run_id
        self.client.delete(
            collection_name="documents",
            points_selector=Filter(must=[
                FieldCondition(key="doc_id", match=MatchValue(value=doc_id))
            ], must_not=[
                FieldCondition(key="ingest_run_id", match=MatchValue(value=current_run_id))
            ])
        )

    def replace_chunks(
        self,
        doc_id: str,
        chunks: List[ChunkRecord],
        current_run_id: str,
        batch_size: int = 100,
    ) -> None:
        """Write this version of the document, removing the previous one.

        Delete first, then write. The order matters: Qdrant has no
        transaction across two calls, and the two orders fail
        differently. Writing first and deleting after leaves two
        versions of the document if the process dies in between — the
        corpus fills with near-duplicates and every search returns
        both. Deleting first leaves the document *absent* if it dies,
        which a re-ingest fixes. Absence is recoverable; duplication
        is not.
        """
        self.delete_stale_chunks(doc_id, current_run_id)
        self.upsert(chunks, batch_size=batch_size)

    def count_chunks(self) -> int:
        """How many chunks the store holds."""
        try:
            return int(self.client.count(collection_name="documents", exact=True).count)
        except Exception:
            return 0

    def list_chunks(self) -> List[Dict[str, Any]]:
        """Every chunk in the corpus, in the shared `list_chunks` shape.

        A full corpus read — it exists so the lexical (BM25) index can
        be built from the store rather than maintained alongside it.
        It is called when the index is (re)built, not on the search
        path. Scrolling is paged so a large collection does not have
        to be held in one response.
        """
        out: List[Dict[str, Any]] = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name="documents",
                limit=512,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for p in points:
                payload = p.payload or {}
                page_number, section_path = source_fields(payload)
                out.append({
                    "chunk_id": str(payload.get("chunk_id") or p.id),
                    "doc_id": payload.get("doc_id", "") or "",
                    "text": payload.get("text", "") or "",
                    "page_number": page_number,
                    "section_path": section_path,
                    "element_type": payload.get("element_type", ""),
                    "is_parent": bool(payload.get("is_parent", False)),
                    "parent_id": payload.get("parent_id"),
                    "chunking_strategy": payload.get("chunking_strategy", ""),
                })
            if offset is None:
                break
        return out

    def close(self) -> None:
        """Release the client's connections."""
        close = getattr(self.client, "close", None)
        if callable(close):
            close()

    def health(self) -> bool:
        try: return self.client.get_collections() is not None
        except Exception: return False

    # ------------------------------------------------------------------
    # Retrieval protocol. Mirror the shape used by
    # the benchmark harness's _BenchQdrant + _BenchHelperDB so the
    # production adapter is drop-in for trovell.retrieval.retrieve_and_rerank.
    # ------------------------------------------------------------------

    @staticmethod
    def _hit_to_dict(h) -> Dict[str, Any]:
        """Map a qdrant_client ScoredPoint to the retrieval hit shape.
        Default `is_parent=False` and `parent_id=None` so legacy v0
        points (which never had those fields in their payload) flow
        through `search()` without TypeError downstream."""
        payload = h.payload or {}
        page_number, section_path = source_fields(payload)
        return {
            "id": str(h.id),
            "score": float(h.score or 0.0),
            "text": payload.get("text", ""),
            "doc_id": payload.get("doc_id", ""),
            "chunk_id": payload.get("chunk_id", str(h.id)),
            "page_number": page_number,
            "section_path": section_path,
            "element_type": payload.get("element_type", ""),
            "is_parent": bool(payload.get("is_parent", False)),
            "parent_id": payload.get("parent_id"),
            "chunking_strategy": payload.get("chunking_strategy", ""),
        }

    def collection_schema_version(self) -> int:
        """1 if the collection holds any v1 (parent-child) point, else 0.

        Empty collection, missing collection, or any error → 0 (v0
        legacy default — the helper treats that corpus as flat).

        This asks whether *any* point carries schema_version >= 1, so
        it scrolls for one match rather than counting them all: a
        filtered `count` walks every matching point, which is a
        collection scan. The scroll is served by the payload index
        created in `ensure_collection`, so the cost does not grow
        with the corpus.
        """
        from qdrant_client.models import FieldCondition, Filter, Range

        try:
            points, _ = self.client.scroll(
                collection_name="documents",
                scroll_filter=Filter(must=[
                    FieldCondition(key="schema_version", range=Range(gte=1)),
                ]),
                limit=1,
                with_payload=False,
                with_vectors=False,
            )
            return 1 if points else 0
        except Exception:
            return 0

    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        score_threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Flat v0 path: no filter. Legacy points and v1 children both
        returned; the caller sorts/dedups by score."""
        kwargs: Dict[str, Any] = {
            "collection_name": "documents",
            "query_vector": list(query_vector),
            "limit": int(top_k),
        }
        if score_threshold is not None:
            kwargs["score_threshold"] = float(score_threshold)
        hits = _qdrant_search(self.client, **kwargs)
        return [self._hit_to_dict(h) for h in hits]

    def search_children(
        self,
        query_vector: List[float],
        top_k: int = 5,
        score_threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """v1 path: filter `is_parent=False`. Returns children only;
        parents are excluded from the candidate set."""
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        kwargs: Dict[str, Any] = {
            "collection_name": "documents",
            "query_vector": list(query_vector),
            "limit": int(top_k),
            "query_filter": Filter(must=[
                FieldCondition(key="is_parent", match=MatchValue(value=False)),
            ]),
        }
        if score_threshold is not None:
            kwargs["score_threshold"] = float(score_threshold)
        hits = _qdrant_search(self.client, **kwargs)
        return [self._hit_to_dict(h) for h in hits]

    def retrieve_parents(
        self, parent_ids: List[str]
    ) -> Dict[str, Dict[str, Any]]:
        """Batch fetch parent points by id. Empty input → {} without
        touching the DB. Any error during the fetch → {}. Returned
        dict is keyed by `payload.chunk_id` (falling back to str(point
        id) when the payload omits chunk_id), matching the shape
        trovell.retrieval._resolve_parents expects at lines 561–569."""
        if not parent_ids:
            return {}
        try:
            points = self.client.retrieve(
                collection_name="documents",
                ids=list(parent_ids),
                with_payload=True,
                with_vectors=False,
            )
        except Exception:
            return {}
        out: Dict[str, Dict[str, Any]] = {}
        for p in points:
            payload = p.payload or {}
            key = str(payload.get("chunk_id") or p.id)
            page_number, section_path = source_fields(payload)
            out[key] = {
                "text": payload.get("text", ""),
                "page_number": page_number,
                "section_path": section_path,
                "element_type": payload.get("element_type", ""),
            }
        return out

class PgVectorAdapter:
    def __init__(self, conn_info: str):
        self.pool = _connection_pool_cls()(conn_info)

    def ensure_collection(self, name: str, dim: int) -> None:
        with self.pool.connection() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            # Check the existing table's embedding dimension (if any)
            # and fail clearly on mismatch. The previous stub at this
            # site did `pass` — silently creating a `chunks` table with
            # `embedding VECTOR({dim})` even when the table already
            # existed with a different dim, which produced vectors of
            # the wrong dim landing in a mismatched column.
            #
            # pgvector keeps the dimension itself in
            # `pg_attribute.atttypmod`: a `vector(3)` column has
            # atttypmod 3. There is no typmod header to subtract —
            # reading it as `dim + 4` made every existing table look
            # like it had dim -1, and the check then aborted the
            # startup of every deployment that had a corpus already.
            # (Measured on pgvector 0.5.1 and 1.0.0.)
            #
            # A column declared as a bare `vector` has atttypmod -1:
            # it takes any dimension, so there is nothing to compare
            # and nothing to refuse.
            #
            # The dimension is read here, but the mismatch is raised
            # at the end of the method, after the indexes have been
            # built: the check aborts the startup, and a corpus that
            # is already there still needs its indexes.
            #
            # `to_regclass('chunks')` returns NULL when the table does
            # not exist yet; the plain cast `'chunks'::regclass` raises
            # UndefinedTable, which made the pgvector backend fail at
            # startup on a fresh database — before CREATE TABLE could
            # run. The check below has to tolerate the table's absence.
            existing_dim = conn.execute(
                "SELECT atttypmod FROM pg_attribute "
                "WHERE attrelid = to_regclass('chunks') "
                "  AND attname = 'embedding'"
            ).fetchone()
            stored = None
            if existing_dim is not None:
                atttypmod = int(existing_dim[0])
                stored = atttypmod if atttypmod >= 0 else None

            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id UUID PRIMARY KEY,
                    doc_id TEXT,
                    ingest_run_id TEXT,
                    embedding VECTOR({dim}),
                    payload JSONB
                );
            """)

            # Index the payload's schema version, so the per-query
            # probe is an index seek rather than a scan of every
            # row's JSONB. Without it the probe parses the whole
            # table on every search.
            #
            # `CREATE INDEX CONCURRENTLY` cannot run inside a
            # transaction, and this connection is in one, so this is
            # the blocking form. It runs once, at startup, on a table
            # that is not yet being written to.
            try:
                with conn.transaction():
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_chunks_schema_version "
                        f"ON chunks ({_PG_SCHEMA_VERSION_EXPR})"
                    )
            except Exception as exc:
                log.warning(
                    "could not create the schema_version index on chunks "
                    "(%s: %s); the per-query schema probe will scan the "
                    "table instead of seeking",
                    type(exc).__name__, exc,
                )

        # The vector and doc_id indexes. They are created outside the
        # block above, so that the table's own transaction has been
        # committed: `CREATE INDEX CONCURRENTLY` waits for every
        # transaction that touched the table, and would otherwise wait
        # for this one.
        self._ensure_indexes()

        # The dimension mismatch is raised last, so that a corpus that
        # already exists still gets its indexes: the check below
        # aborts the startup, and the indexes are what the next
        # startup (with the dimension fixed) needs.
        if stored is not None and stored != dim:
            raise ValueError(
                f"PgVector table 'chunks' exists with embedding dim "
                f"{stored}, but config requests {dim}. Aborting to "
                f"prevent corruption. Re-create the table with the "
                f"correct dim or align EMBED_DIM with the table."
            )

    def _ensure_indexes(self) -> None:
        """Create the vector index and the doc_id index.

        `CREATE INDEX CONCURRENTLY` cannot run inside a transaction,
        so each index is built on its own connection in autocommit
        mode: indexing 100k chunks takes seconds, and the blocking
        form holds an exclusive lock on `chunks` for that whole time.

        A failed concurrent build leaves an INVALID index behind under
        the same name, and `IF NOT EXISTS` would then skip it forever
        — so an invalid index is dropped and built again.

        A missing index is a performance problem, not a correctness
        one: the searches still answer, they just scan. So a failure
        here is logged and startup continues.
        """
        with self.pool.connection() as conn:
            version = _pgvector_version(conn)
        for name, ddl, needs in _PG_INDEXES:
            if needs is not None and version is not None and version < needs:
                # The server is too old for this index. Say so, and
                # carry on: the searches still work, they just scan.
                log.warning(
                    "pgvector %d.%d does not support the %s index "
                    "(it needs %d.%d or newer); searches will be a "
                    "sequential scan until the server is upgraded",
                    version[0], version[1], name, needs[0], needs[1],
                )
                continue
            try:
                with self.pool.connection() as conn:
                    self._create_index_concurrently(conn, name, ddl)
            except Exception as exc:
                log.warning(
                    "could not create the %s index on chunks (%s: %s); "
                    "queries will fall back to a sequential scan",
                    name, type(exc).__name__, exc,
                )

    @staticmethod
    def _create_index_concurrently(conn, name: str, ddl: str) -> None:
        """Build one index, concurrently, on an autocommit connection."""
        autocommit = conn.autocommit
        try:
            conn.autocommit = True
            if _pg_index_valid(conn, name) is False:
                # A failed concurrent build leaves an INVALID index
                # behind under the same name, and `IF NOT EXISTS`
                # would skip it forever — so it is dropped and built
                # again.
                conn.execute(f'DROP INDEX CONCURRENTLY IF EXISTS "{name}"')
            try:
                conn.execute(
                    f'CREATE INDEX CONCURRENTLY IF NOT EXISTS "{name}" {ddl}'
                )
            except Exception:
                # The API and the worker both prepare the store at
                # startup, and they can reach this at the same moment.
                # One of them loses the race and its build fails with
                # a duplicate name — but the index the other one built
                # is the index we wanted.
                if not _pg_index_valid(conn, name):
                    raise
        finally:
            conn.autocommit = autocommit

    @retry(wait=wait_exponential(multiplier=1, min=2, max=10), stop=stop_after_attempt(3))
    def upsert(self, chunks: List[ChunkRecord], batch_size: int = 100) -> None:
        with self.pool.connection() as conn:
            _register_vector_fn()(conn)
            with conn.cursor() as cur:
                for chunk in chunks:
                    cur.execute(
                        "INSERT INTO chunks (chunk_id, doc_id, ingest_run_id, embedding, payload) VALUES (%s, %s, %s, %s, %s) ON CONFLICT (chunk_id) DO UPDATE SET embedding = EXCLUDED.embedding, payload = EXCLUDED.payload;",
                        (chunk.chunk_id, chunk.doc_id, chunk.ingest_run_id, chunk.embedding, chunk.model_dump_json(exclude={"embedding"}))
                    )

    @retry(wait=wait_exponential(multiplier=1, min=2, max=10), stop=stop_after_attempt(3))
    def delete_stale_chunks(self, doc_id: str, current_run_id: str) -> None:
        with self.pool.connection() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = %s AND ingest_run_id != %s", (doc_id, current_run_id))

    def replace_chunks(
        self,
        doc_id: str,
        chunks: List[ChunkRecord],
        current_run_id: str,
        batch_size: int = 100,
    ) -> None:
        """Write this version of the document, removing the previous one.

        Both statements run in one transaction, so the document is
        either the old version or the new one — never a mix, and never
        two copies.
        """
        with self.pool.connection() as conn:
            _register_vector_fn()(conn)
            with conn.transaction():
                conn.execute(
                    "DELETE FROM chunks WHERE doc_id = %s AND ingest_run_id != %s",
                    (doc_id, current_run_id),
                )
                with conn.cursor() as cur:
                    for chunk in chunks:
                        cur.execute(
                            "INSERT INTO chunks (chunk_id, doc_id, ingest_run_id, embedding, payload) "
                            "VALUES (%s, %s, %s, %s, %s) "
                            "ON CONFLICT (chunk_id) DO UPDATE SET "
                            "embedding = EXCLUDED.embedding, payload = EXCLUDED.payload;",
                            (
                                chunk.chunk_id,
                                chunk.doc_id,
                                chunk.ingest_run_id,
                                chunk.embedding,
                                chunk.model_dump_json(exclude={"embedding"}),
                            ),
                        )

    def count_chunks(self) -> int:
        """How many chunks the store holds."""
        try:
            with self.pool.connection() as conn:
                row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
                return int(row[0]) if row else 0
        except Exception:
            return 0

    def list_chunks(self) -> List[Dict[str, Any]]:
        """Every chunk in the corpus, in the shared `list_chunks` shape.
        """
        out: List[Dict[str, Any]] = []
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT chunk_id, doc_id, payload FROM chunks"
            ).fetchall()
        for row in rows:
            payload = row["payload"]
            if not isinstance(payload, dict):
                try:
                    payload = json.loads(payload or "{}")
                except (ValueError, TypeError):
                    payload = {}
            page_number, section_path = source_fields(payload)
            out.append({
                "chunk_id": str(row["chunk_id"]),
                "doc_id": row["doc_id"] or "",
                "text": payload.get("text", "") or "",
                "page_number": page_number,
                "section_path": section_path,
                "element_type": payload.get("element_type", ""),
                "is_parent": bool(payload.get("is_parent", False)),
                "parent_id": payload.get("parent_id"),
                "chunking_strategy": payload.get("chunking_strategy", ""),
            })
        return out

    def close(self) -> None:
        """Close the connection pool.

        The pool holds worker threads and open connections. Nothing
        closed it, so a process that reloaded, or one that was shut
        down, left them behind — and the pool's threads are not
        daemons, so the process could hang on the way out.
        """
        close = getattr(self.pool, "close", None)
        if callable(close):
            close()

    def health(self) -> bool:
        with _quiet_pool_logs():
            try:
                with self.pool.connection() as conn:
                    return conn.execute("SELECT 1;").fetchone()[0] == 1
            except Exception:
                return False

    # ------------------------------------------------------------------
    # Retrieval protocol (Task B, 2026-10-10). Same hit-dict shape as
    # QdrantAdapter so trovell.retrieval.retrieve_and_rerank is backend-
    # agnostic. `score = 1 - (embedding <=> query)` for cosine
    # similarity (pgvector operator; lower distance = closer).
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_hit(chunk_id, doc_id, payload, score) -> Dict[str, Any]:
        """Map a (chunk_id, doc_id, payload, score) row to the hit
        shape. `chunk_id` is the UUID primary key; `id` mirrors it
        so callers can use either interchangeably."""
        payload = payload or {}
        page_number, section_path = source_fields(payload)
        return {
            "id": str(chunk_id),
            "score": float(score),
            "text": payload.get("text", ""),
            "doc_id": doc_id or "",
            "chunk_id": str(chunk_id),
            "page_number": page_number,
            "section_path": section_path,
            "element_type": payload.get("element_type", ""),
            "is_parent": bool(payload.get("is_parent", False)),
            "parent_id": payload.get("parent_id"),
            "chunking_strategy": payload.get("chunking_strategy", ""),
        }

    def collection_schema_version(self) -> int:
        """1 if the corpus holds any v1 (parent-child) chunk, else 0.

        Empty table or any error → 0 (legacy default).

        The value is read through `idx_chunks_schema_version`, an
        index over the payload's `schema_version` (created in
        `ensure_collection`). The query used to scan every row's JSONB
        on every search; this is a single index seek, and it no longer
        grows with the corpus.

        The `MAX` here is only used to answer "is there a v1 chunk" —
        the schema version is 1 for a v1 chunk and 0 otherwise, so the
        highest one is 1 exactly when one exists. A row whose
        `schema_version` is not a number used to make the bare `::int`
        cast raise, which failed the whole probe and made the caller
        read the corpus as flat; the guarded expression skips that row
        and lets the rest of the corpus answer.
        """
        try:
            with self.pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        f"SELECT MAX({_PG_SCHEMA_VERSION_EXPR}) FROM chunks"
                    )
                    (version,) = cur.fetchone()
            return 1 if version is not None and int(version) >= 1 else 0
        except Exception:
            return 0

    def _vector_search(
        self,
        query_vector: List[float],
        top_k: int,
        score_threshold: Optional[float],
        where_clause: str = "",
        where_params: tuple = (),
    ) -> List[Dict[str, Any]]:
        """Shared SELECT for `search` and `search_children`. Cosine
        similarity is `1 - (embedding <=> %s::vector)`. `where_clause`
        gates the v1 `is_parent` filter; passed as a parameterizable
        SQL fragment because pgvector's `<=>` operator doesn't bind
        into a single placeholder."""
        qvec = list(query_vector)
        threshold_sql = ""
        threshold_params: List[Any] = []
        if score_threshold is not None:
            threshold_sql = (
                " AND 1 - (embedding <=> %s::vector) >= %s"
                if where_clause
                else " WHERE 1 - (embedding <=> %s::vector) >= %s"
            )
            threshold_params = [qvec, float(score_threshold)]

        sql = (
            "SELECT chunk_id, doc_id, payload, "
            "1 - (embedding <=> %s::vector) AS score "
            f"FROM chunks{where_clause}{threshold_sql} "
            "ORDER BY embedding <=> %s::vector LIMIT %s"
        )
        params = [qvec, *where_params, *threshold_params, qvec, int(top_k)]
        with self.pool.connection() as conn:
            _register_vector_fn()(conn)
            with conn.cursor() as cur:
                cur.execute(sql, tuple(params))
                rows = cur.fetchall()
        return [
            self._row_to_hit(chunk_id, doc_id, payload, score)
            for (chunk_id, doc_id, payload, score) in rows
        ]

    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        score_threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Flat v0 path: no filter. v0 + v1 corpus both surface."""
        return self._vector_search(query_vector, top_k, score_threshold)

    def search_children(
        self,
        query_vector: List[float],
        top_k: int = 5,
        score_threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """v1 path: filter `is_parent = false` via JSONB lookup.
        Legacy rows without the field default to `false` via
        COALESCE so the helper's v1/v0 branching stays correct.

        The filter is the same expression the partial vector index is
        built on, so the filter is satisfied by the index itself and
        the search still returns `top_k` rows."""
        return self._vector_search(
            query_vector,
            top_k,
            score_threshold,
            where_clause=f" WHERE {_PG_IS_PARENT_FALSE}",
        )

    def retrieve_parents(
        self, parent_ids: List[str]
    ) -> Dict[str, Dict[str, Any]]:
        """Batch fetch parents by chunk_id. Empty input → {} without
        touching the DB. Any error → {}. Keyed by chunk_id (UUID
        string) — matches the Qdrant adapter shape so the helper
        is backend-agnostic."""
        if not parent_ids:
            return {}
        try:
            with self.pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT chunk_id, payload FROM chunks "
                        "WHERE chunk_id = ANY(%s::uuid[])",
                        (list(parent_ids),),
                    )
                    rows = cur.fetchall()
        except Exception:
            return {}
        out: Dict[str, Dict[str, Any]] = {}
        for chunk_id, payload in rows:
            if payload is None:
                payload = {}
            page_number, section_path = source_fields(payload)
            out[str(chunk_id)] = {
                "text": payload.get("text", ""),
                "page_number": page_number,
                "section_path": section_path,
                "element_type": payload.get("element_type", ""),
            }
        return out