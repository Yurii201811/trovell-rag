"""
tests/test_container_corpus_shared.py

Regression test for the container deployment writing to two corpora.

The job queue and the corpus both have to live on the shared volume
(`trovell-data:/data`). The queue was pinned there with `JOB_DB_PATH`.
The corpus was not pinned at all: `LOCAL_DB_PATH` defaults to the
*relative* name `trovell_local.db`, and a relative path is resolved
against the working directory (`/app` in the container) unless
`TROVELL_DATA_DIR` says otherwise. The API and the worker each wrote to
their own copy of the corpus, inside their own container layer, and
nothing said so.

This is the container-path repeat of R-01. The Python side was fixed
to build one store everywhere (`build_store`); the container's
environment was never pinned, so the fix never reached the shipped
image. It stayed masked because `.env.docker` hardcodes
`VECTOR_DB=qdrant` — a service both containers reach by name. The
moment an operator switches to SQLite, the documented default, the two
corpora appear.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DOCKERFILE = _REPO_ROOT / "Dockerfile"
_ENV_DOCKER = _REPO_ROOT / ".env.docker"
_COMPOSE = _REPO_ROOT / "docker-compose.yml"


# ---------------------------------------------------------------------------
# The shipped container configuration
# ---------------------------------------------------------------------------


def _dockerfile_env() -> dict:
    """The environment the image sets, as a mapping.

    The `ENV` instruction spans several lines with backslash
    continuations, so the keys are read out of the whole file rather
    than line by line.
    """
    text = _DOCKERFILE.read_text()
    env = {}
    for key in ("JOB_DB_PATH", "TROVELL_DATA_DIR"):
        match = re.search(rf"{key}=(\S+)", text)
        assert match, f"the image sets no {key}"
        env[key] = match.group(1)
    return env


def _env_docker() -> dict:
    """The environment compose gives the containers."""
    env = {}
    for line in _ENV_DOCKER.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        env[key.strip()] = value.strip()
    return env


def test_the_image_pins_the_corpus_to_the_shared_volume():
    env = _dockerfile_env()
    assert env["TROVELL_DATA_DIR"] == "/data", (
        "the image does not pin the corpus to the shared volume, so the "
        "local store resolves it against the working directory (/app) — "
        "the container's own writable layer, which the worker never sees"
    )


def test_the_compose_env_file_pins_the_corpus_to_the_shared_volume():
    """compose's `env_file` overrides the image's `ENV`, so the env file
    has to carry the same value or it silently wins with something else."""
    env = _env_docker()
    assert env.get("TROVELL_DATA_DIR") == "/data", (
        "compose overrides the image's environment with .env.docker, so "
        ".env.docker has to pin the corpus to the shared volume too"
    )


def test_the_corpus_and_the_job_queue_are_on_the_same_volume():
    """Both are files on the same mounted volume, so both containers see
    them — and a relative corpus path sees neither."""
    for name, env in (("image", _dockerfile_env()), ("compose", _env_docker())):
        data_dir = env["TROVELL_DATA_DIR"]
        assert env["JOB_DB_PATH"].startswith(data_dir + "/"), (
            f"the {name} puts the job queue on {env['JOB_DB_PATH']} and the "
            f"corpus on {data_dir} — different volumes"
        )


def test_both_services_mount_the_shared_volume():
    """The api and the worker each get the shared volume, and each get
    the same one."""
    text = _COMPOSE.read_text()
    assert "trovell-data:/data" in text, "the shared volume is not mounted"
    # `api` and `worker` both inherit the anchor that carries it.
    assert text.count("<<: *trovell-common") == 2, (
        "the api and the worker must both inherit the volume mount — one "
        "of them is not sharing the volume the other one is"
    )


def test_qdrant_healthcheck_uses_perl_without_dev_tcp():
    text = _COMPOSE.read_text()
    match = re.search(r"(?ms)^  qdrant:\n(.*?)(?=^  \w+:|\Z)", text)
    assert match, "the Qdrant service is missing from compose"
    healthcheck = match.group(1)
    assert "- perl\n" in healthcheck, "the Qdrant healthcheck does not run Perl directly"
    assert "$$socket" in healthcheck and "$$status" in healthcheck, (
        "Perl variables must be escaped from Compose interpolation"
    )
    assert "/dev/tcp" not in healthcheck, "the Qdrant healthcheck relies on Bash /dev/tcp"


def test_the_pgvector_image_is_pinned():
    """The image tag decides the pgvector version and the PostgreSQL
    major version.

    The adapter needs pgvector 0.5 or newer for the vector index, and
    a floating tag makes both of those change under a running
    deployment — the database stops starting on its own data
    directory, and the index the adapter builds disappears.
    """
    text = _COMPOSE.read_text()
    match = re.search(r"(?ms)^  pgvector:\n(.*?)(?=^  \w+:|\Z)", text)
    assert match, "the pgvector service is missing from compose"
    image = re.search(r"image:\s*(\S+)", match.group(1))
    assert image, "the pgvector service has no image"
    assert ":" in image.group(1), (
        f"the pgvector image {image.group(1)!r} is not pinned to a version"
    )
    assert not image.group(1).endswith(":latest"), (
        f"the pgvector image {image.group(1)!r} floats to whatever is newest"
    )


# ---------------------------------------------------------------------------
# The behaviour the configuration buys
# ---------------------------------------------------------------------------


def _container_env(monkeypatch, data_dir: Path) -> None:
    """Apply the shipped container environment, with the data directory
    pointed at a temporary directory (the real one is `/data`).

    The *value* comes from the shipped files, not from this test, so
    that removing `TROVELL_DATA_DIR` from the image or from the env
    file breaks these tests too — which is the regression they exist
    for.
    """
    env = _env_docker()
    image = _dockerfile_env()
    # compose's `env_file` overrides the image's `ENV`, so the env file
    # is what the containers actually run with; the image's value is the
    # fallback for a `docker run` of the image alone.
    shipped = env.get("TROVELL_DATA_DIR") or image.get("TROVELL_DATA_DIR")
    assert shipped, (
        "the shipped container configuration pins no data directory, so the "
        "corpus resolves against the working directory"
    )
    monkeypatch.setenv("TROVELL_DATA_DIR", str(data_dir))
    monkeypatch.setenv("JOB_DB_PATH", env["JOB_DB_PATH"])
    # The shipped file selects qdrant — a service both containers reach
    # by name, so it has no corpus-path problem. The local store is the
    # one that lives in a file, so that is the one that has to be tested.
    monkeypatch.setenv("VECTOR_DB", "sqlite")
    # Unset the path, so the default — a relative name — applies, which
    # is what the container actually runs with.
    monkeypatch.setenv("LOCAL_DB_PATH", "")


def test_a_relative_corpus_path_lands_on_the_shared_volume(monkeypatch, tmp_path):
    """With `TROVELL_DATA_DIR` set, the default corpus name resolves onto
    the shared volume instead of the working directory."""
    from trovell.config import data_path

    _container_env(monkeypatch, tmp_path)
    corpus = data_path("LOCAL_DB_PATH", "trovell_local.db")
    assert corpus.parent == tmp_path, (
        f"the corpus resolved to {corpus}, which is not on the shared volume"
    )


def test_the_api_and_the_worker_resolve_one_corpus(monkeypatch, tmp_path):
    from trovell import main as main_module, worker as worker_module

    _container_env(monkeypatch, tmp_path)
    monkeypatch.setattr(main_module, "_db", None)

    api_store = main_module._build_db()
    worker_store = worker_module._build_db()

    assert api_store.path == worker_store.path, (
        f"the API writes to {api_store.path} and the worker to "
        f"{worker_store.path} — two corpora"
    )


def test_a_document_the_worker_ingests_is_visible_to_the_api(monkeypatch, tmp_path):
    """The end-to-end consequence: the API must find what the worker
    wrote."""
    from trovell import main as main_module, worker as worker_module
    from trovell.models import ChunkRecord, SourceMetadata

    _container_env(monkeypatch, tmp_path)
    monkeypatch.setattr(main_module, "_db", None)

    worker_store = worker_module._build_db()
    api_store = main_module._build_db()

    worker_store.ensure_collection("documents", 8)
    worker_store.replace_chunks(
        "doc-1",
        [
            ChunkRecord(
                doc_id="doc-1",
                chunk_id="chunk-1",
                ingest_run_id="run-1",
                text="text",
                embedding=[0.1] * 8,
                element_type="paragraph",
                source=SourceMetadata(file_name="a.pdf", page_number=1),
                char_span=(0, 4),
                content_hash="hash-1",
            )
        ],
        "run-1",
    )

    assert api_store.count_chunks() == 1, (
        "the API cannot see the document the worker ingested — they are "
        "writing to different corpora"
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__]))
