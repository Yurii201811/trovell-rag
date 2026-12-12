"""Tests for the OCR timeout configuration.

`OCR_TIMEOUT` sets how long one page may take to OCR. It was
hardcoded at 30 s in both adapters' signatures and never read from the
environment, so an operator could not raise it for a slow page or lower
it for a fast one.

A timeout of 0 means "no deadline" — the same convention as
`WORKER_JOB_TIMEOUT` and `MAX_VISION_QUEUE_BYTES`. Both adapters have
to agree on it: pytesseract treats a falsy timeout as "wait for ever",
and the RapidOCR path must not read `join(0)` as "timed out
immediately".
"""
from __future__ import annotations

import threading
import time

from trovell.config import DEFAULTS
from trovell.ocr_adapter import (
    DEFAULT_OCR_TIMEOUT,
    OcrFailureCounter,
    RapidOCRAdapter,
    build_ocr_adapter,
)


def _adapter(engine, timeout: float) -> RapidOCRAdapter:
    adapter = RapidOCRAdapter.__new__(RapidOCRAdapter)
    OcrFailureCounter.__init__(adapter)
    adapter.lang = "eng"
    adapter.timeout = timeout
    adapter._engine = engine
    return adapter


def test_ocr_timeout_has_a_default():
    assert DEFAULTS["OCR_TIMEOUT"] == "30"
    assert DEFAULT_OCR_TIMEOUT == 30.0


def test_the_timeout_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("OCR_TIMEOUT", "12.5")
    monkeypatch.setenv("OCR_PROVIDER", "rapidocr")
    adapter = build_ocr_adapter(provider="rapidocr", lang="eng")
    assert adapter.timeout == 12.5


def test_an_unset_timeout_uses_the_default(monkeypatch):
    monkeypatch.delenv("OCR_TIMEOUT", raising=False)
    monkeypatch.setenv("OCR_PROVIDER", "rapidocr")
    adapter = build_ocr_adapter(provider="rapidocr", lang="eng")
    assert adapter.timeout == DEFAULT_OCR_TIMEOUT


def test_an_unparseable_timeout_falls_back_to_the_default(monkeypatch):
    monkeypatch.setenv("OCR_TIMEOUT", "not-a-number")
    monkeypatch.setenv("OCR_PROVIDER", "rapidocr")
    adapter = build_ocr_adapter(provider="rapidocr", lang="eng")
    assert adapter.timeout == DEFAULT_OCR_TIMEOUT


def test_a_zero_timeout_means_no_deadline():
    """`join(0)` returns immediately, which would report every page as
    a timeout. A timeout of 0 must wait for the engine instead."""
    def slow(_image_bytes):
        time.sleep(0.3)
        return ([[None, "slow but finished", 0.9]], 0.1)

    adapter = _adapter(slow, timeout=0)
    started = time.monotonic()
    text = adapter.transcribe(b"an image")
    elapsed = time.monotonic() - started

    assert text == "slow but finished"
    assert elapsed >= 0.2, f"returned after {elapsed:.2f}s; it did not wait"
    assert adapter.failures == 0


def test_both_adapters_share_the_same_default():
    """The two adapters used to carry their own copy of 30.0."""
    from trovell.ocr_adapter import TesseractOCRAdapter

    assert TesseractOCRAdapter.__init__.__defaults__[-1] == DEFAULT_OCR_TIMEOUT
    assert RapidOCRAdapter.__init__.__defaults__[-1] == DEFAULT_OCR_TIMEOUT


def test_the_env_example_documents_the_setting():
    from pathlib import Path

    repo = Path(__file__).resolve().parent.parent
    text = (repo / ".env.example").read_text(encoding="utf-8")
    assert "OCR_TIMEOUT=" in text, ".env.example does not document OCR_TIMEOUT"


def test_a_wedged_engine_does_not_hold_the_process_open():
    """A `ThreadPoolExecutor` joins its workers from an atexit hook, so
    a wedged inference would hold the process open through a `docker
    stop`'s grace period."""
    release = threading.Event()

    def hang(_image_bytes):
        release.wait(30)
        return ([[None, "too late", 0.9]], 0.1)

    adapter = _adapter(hang, timeout=0.05)
    try:
        adapter.transcribe(b"an image")
    finally:
        release.set()

    workers = [
        t for t in threading.enumerate() if t.name == "rapidocr-transcribe"
    ]
    assert workers, "the engine did not run on a worker thread"
    assert all(t.daemon for t in workers)
