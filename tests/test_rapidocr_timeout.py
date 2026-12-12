"""Tests for the RapidOCR timeout (issue #103).

`RapidOCRAdapter.transcribe` used to call the ONNX engine directly on
the calling thread, so a pathological image hung the caller for ever.
The adapter's own `timeout` was stored and never read.

These tests pin the contract of the bounded call:

  * a call that finishes in time returns its text and records nothing;
  * a call that hangs returns "" within the timeout and is recorded as
    a failure, and the *caller* is released;
  * a call whose engine raises is still recorded, with the exception;
  * an engine that returns no lines is still recorded as an empty page;
  * the OCR fallback retry still does not double-count a failure;
  * the worker thread is a daemon, so a wedged inference cannot hold
    the process open at shutdown.

The engine is stubbed rather than run: the behaviour under test is the
timeout, not the OCR model. The real engine is exercised by the
corpus fingerprint in `scripts/corpus_fingerprint_ocr.py`.
"""
from __future__ import annotations

import threading
import time

from trovell.ocr_adapter import OcrFailureCounter, RapidOCRAdapter


def _adapter(engine, timeout: float = 0.2) -> RapidOCRAdapter:
    """A RapidOCRAdapter with the engine swapped out.

    The constructor loads the ONNX models and needs the optional
    `rapidocr-onnxruntime` extra; the timeout behaviour lives in
    `transcribe`, so the test builds the instance directly rather than
    requiring the extra.
    """
    adapter = RapidOCRAdapter.__new__(RapidOCRAdapter)
    OcrFailureCounter.__init__(adapter)
    adapter.lang = "eng"
    adapter.timeout = timeout
    adapter._engine = engine
    return adapter


def _hanging_engine(release: threading.Event):
    """An engine that blocks until `release` is set.

    It returns afterwards, so the abandoned worker thread finishes and
    the test does not leak a thread past the end of the suite.
    """
    def hang(_image_bytes):
        release.wait(30)
        return ([[None, "too late", 0.9]], 0.1)
    return hang


def test_a_call_that_finishes_in_time_returns_its_text():
    def engine(_image_bytes):
        return ([[None, "hello", 0.9], [None, "world", 0.8]], 0.1)

    adapter = _adapter(engine, timeout=5.0)
    assert adapter.transcribe(b"an image") == "hello\nworld"
    assert adapter.failures == 0
    assert adapter.last_error == ""


def test_a_hanging_engine_returns_empty_within_the_timeout():
    release = threading.Event()
    adapter = _adapter(_hanging_engine(release), timeout=0.2)
    try:
        started = time.monotonic()
        text = adapter.transcribe(b"not really an image")
        elapsed = time.monotonic() - started
    finally:
        release.set()

    assert text == ""
    # The caller waited for the timeout, and no longer than it: the
    # whole point of the fix is that this call returns.
    assert elapsed < 5.0, f"took {elapsed:.2f}s for a 0.2s timeout"


def test_a_timeout_is_recorded_as_an_ocr_failure():
    release = threading.Event()
    adapter = _adapter(_hanging_engine(release), timeout=0.2)
    try:
        assert adapter.transcribe(b"not really an image") == ""
    finally:
        release.set()

    assert adapter.failures == 1
    assert "timed out" in adapter.last_error.lower()


def test_an_engine_that_raises_is_recorded_as_a_failure():
    def boom(_image_bytes):
        raise RuntimeError("the engine fell over")

    adapter = _adapter(boom, timeout=5.0)
    assert adapter.transcribe(b"not an image") == ""
    assert adapter.failures == 1
    assert "fell over" in adapter.last_error


def test_an_engine_that_returns_no_lines_is_recorded_as_an_empty_page():
    def engine(_image_bytes):
        return ([], 0.1)

    adapter = _adapter(engine, timeout=5.0)
    assert adapter.transcribe(b"a blank page") == ""
    assert adapter.failures == 1
    assert "empty" in adapter.last_error.lower()


def test_the_ocr_fallback_retry_does_not_count_the_failure_twice():
    """`transcribe_for_fallback` suppresses failure recording for its
    retry. The suppression is thread-local, so it must still apply when
    the engine runs on the adapter's worker thread."""
    release = threading.Event()
    adapter = _adapter(_hanging_engine(release), timeout=0.2)
    try:
        assert adapter.transcribe_for_fallback(b"not really an image") == ""
    finally:
        release.set()

    assert adapter.failures == 0


def test_the_failure_is_counted_on_the_calling_thread():
    """The failure counter is thread-local, and it is read on the parse
    thread. A failure recorded on the worker thread would be invisible
    to the ingest that reports it."""
    release = threading.Event()
    adapter = _adapter(_hanging_engine(release), timeout=0.2)
    try:
        assert adapter.transcribe(b"not really an image") == ""
    finally:
        release.set()

    # Read on the calling thread, which is where it was recorded.
    assert adapter.failures == 1


def test_the_timeout_does_not_hold_the_process_open_at_shutdown():
    """The worker is a daemon thread. A `ThreadPoolExecutor` joins its
    workers from an atexit hook, so a wedged inference would hold the
    process open through a `docker stop`'s grace period."""
    release = threading.Event()
    adapter = _adapter(_hanging_engine(release), timeout=0.05)
    try:
        adapter.transcribe(b"not really an image")
    finally:
        release.set()

    workers = [
        t for t in threading.enumerate()
        if t.name == "rapidocr-transcribe"
    ]
    assert workers, "the engine did not run on a worker thread"
    assert all(t.daemon for t in workers), (
        "a non-daemon worker thread would keep the process alive at exit"
    )


def test_a_wedged_call_does_not_block_the_next_page():
    """A wedged inference cannot be interrupted, so its thread keeps
    running. The next page must still be OCR'd: the engine is not
    serialized behind the stuck call, and a caller must not wait for
    it."""
    release = threading.Event()
    adapter = _adapter(_hanging_engine(release), timeout=0.1)
    try:
        assert adapter.transcribe(b"the bad page") == ""

        adapter._engine = lambda _b: ([[None, "ok", 0.9]], 0.1)
        started = time.monotonic()
        assert adapter.transcribe(b"a good page") == "ok"
        elapsed = time.monotonic() - started
    finally:
        release.set()

    assert elapsed < 5.0, f"the good page waited {elapsed:.2f}s"
