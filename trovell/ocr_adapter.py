"""
ocr_adapter.py

Optional, opt-in OCR adapters for scanned pages and image-only documents.
The rest of the system runs fine without this — users can install
`trovell-rag[ocr]` (and the host-side Tesseract binary) anytime.

Two providers, selected by the ``OCR_PROVIDER`` env var:

* ``tesseract`` (default) — `TesseractOCRAdapter`. Needs the Python
  wrapper *and* the Tesseract binary on PATH. Mature, broad language
  coverage.
* ``rapidocr`` — `RapidOCRAdapter`. pip-only, no system binary. PP-OCRv4
  packaged as ONNX Runtime; the models ship inside the wheel, so there
  is no download on first use. Better on CJK / Indic / mixed-script
  scans, where Tesseract gives up.

Both implement the OcrAdapterProtocol from universal_parser.py:
    transcribe(image_bytes, lang=None) -> str
    health() -> bool

Use :func:`build_ocr_adapter` to construct the right one from the
environment; it is what `trovell.main`, `trovell.worker` and the CLI all
call, so the three entry points cannot disagree about which provider
is in play.

Tesseract's constructor probes the binary eagerly so a missing install
fails with an actionable RuntimeError at server boot, not a confusing
traceback on first upload.
"""

from __future__ import annotations

import io
import logging
import os
import threading
from typing import Any, Dict, Optional, Tuple

log = logging.getLogger("ingest.ocr")

#: How long a single page may take to OCR, in seconds.
#:
#: Both adapters bound a page by this. Tesseract runs the binary as a
#: subprocess and kills it on timeout; RapidOCR cannot interrupt an ONNX
#: inference, so it gives up on the call and lets the daemon thread
#: finish on its own.
#:
#: Overridable with the ``OCR_TIMEOUT`` environment variable — a slow
#: page is a page worth waiting for, and the right threshold depends
#: on the page (a scanned form and a full page of dense text differ).
DEFAULT_OCR_TIMEOUT = 30.0

__all__ = [
    "OcrFailureCounter",
    "TesseractOCRAdapter",
    "RapidOCRAdapter",
    "build_ocr_adapter",
    "DEFAULT_OCR_TIMEOUT",
]


class OcrFailureCounter:
    """The failure accounting shared by both OCR adapters.

    An OCR failure used to be invisible: the adapter returned an empty
    string, the page contributed no text, and the document was
    reported as ingested. The count is what lets the ingest say so.

    The count is **per thread**, which is what makes it per document.
    The adapter is a process-wide singleton shared by every request,
    and two documents can be parsed at the same time — `/ingest` runs
    INGEST_CONCURRENCY parses at once, and `/preview` parses on a
    thread of its own. A single counter on the adapter was shared by
    all of them: one document's reset wiped another's count, and one
    document's failures were reported against another.

    Every OCR call for a document happens on that document's parse
    thread (the vision calls are threaded, the OCR ones are not), so a
    thread-local counter is a per-document counter. Read it on the
    thread that ran the parse — the same rule as the parser's other
    per-parse state.
    """

    def __init__(self) -> None:
        self._local = threading.local()

    def transcribe(self, image_bytes: bytes, lang: Optional[str] = None) -> str:
        """Extract text from one image. Each concrete adapter implements
        this; the base class only carries the failure accounting.

        It is declared here because `transcribe_for_fallback` calls it,
        and because it is the adapter contract the parser uses.
        """
        raise NotImplementedError

    @property
    def failures(self) -> int:
        """How many pages did not come back."""
        return getattr(self._local, "failures", 0)

    @property
    def last_error(self) -> str:
        """Why the last page did not come back."""
        return getattr(self._local, "last_error", "")

    def _record_failure(self, reason: str) -> None:
        if getattr(self._local, "suppress_failures", False):
            return
        self._local.failures = self.failures + 1
        self._local.last_error = reason

    def transcribe_for_fallback(self, image_bytes: bytes) -> str:
        """Retry OCR without counting the same page as a second failure."""
        was_suppressed = getattr(self._local, "suppress_failures", False)
        self._local.suppress_failures = True
        try:
            return self.transcribe(image_bytes)
        finally:
            self._local.suppress_failures = was_suppressed

    def reset_failures(self) -> None:
        """Start counting again — called at the start of each document,
        on the thread that will parse it."""
        self._local.failures = 0
        self._local.last_error = ""


class TesseractOCRAdapter(OcrFailureCounter):
    # -- failure accounting ------------------------------------------------
    #
    # An OCR failure used to be invisible: the adapter returned an empty
    # string, the page contributed no text, and the document was
    # reported as ingested. The count is what lets the ingest say so.
    # The accounting itself lives in OcrFailureCounter, which both
    # adapters share.

    """Synchronous single-image text extraction via Tesseract. Use this
    when the vision adapter isn't configured (no Ollama vision model,
    no hosted API) and you still want scanned content indexed as text.

    Returns plain text — no descriptions, no metadata, no coordinates.
    The vision adapter is the richer path (caption + chart/diagram
    description); this is the deterministic fallback for users who
    either don't have a vision model or want a pure-OCR pipeline.
    """

    def __init__(self, lang: str = "eng", tesseract_cmd: Optional[str] = None,
                 timeout: float = DEFAULT_OCR_TIMEOUT):
        super().__init__()
        try:
            import pytesseract
        except ImportError as exc:
            raise RuntimeError(
                "pytesseract is required for OCR. Install with: "
                "pip install \"trovell-rag[ocr]\""
            ) from exc

        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
        else:
            from trovell.config import env_str

            configured = env_str("TESSERACT_CMD")
            if configured:
                pytesseract.pytesseract.tesseract_cmd = configured

        # Probe the binary NOW so a missing install fails with a clear,
        # actionable message at server boot — not a confusing
        # TesseractNotFoundError on the first scanned upload.
        try:
            pytesseract.get_tesseract_version()
        except Exception as exc:
            raise RuntimeError(
                "Tesseract binary not found on PATH. Install it (apt/brew/apk) "
                "or set the TESSERACT_CMD "
                f"env var to its full path. Underlying error: {exc}"
            ) from exc

        self.lang = lang
        self.timeout = timeout
        log.info("TesseractOCRAdapter ready (lang=%s)", lang)

    def transcribe(self, image_bytes: bytes, lang: Optional[str] = None) -> str:
        """Extract text via OCR. Never throws — always returns a string
        (possibly empty) so a problematic image becomes an empty caption
        chunk rather than a crashed job. OCR is synchronous by design:
        pages are processed sequentially, a single page at 150 dpi is
        sub-second, and queueing adds no value here.

        A failure is counted, not swallowed: `self.failures` says how
        many pages did not come back, and `self.last_error` says why.
        Before this, an OCR failure was a log line and an empty page,
        and the document was reported as ingested — which is how a
        scanned PDF ends up in the corpus with no text in it and
        nothing in the job row to say so.
        """
        try:
            import pytesseract
            from PIL import Image

            img = Image.open(io.BytesIO(image_bytes))
            text = pytesseract.image_to_string(
                img, lang=lang or self.lang, timeout=self.timeout,
            ).strip()
            if not text:
                self._record_failure("the page came back empty")
            return text
        except Exception as exc:
            self._record_failure(f"{type(exc).__name__}: {exc}")
            log.warning("OCR transcription failed (%s: %s)", type(exc).__name__, exc)
            return ""

    def health(self) -> bool:
        try:
            import pytesseract
            pytesseract.get_tesseract_version()
            return True
        except Exception:
            return False


class RapidOCRAdapter(OcrFailureCounter):
    # -- failure accounting ------------------------------------------------
    #
    # An OCR failure used to be invisible: the adapter returned an empty
    # string, the page contributed no text, and the document was
    # reported as ingested. The count is what lets the ingest say so.
    # The accounting itself lives in OcrFailureCounter, which both
    # adapters share.

    """PP-OCRv4 via ONNX Runtime. No system binary, no model download.

    The models ship inside the `rapidocr-onnxruntime` wheel, so the
    first call does not reach out to the network — which is the whole
    reason to prefer this provider over Tesseract in a container.

    Language coverage is the trade-off: the bundled recognition model
    covers Chinese and English. `OCR_LANG` is accepted for interface
    parity with Tesseract and is ignored when it names a language the
    model cannot read; the adapter logs that once at construction
    rather than silently producing garbage.
    """

    #: Languages the bundled PP-OCRv4 recognition model covers.
    SUPPORTED_LANGS = frozenset({"eng", "en", "chi", "ch", "zh", "zho"})

    def __init__(self, lang: str = "eng", timeout: float = DEFAULT_OCR_TIMEOUT):
        super().__init__()
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as exc:
            raise RuntimeError(
                "rapidocr-onnxruntime is required for OCR_PROVIDER=rapidocr. "
                "Install with: pip install trovell-rag[ocr]"
            ) from exc

        if lang and lang.strip().lower() not in self.SUPPORTED_LANGS:
            log.warning(
                "OCR_PROVIDER=rapidocr with OCR_LANG=%s: the bundled PP-OCRv4 "
                "model reads Chinese and English only. Use "
                "OCR_PROVIDER=tesseract for other languages.",
                lang,
            )

        # Constructing the engine loads the ONNX models (~1-2 s). It is
        # done here rather than lazily so a broken install fails at boot
        # with a clear message, matching Tesseract's behaviour.
        # ONNX Runtime's default is one thread per core, per session.
        # Three sessions (detector, classifier, recogniser) times ten
        # cores is thirty threads, and a process that is also holding
        # another library's thread pool can exhaust the limit and take
        # the process down with a segfault. OCR is not throughput
        # critical on a page, so the sessions are pinned to a small
        # number of threads.
        threads = max(1, int(os.environ.get("TROVELL_OCR_THREADS", "2")))
        try:
            self._engine = RapidOCR(
                det_intra_op_num_threads=threads,
                det_inter_op_num_threads=1,
                cls_intra_op_num_threads=threads,
                cls_inter_op_num_threads=1,
                rec_intra_op_num_threads=threads,
                rec_inter_op_num_threads=1,
            )
        except Exception as exc:
            raise RuntimeError(
                f"RapidOCR failed to initialize ({type(exc).__name__}: {exc}). "
                "Reinstall with: pip install --force-reinstall trovell-rag[ocr]"
            ) from exc

        self.lang = lang
        self.timeout = timeout
        log.info("RapidOCRAdapter ready (lang=%s)", lang)

    def transcribe(self, image_bytes: bytes, lang: Optional[str] = None) -> str:
        """Extract text via PP-OCRv4. Never throws — returns a string.

        The engine returns one entry per detected text line
        ([box, text, score]); the lines are joined with newlines in
        reading order.

        `lang` is accepted for parity with the Tesseract adapter, which
        can be pointed at another language's data files per call. The
        bundled PP-OCRv4 model reads Chinese and English and cannot be
        switched per call, so the per-call override is ignored here and
        the adapter's own `lang` (validated at construction) is used.
        No caller passes it — the parser always lets the adapter
        decide — so this only keeps the two adapters interchangeable.

        The call is bounded by ``self.timeout``, like the Tesseract
        path. An ONNX inference cannot be interrupted, so the engine
        runs on a worker thread and the caller stops waiting once the
        timeout passes: a pathological image returns "" as a recorded
        OCR failure instead of hanging the calling thread for ever.

        The worker is a plain daemon thread, deliberately not a
        ``ThreadPoolExecutor`` worker. An executor joins its workers
        from an atexit hook, so one wedged inference would hold the
        process open at shutdown — and through a ``docker stop``'s
        grace period — until it was SIGKILLed. A daemon thread is
        abandoned at exit instead.
        """
        timeout = self.timeout
        outcome: Dict[str, Any] = {}

        def _run() -> None:
            try:
                # The unpacking is inside the try, as it always was: an
                # engine that returns something other than a 2-tuple is
                # a failure to record, not an exception to raise.
                result, _elapse = self._engine(image_bytes)
                outcome["value"] = result
            except Exception as exc:  # recorded on the calling thread below
                outcome["error"] = exc

        worker = threading.Thread(
            target=_run, name="rapidocr-transcribe", daemon=True,
        )
        worker.start()
        # `join(None)` waits for ever; `join(0)` returns immediately,
        # which would report every page as a timeout. A timeout of 0
        # means "no deadline" (the same convention as
        # WORKER_JOB_TIMEOUT), so it is passed on as None.
        worker.join(timeout if timeout > 0 else None)

        if worker.is_alive():
            # The inference is still running and cannot be stopped. The
            # caller gives up on it; the thread is a daemon, so it is
            # abandoned rather than joined at shutdown.
            reason = f"TimeoutError: RapidOCR timed out after {timeout}s"
            self._record_failure(reason)
            log.warning("RapidOCR transcription failed (%s)", reason)
            return ""
        if "error" in outcome:
            exc = outcome["error"]
            self._record_failure(f"{type(exc).__name__}: {exc}")
            log.warning("RapidOCR transcription failed (%s: %s)", type(exc).__name__, exc)
            return ""
        if "value" not in outcome:
            # The worker died without recording an outcome — it was
            # killed, not the engine that failed. Still a failure, and
            # still a string back.
            self._record_failure("the OCR engine thread died without a result")
            log.warning("RapidOCR transcription failed (the worker thread died)")
            return ""
        result = outcome["value"]
        if not result:
            self._record_failure("the page came back empty")
            return ""
        lines = []
        for item in result:
            # Each item is [box, text, score]; be tolerant of shapes
            # that differ (a bare string, a dict) rather than crashing
            # the ingest on an unexpected engine version.
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                text = item[1]
            elif isinstance(item, dict):
                text = item.get("text", "")
            else:
                text = item
            if isinstance(text, str) and text.strip():
                lines.append(text.strip())
        return "\n".join(lines)

    def health(self) -> bool:
        return self._engine is not None


def build_ocr_adapter(
    provider: Optional[str] = None,
    lang: Optional[str] = None,
    tesseract_cmd: Optional[str] = None,
) -> TesseractOCRAdapter | RapidOCRAdapter:
    """Build the OCR adapter named by ``OCR_PROVIDER``.

    Raises RuntimeError with an actionable message when the provider is
    unknown or its dependencies are missing — the caller decides
    whether that is fatal (the API) or a warning (the worker).

    The per-page timeout comes from ``OCR_TIMEOUT`` (see
    ``DEFAULT_OCR_TIMEOUT``); a value of 0 or less means "no deadline",
    which the Tesseract path passes through to pytesseract and the
    RapidOCR path treats as an unbounded wait.
    """
    from trovell.config import env_float, env_str

    chosen = (provider or env_str("OCR_PROVIDER") or "tesseract").strip().lower()
    language = lang or env_str("OCR_LANG") or "eng"
    timeout = env_float("OCR_TIMEOUT", DEFAULT_OCR_TIMEOUT)
    if timeout <= 0:
        # 0 is the conventional "no limit" (the same convention as
        # WORKER_JOB_TIMEOUT and MAX_VISION_QUEUE_BYTES). It is passed
        # through as-is rather than being turned into a real deadline.
        timeout = 0.0

    if chosen == "rapidocr":
        return RapidOCRAdapter(lang=language, timeout=timeout)
    if chosen in ("tesseract", ""):
        return TesseractOCRAdapter(
            lang=language,
            tesseract_cmd=tesseract_cmd or (env_str("TESSERACT_CMD") or None),
            timeout=timeout,
        )
    raise RuntimeError(
        f"Unknown OCR_PROVIDER {chosen!r}. Expected 'tesseract' or 'rapidocr'."
    )


def probe_ocr(
    provider: Optional[str] = None,
    lang: Optional[str] = None,
    tesseract_cmd: Optional[str] = None,
) -> Tuple[bool, str]:
    from trovell.config import env_str

    chosen = (provider or env_str("OCR_PROVIDER") or "tesseract").strip().lower()
    language = lang or env_str("OCR_LANG") or "eng"

    try:
        build_ocr_adapter(
            provider=chosen, lang=language, tesseract_cmd=tesseract_cmd,
        )
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"

    if chosen == "rapidocr":
        return True, f"rapidocr ({language})"
    return True, f"tesseract ({language})"