"""Runs re-indexing in a background thread, one run at a time.

Uploads and the Re-index button call `start()`. If a run is already going, another
one is queued, so changes made during a run are always picked up. Deletes run inside
`exclusive()`, so no run can read a file while it's being deleted.

One process only: run uvicorn with a single worker (the default).
"""

import logging
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from documents_service.run import IngestReport

log = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


@dataclass
class IndexerStatus:
    running: bool = False
    queued: bool = False
    started_at: str | None = None
    finished_at: str | None = None
    summary: str | None = None  # IngestReport as one line
    report: dict[str, Any] | None = None
    failed: bool = False
    errors: list[str] = field(default_factory=list)


class IndexerBusy(RuntimeError):
    """A re-index is running."""


class Indexer:
    def __init__(
        self,
        run: Callable[[], IngestReport],
        background: bool = True,
        on_finish: Callable[[IngestReport | None, float], None] | None = None,
    ):
        """`on_finish(report, seconds)` runs after every run (report is None if it crashed);
        it is for metrics and must not raise."""
        self._run = run
        self._on_finish = on_finish
        self._background = background  # tests run synchronously
        self._lock = threading.Lock()
        self._status = IndexerStatus()
        self._paused = False

    def status(self) -> IndexerStatus:
        with self._lock:
            st = IndexerStatus(**asdict(self._status))
            st.running = st.running and not self._paused
            return st

    @property
    def running(self) -> bool:
        with self._lock:
            return self._status.running and not self._paused

    def start(self) -> bool:
        """Start a run, or queue one if a run is going. True if a new run started."""
        with self._lock:
            if self._status.running:
                self._status.queued = True
                return False
            self._status.running = True
            self._status.queued = False
        if self._background:
            try:
                threading.Thread(target=self._loop, name="askncu-indexer", daemon=True).start()
            except BaseException:
                with self._lock:  # never leave "running" set with no thread behind it
                    self._status.running = False
                    self._status.queued = False
                raise
        else:
            self._loop()
        return True

    @contextmanager
    def exclusive(self):
        """Hold off re-indexing while the caller changes the sources folder.

        Raises IndexerBusy if a run is going. Runs requested meanwhile are queued
        and start when the block ends."""
        with self._lock:
            if self._status.running:
                raise IndexerBusy
            self._status.running = True
            self._paused = True
        try:
            yield
        finally:
            with self._lock:
                self._paused = False
                self._status.running = False
                rerun = self._status.queued
            if rerun:
                self.start()

    def _loop(self) -> None:
        try:
            while True:
                with self._lock:
                    self._status.started_at = _now()
                    self._status.queued = False
                self._run_once()
                with self._lock:
                    if not self._status.queued:
                        # Cleared under the same lock as the check, so a start()
                        # arriving now either sees running=False or gets run.
                        self._status.running = False
                        return
        except BaseException:
            with self._lock:
                self._status.running = False
            raise

    def _finished(self, report: IngestReport | None, began: float) -> None:
        if self._on_finish is None:
            return
        try:
            self._on_finish(report, time.monotonic() - began)
        except Exception:  # metrics must never break a run
            log.exception("re-index metrics callback failed")

    def _run_once(self) -> None:
        began = time.monotonic()
        try:
            report = self._run()
        except Exception:  # never leave the status stuck on "running"
            log.exception("Re-index failed")
            self._finished(None, began)
            with self._lock:
                self._status.failed = True
                self._status.summary = "Re-index failed; see the server log."
                self._status.report = None
                self._status.errors = []
                self._status.finished_at = _now()
            return
        log.info("Re-index finished: %s", report)
        self._finished(report, began)
        with self._lock:
            self._status.failed = False
            self._status.summary = str(report)
            self._status.report = asdict(report)
            self._status.errors = list(report.errors)
            self._status.finished_at = _now()
