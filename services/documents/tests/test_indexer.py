import threading

import pytest

from documents_service.indexer import Indexer, IndexerBusy
from documents_service.run import IngestReport


def test_sync_run_records_report():
    ix = Indexer(run=lambda: IngestReport(documents=2, added=5), background=False)
    assert ix.start() is True
    st = ix.status()
    assert not st.running and not st.failed
    assert st.report["added"] == 5 and "2 documents" in st.summary


def test_failure_clears_running():
    def boom():
        raise RuntimeError("x")

    ix = Indexer(run=boom, background=False)
    ix.start()
    st = ix.status()
    assert not st.running and st.failed


def _wait_idle(ix, seconds=30):
    """Poll until the indexer is idle; a generous deadline, never a fixed sleep."""
    import time

    deadline = time.monotonic() + seconds
    while ix.running or ix.status().queued:
        assert time.monotonic() < deadline, "indexer did not become idle"
        time.sleep(0.005)


def test_start_while_running_queues_another_run():
    gate = threading.Event()
    calls = []

    def run():
        calls.append(1)
        if len(calls) == 1:
            gate.wait(5)
        return IngestReport()

    ix = Indexer(run=run, background=True)
    assert ix.start() is True
    assert ix.running
    assert ix.start() is False  # queued
    assert ix.status().queued
    gate.set()
    _wait_idle(ix)
    assert not ix.running
    assert len(calls) == 2


def test_exclusive_holds_off_runs_and_then_runs_queued():
    calls = []
    ix = Indexer(run=lambda: calls.append(1) or IngestReport(), background=False)
    with ix.exclusive():
        assert not ix.running  # shown as idle
        assert ix.start() is False  # queued, not run, while the folder changes
        assert calls == []
    assert calls == [1]
    assert not ix.status().running


def test_exclusive_refused_during_a_run():
    gate = threading.Event()
    ix = Indexer(run=lambda: gate.wait(5) and IngestReport(), background=True)
    ix.start()
    with pytest.raises(IndexerBusy):
        with ix.exclusive():
            pass
    gate.set()
    _wait_idle(ix)  # don't leave the background run going into the next test


def test_exclusive_body_error_clears_state_and_runs_queued():
    calls = []
    ix = Indexer(run=lambda: calls.append(1) or IngestReport(), background=False)
    with pytest.raises(ValueError):
        with ix.exclusive():
            ix.start()
            raise ValueError("boom")
    assert calls == [1]
    st = ix.status()
    assert not st.running and not st.queued


def test_failed_thread_start_does_not_stick(monkeypatch):
    import documents_service.indexer as mod

    class NoThread:
        def __init__(self, *a, **k):
            pass

        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(mod.threading, "Thread", NoThread)
    ix = Indexer(run=IngestReport, background=True)
    with pytest.raises(RuntimeError):
        ix.start()
    assert not ix.running and not ix.status().queued


def test_on_finish_gets_the_report_and_the_duration():
    seen = []
    ix = Indexer(
        run=lambda: IngestReport(documents=1),
        background=False,
        on_finish=lambda report, seconds: seen.append((report, seconds)),
    )
    ix.start()
    [(report, seconds)] = seen
    assert report.documents == 1 and seconds >= 0


def test_on_finish_gets_none_for_a_crashed_run_and_never_breaks_the_indexer():
    seen = []

    def boom():
        raise ValueError("boom")

    def finish(report, seconds):
        seen.append(report)
        raise RuntimeError("metrics broke")

    ix = Indexer(run=boom, background=False, on_finish=finish)
    ix.start()
    assert seen == [None]
    st = ix.status()
    assert st.failed and not st.running
