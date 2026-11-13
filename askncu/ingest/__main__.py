"""CLI: `uv run python -m askncu.ingest` asks the documents service to re-index the sources
folder and waits for the result.

The service does the work (it owns the sources folder, the OCR cache and the index writes);
this only starts a run and polls its status, so the output matches what the admin page shows.
"""

import logging
import sys
import time
from collections.abc import Callable
from typing import Any, TextIO

from askncu import clients
from askncu.config import get_settings
from askncu_core.clients.documents import DocumentsClient, DocumentsError

POLL_INTERVAL_S = 1.0


def run(
    client: DocumentsClient,
    *,
    url: str = "",
    out: TextIO | None = None,
    err: TextIO | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    poll_s: float = POLL_INTERVAL_S,
    max_wait_s: float | None = None,
) -> int:
    """Start a run (or queue behind the one that is going), wait until the service is idle
    (`running` and `queued` both false: that is after our own run), print the result.
    Returns the exit code: 1 if the run failed or the service can't be reached. `url` is only
    shown in the "isn't reachable" hint."""
    out, err = out or sys.stdout, err or sys.stderr
    started = clock()
    try:
        ix = client.reindex().get("indexer") or {}
        # Only when a run was still going at that moment do we know which finish is not ours.
        track = bool(ix.get("running") or ix.get("queued"))
        before = ix.get("finished_at")
        while True:
            status: dict[str, Any] = client.reindex_status()
            if not status.get("running") and not status.get("queued"):
                break
            if max_wait_s is not None and clock() - started > max_wait_s:
                print("error: gave up waiting for the re-index to finish", file=err)
                return 1
            sleep(poll_s)
    except DocumentsError as exc:
        if exc.status == 503 and exc.why:  # the client's own "can't reach it" case
            print(
                f"error: the documents service isn't reachable at {url or 'DOCUMENTS_URL'} "
                f"(set DOCUMENTS_URL if it runs elsewhere): {exc.detail}",
                file=err,
            )
            print("Start it with: uv run uvicorn documents_service.app:app --port 8004", file=err)
        else:
            print(f"error: {exc.detail}", file=err)
        return 1

    after = status.get("finished_at")
    if track and (after is None or after == before):
        # Idle again but no run finished since we started: the service restarted mid-wait
        # (its status starts empty again).
        print(
            "error: the documents service went idle without finishing a run "
            "(did it restart?). Check its log and run this again.",
            file=err,
        )
        return 1
    if status.get("failed"):
        print(status.get("summary") or "Re-index failed; see the documents service log.", file=err)
        return 1
    print(status.get("summary") or "No re-index result.", file=out)
    report = status.get("report") or {}
    for e in report.get("errors") or status.get("errors") or []:
        print("  error:", e, file=out)
    for w in report.get("warnings") or []:
        print("  warning:", w, file=out)
    return 0


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for noisy in ("httpx",):  # one request line per poll would drown the result
        logging.getLogger(noisy).setLevel(logging.WARNING)
    settings = get_settings()
    raise SystemExit(run(clients.get_documents_client(settings), url=settings.documents_url))


if __name__ == "__main__":
    main()
