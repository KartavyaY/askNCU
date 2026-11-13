"""Run the askNCU evals against the real index.

  uv run python evals/run_evals.py retrieval            # no LLM calls: run often
  uv run python evals/run_evals.py answers --limit 5    # uses free-tier quota: run sparingly

Results go to evals/results/<name>.json, stamped with the git commit and settings
so before/after numbers can be compared. `answers` saves after every question and
resumes a run with the same --name, re-trying only questions that were skipped
(LLM busy) or errored. `answers` asks the running chat service (CHAT_URL), which in turn needs
the search and llm services.
"""

import argparse
import json
import logging
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from askncu import clients  # noqa: E402
from askncu.config import get_settings  # noqa: E402
from askncu.evaluation import (  # noqa: E402
    grade_answer,
    load_golden,
    merge_meta,
    ordered_rows,
    run_answer,
    run_from_row,
    score_retrieval,
    select_todo,
    summarise_answers,
    summarise_retrieval,
    threshold_sweep,
)
from askncu_core.errors import ServiceError  # noqa: E402

GOLDEN = ROOT / "evals" / "golden.jsonl"
RESULTS = ROOT / "evals" / "results"


def llm_stamp() -> dict | None:
    """Provider and model names from the llm service; None if it isn't running
    (retrieval runs need no LLM)."""
    try:
        info = clients.get_llm_client().info()
    except ServiceError:
        return None
    models = info.get("models") or {}
    return {
        "primary": info.get("primary"),
        "gemini": models.get("gemini"),
        "groq": models.get("groq"),
    }


def search_info(required: bool = False) -> dict:
    """Retrieval settings and index size from the search service. Retrieval runs need it;
    for other commands an unreachable service just leaves the stamp fields empty."""
    try:
        return clients.get_search_client().info()
    except ServiceError as exc:
        if required:
            raise SystemExit(
                f"search service unreachable at {get_settings().search_url} ({exc.kind}): "
                "retrieval evals need it: start the search service (port 8003)"
            ) from exc
        return {}


def meta(info: dict | None = None) -> dict:
    info = search_info() if info is None else info
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                [
                    "git",
                    "status",
                    "--porcelain",
                    "askncu",
                    "services",
                    "packages",
                    "evals/golden.jsonl",
                    "evals/run_evals.py",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except OSError:
        sha, dirty = "unknown", False
    return {
        "time": datetime.now().isoformat(timespec="seconds"),
        "git": sha + ("+dirty" if dirty else ""),
        "top_k": info.get("top_k"),
        "min_score": info.get("min_score"),
        "keyword_top_n": info.get("keyword_top_n"),
        "rrf_k": info.get("rrf_k"),
        "embedding_model": info.get("embedding_model"),
        "chunks": info.get("chunks"),
        "llm": llm_stamp(),
    }


def save(name: str, data: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def cmd_retrieval(args: argparse.Namespace) -> None:
    info = search_info(required=True)
    client = clients.get_search_client()
    keyword_top_n = 0 if args.vector_only else None  # None: the service's own setting
    cases = load_golden(GOLDEN)
    rows = []
    for c in cases:
        result = client.search(c.question, keyword_top_n=keyword_top_n)
        rows.append(score_retrieval(c, result.chunks, result.best_score, result.nearest))
    summary = summarise_retrieval(rows, info["top_k"])
    sweep = threshold_sweep(rows, [round(0.30 + 0.05 * i, 2) for i in range(9)])
    run_meta = {**meta(info)}
    if args.vector_only:
        run_meta["keyword_top_n"] = 0  # the stamp records what this run used
    path = save(args.name, {"meta": run_meta, "summary": summary, "sweep": sweep, "rows": rows})

    a = summary["answerable"]
    print(f"answerable ({a['n']}): " + ", ".join(f"{k}={v}" for k, v in a.items() if k != "n"))
    for style, st in summary["answerable_by_style"].items():
        print(
            f"  {style:<10} n={st['n']:<3} hit@1={st['hit@1']} hit@3={st['hit@3']} mrr={st['mrr']}"
        )
    print("gated (no LLM call):", summary["gated_rate"])
    print("top score:", summary["top_score"])
    print("misses after threshold:", summary["misses"] or "none")
    print("threshold sweep:")
    for e in sweep:
        print("  ", e)
    print(f"saved {path.relative_to(ROOT)}")


def load_run(path: Path) -> dict:
    if not path.exists():
        return {"meta": None, "rows": [], "orphans": []}
    return json.loads(path.read_text(encoding="utf-8"))


def write_run(name: str, data: dict, cases: list) -> dict:
    """Save rows in golden order; rows whose id left the golden set go to `orphans`."""
    saved = {r["id"]: r for r in [*data.get("orphans", []), *data["rows"]]}
    rows, orphans = ordered_rows(cases, saved)
    if orphans and not data.get("orphans"):
        print(f"warning: kept {len(orphans)} saved rows not in the golden set under 'orphans'")
    data.update(summary=summarise_answers(rows), rows=rows, orphans=orphans)
    save(name, data)
    return data


def cmd_regrade(args: argparse.Namespace) -> None:
    """Re-grade a saved answers run with the current grader (no LLM calls)."""
    cases = load_golden(GOLDEN)
    by_id = {c.id: c for c in cases}
    path = RESULTS / f"{args.name}.json"
    if not path.exists():
        raise SystemExit(f"no saved run {path.relative_to(ROOT)}")
    data = load_run(path)
    rows = []
    for old in data["rows"]:
        run = run_from_row(old)
        case = by_id.get(old["id"])
        rows.append(grade_answer(case, run) if run and case else old)
    data["rows"] = rows
    now = meta()
    data["meta"] = {**(data["meta"] or {}), "regraded": f"{now['time']} @ {now['git']}"}
    data = write_run(args.name, data, cases)
    print(json.dumps(data["summary"], indent=2, ensure_ascii=False))


def cmd_answers(args: argparse.Namespace) -> None:
    cases = load_golden(GOLDEN)
    path = RESULTS / f"{args.name}.json"
    data = load_run(path)
    saved = {r["id"]: r for r in data["rows"]}
    todo = select_todo(cases, saved, args.only, args.limit)
    print(f"{len(todo)} questions to run ({len(saved)} already in {args.name})")
    if not todo:
        return

    data["meta"], changed = merge_meta(data["meta"], meta())
    if changed:
        print(f"warning: resuming {args.name} with different settings: {changed}")
    for i, case in enumerate(todo, start=1):
        result = run_answer(case, clients.get_chat_client().events)
        row = grade_answer(case, result)
        data["rows"] = [r for r in data["rows"] if r["id"] != case.id] + [row]
        print(f"[{i}/{len(todo)}] {case.id}: {row['status']} {row.get('reason', '')}".rstrip())
        write_run(args.name, data, cases)
        if result.llm_called and i < len(todo):
            time.sleep(args.pace)  # free tier: stay under the per-minute limits

    data = write_run(args.name, data, cases)
    print(json.dumps(data["summary"], indent=2, ensure_ascii=False))
    print(f"saved {path.relative_to(ROOT)}")


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("retrieval", help="retrieval hit rates (no LLM calls)")
    r.add_argument("--name", default="retrieval-latest")
    r.add_argument("--vector-only", action="store_true", help="turn keyword search off")
    r.set_defaults(func=cmd_retrieval)
    a = sub.add_parser("answers", help="full answers (uses LLM quota)")
    a.add_argument("--name", default="answers-latest")
    a.add_argument("--limit", type=int, default=0, help="run at most N questions")
    a.add_argument("--only", default="", help="comma-separated ids or types")
    a.add_argument("--pace", type=float, default=8.0, help="seconds between LLM calls")
    a.set_defaults(func=cmd_answers)
    g = sub.add_parser("regrade", help="re-grade a saved answers run (no LLM calls)")
    g.add_argument("--name", default="answers-latest")
    g.set_defaults(func=cmd_regrade)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
