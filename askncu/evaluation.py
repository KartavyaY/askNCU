"""Evaluation: score retrieval and answers against the golden set (evals/golden.jsonl).

Pure scoring lives here so it can be unit-tested with fakes; `evals/run_evals.py`
is the CLI that runs it against the real index (and, for answers, the real LLM).

Golden rows:
  {"id", "question", "type": "answerable" | "not_covered" | "off_topic",
   "style": "verbatim" | "paraphrase" | "short",
   "expect": [{"source": "<substring of file name or title>", "pages": [..]}],
   "must_include": ["fact", "alt one | alt two", ...],
   "must_not_include": ["not mandatory", ...]}
An answerable row is a retrieval hit if any retrieved chunk matches any `expect` entry.
A fact with " | " passes if any alternative is in the answer.
"""

import json
import re
import statistics
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from askncu_core.chat import BUSY_MESSAGE
from askncu_core.schemas import StoredChunk

TYPES = ("answerable", "not_covered", "off_topic")
STYLES = ("verbatim", "paraphrase", "short")


@dataclass(frozen=True)
class Expect:
    source: str  # substring of the chunk's source (file name) or title
    pages: tuple[int, ...]  # empty = any page

    def matches(self, source: str, page: int | None, title: str = "") -> bool:
        # Title too: files uploaded through /admin get a random name on disk, and
        # the readable name is only their title.
        needle = self.source.lower()
        if needle not in source.lower() and needle not in title.lower():
            return False
        return not self.pages or page in self.pages


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    type: str
    style: str = ""
    expect: tuple[Expect, ...] = ()
    must_include: tuple[str, ...] = ()
    must_not_include: tuple[str, ...] = ()

    def is_expected(self, source: str, page: int | None, title: str = "") -> bool:
        return any(e.matches(source, page, title) for e in self.expect)


_KEYS = {"id", "question", "type", "style", "expect", "must_include", "must_not_include", "note"}


def _facts(row: dict[str, Any], key: str) -> tuple[str, ...]:
    facts = row.get(key, [])
    if not isinstance(facts, list) or not all(isinstance(f, str) for f in facts):
        raise ValueError(f"{row['id']}: {key} must be a list of strings")
    for f in facts:
        if any(len(normalise(alt)) < 2 for alt in f.split(" | ")):
            raise ValueError(f"{row['id']}: {key} fact {f!r} is too short to check")
    return tuple(facts)


def parse_case(row: dict[str, Any]) -> Case:
    unknown = set(row) - _KEYS
    if unknown:
        raise ValueError(f"golden row {row.get('id')!r} has unknown keys {sorted(unknown)}")
    for key in ("id", "question", "type"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"golden row missing {key!r}: {row}")
    if row["type"] not in TYPES:
        raise ValueError(f"{row['id']}: type must be one of {TYPES}")
    style = row.get("style", "")
    if style and style not in STYLES:
        raise ValueError(f"{row['id']}: style must be one of {STYLES}")
    expect = tuple(
        Expect(source=e["source"], pages=tuple(e.get("pages", []))) for e in row.get("expect", [])
    )
    if row["type"] == "answerable" and not expect:
        raise ValueError(f"{row['id']}: answerable rows need at least one expect entry")
    return Case(
        id=row["id"],
        question=row["question"],
        type=row["type"],
        style=style,
        expect=expect,
        must_include=_facts(row, "must_include"),
        must_not_include=_facts(row, "must_not_include"),
    )


def load_golden(path: Path) -> list[Case]:
    cases: list[Case] = []
    seen: set[str] = set()
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            case = parse_case(json.loads(line))
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}:{lineno}: {exc}") from exc
        if case.id in seen:
            raise ValueError(f"{path}:{lineno}: duplicate id {case.id!r}")
        seen.add(case.id)
        cases.append(case)
    return cases


# --- Text normalisation for must_include facts -------------------------------

_MONTHS = {
    m[:3]: i
    for i, m in enumerate(
        "jan feb mar apr may jun jul aug sep oct nov dec".split(),
        start=1,
    )
}
_MON = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DATE_DMY = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?[\s\-/]+{_MON}[\s\-/,]+(\d{{4}})\b")
_DATE_MDY = re.compile(rf"\b{_MON}\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b")
_DATE_NUM = re.compile(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b")


def normalise(text: str) -> str:
    """Lower-case and unify formats so facts match however the model writes them:
    dates ("03-October-2026" == "3 Oct 2026" == "October 3, 2026" == "03/10/2026"),
    numbers ("3,27,500" == "₹327500", "09" == "9", "9.50" == "9.5"), dashes, quotes,
    "5-star" == "5 star", "2 (f)" == "2(f)"; whitespace collapsed."""
    t = text.lower().replace("₹", " ").replace("**", "")
    t = re.sub(r"[–—‐‑]", "-", t)
    t = re.sub(r"[\"“”‘’`']", "", t)
    t = _DATE_DMY.sub(lambda m: f"{int(m[1])}-{_MONTHS[m[2]]}-{m[3]}", t)
    t = _DATE_MDY.sub(lambda m: f"{int(m[2])}-{_MONTHS[m[1]]}-{m[3]}", t)
    t = _DATE_NUM.sub(lambda m: f"{int(m[1])}-{int(m[2])}-{m[3]}", t)
    t = re.sub(r"(?<=\d),(?=\d)", "", t)  # digit grouping commas
    t = re.sub(r"(?<![\d.])0+(?=\d)", "", t)  # leading zeros
    t = re.sub(r"(\d\.\d*?[1-9])0+(?!\d)", r"\1", t)  # trailing decimal zeros
    t = re.sub(r"(\d)\.0+(?!\d)", r"\1", t)
    t = re.sub(r"(?<=\d)-(?=[a-z])", " ", t)  # "5-star" -> "5 star"
    t = re.sub(r"\s+\(", "(", t)  # "2 (f)" -> "2(f)"
    return " ".join(t.split())


def _contains(norm_answer: str, fact: str) -> bool:
    """Whole-word match on the normalised text: "CAT" doesn't match "education",
    "vegetarian" doesn't match "non-vegetarian", "9" doesn't match "1996" or "9.5".
    A word may take a plural ending ("5 star" matches "5 stars")."""
    for alt in fact.split(" | "):
        f = re.escape(normalise(alt))
        tail = r"(?!\.?\d)" if alt.strip()[-1:].isdigit() else r"(?:s|es)?(?![a-z0-9])"
        if re.search(rf"(?<![a-z0-9-]){f}{tail}", norm_answer):
            return True
    return False


def missing_facts(answer: str, facts: Iterable[str]) -> list[str]:
    """Facts (each may list " | " alternatives) not found in the answer."""
    norm = normalise(answer)
    return [f for f in facts if not _contains(norm, f)]


def forbidden_facts(answer: str, facts: Iterable[str]) -> list[str]:
    """`must_not_include` phrases that do appear (e.g. "not mandatory")."""
    norm = normalise(answer)
    return [f for f in facts if _contains(norm, f)]


# --- Retrieval ---------------------------------------------------------------


def score_retrieval(
    case: Case,
    chunks: list[StoredChunk],
    best_score: float | None,
    nearest: Iterable[StoredChunk] = (),
) -> dict[str, Any]:
    """`chunks` are what retrieval sends to the prompt (best first, already
    filtered); `best_score` is the best vector similarity, i.e. the gate;
    `nearest` are the top vector candidates, recorded so gated rows still show
    their near misses."""
    rank = next(
        (i for i, h in enumerate(chunks, 1) if case.is_expected(h.source, h.page, h.title)),
        None,
    )
    return {
        "id": case.id,
        "type": case.type,
        "style": case.style,
        "top_score": round(best_score, 4) if best_score is not None else None,
        "rank": rank,  # 1-based rank of the first expected chunk among those sent
        "kept_hit": rank is not None,
        "gated": not chunks,  # nothing relevant: the LLM would not be called
        "sent": len(chunks),
        "top": [
            {"source": h.source, "page": h.page, "score": round(h.score, 4)} for h in chunks[:3]
        ],
        "nearest": [
            {"source": h.source, "page": h.page, "score": round(float(h.score), 4)} for h in nearest
        ],
    }


def _rate(n: int, d: int) -> float | None:
    return round(n / d, 3) if d else None


def _dist(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "min": round(min(values), 3),
        "median": round(statistics.median(values), 3),
        "max": round(max(values), 3),
    }


def summarise_retrieval(rows: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    ans = [r for r in rows if r["type"] == "answerable"]

    def hit_stats(group: list[dict[str, Any]]) -> dict[str, Any]:
        ranks = [r["rank"] for r in group]
        return {
            "n": len(group),
            "hit@1": _rate(sum(1 for k in ranks if k == 1), len(group)),
            "hit@3": _rate(sum(1 for k in ranks if k and k <= 3), len(group)),
            f"hit@{top_k}": _rate(sum(1 for k in ranks if k), len(group)),
            "mrr": round(sum(1 / k for k in ranks if k) / len(group), 3) if group else None,
        }

    by_style = {
        s: hit_stats([r for r in ans if r["style"] == s])
        for s in STYLES
        if any(r["style"] == s for r in ans)
    }
    out: dict[str, Any] = {"answerable": hit_stats(ans), "answerable_by_style": by_style}
    for t in TYPES:
        group = [r for r in rows if r["type"] == t]
        out.setdefault("gated_rate", {})[t] = _rate(sum(r["gated"] for r in group), len(group))
        out.setdefault("top_score", {})[t] = _dist(
            [r["top_score"] for r in group if r["top_score"] is not None]
        )
    out["misses"] = [r["id"] for r in ans if not r["kept_hit"]]
    sent = [r["sent"] for r in ans if "sent" in r]
    out["avg_chunks_sent"] = round(sum(sent) / len(sent), 2) if sent else None
    return out


def threshold_sweep(rows: list[dict[str, Any]], thresholds: Iterable[float]) -> list[dict]:
    """For each candidate MIN_SCORE: share of answerable questions that still reach
    the LLM vs share of off-topic / not-covered questions stopped before it."""
    out = []
    for t in thresholds:
        entry: dict[str, Any] = {"min_score": round(t, 2)}
        for typ in TYPES:
            group = [r for r in rows if r["type"] == typ]  # no hits at all = gated
            passed = sum(1 for r in group if r["top_score"] is not None and r["top_score"] >= t)
            key = "answerable_reaches_llm" if typ == "answerable" else f"{typ}_gated"
            value = passed if typ == "answerable" else len(group) - passed
            entry[key] = _rate(value, len(group))
        out.append(entry)
    return out


# --- Answers -----------------------------------------------------------------

BUSY = "busy"
# The system prompt tells the model to say it "can only help with NCU FAQs and SOPs".
# Anything else that reached the LLM is left for a human to review.
DECLINE_MARKERS = ("only help with ncu", "only answer questions about ncu")
# The prompt's lead sentence (chat_service.prompt.PARTIAL_PHRASE) for an answer that gives
# related facts but says the sources don't answer the question directly.
# Prefix only: the model sometimes paraphrases the end ("... this direct question").
PARTIAL_MARKER = "the ncu documents dont answer this"  # normalise() drops quotes


@dataclass
class AnswerRun:
    """Result of asking the chat service one question, plus whether the LLM was called."""

    done: dict[str, Any] | None = None
    error: str | None = None
    llm_called: bool = False
    provider: str | None = None  # which LLM answered (fallback shows up here)


def run_answer(case: Case, events_fn: Callable[[str], Iterator[dict[str, Any]]]) -> AnswerRun:
    """Run one question through `events_fn` (the chat service's event stream for a question,
    e.g. `ChatClient.events`), recording whether it reached the LLM and which provider
    answered. Uses only the public event stream: `llm_called` and `provider` come from the
    `done` / `error` events (an error's provider is None if unknown); an event without them
    (an older chat service, or an error the client made up because the service was
    unreachable) counts as "LLM not called", no provider."""
    run = AnswerRun()
    for event in events_fn(case.question):
        if event["type"] == "done":
            run.done = event
            run.llm_called = bool(event.get("llm_called", False))
            run.provider = event.get("provider")
        elif event["type"] == "error":
            run.error = BUSY if event["message"] == BUSY_MESSAGE else event["message"]
            run.llm_called = bool(event.get("llm_called", False))
            run.provider = event.get("provider")
    return run


def run_from_row(row: dict[str, Any]) -> AnswerRun | None:
    """Rebuild an AnswerRun from a saved graded row, so answers can be re-graded
    after a grading fix without calling the LLM again. None if nothing was saved."""
    if "answer" not in row:
        return None
    sources = [
        {"source": c["source"], "page": c["page"], "title": c.get("title", "")}
        for c in row.get("cited", [])
    ]
    return AnswerRun(
        done={
            "answer": row["answer"],
            "sources": sources,
            "verified": row["verified"],
            "truncated": row["truncated"],
            "no_match": row["no_match"],
        },
        llm_called=row["llm_called"],
        provider=row.get("provider"),
    )


def _cites_expected(case: Case, sources: list[dict[str, Any]]) -> Iterator[bool]:
    return (case.is_expected(s["source"], s["page"], s.get("title", "")) for s in sources)


def grade_answer(case: Case, run: AnswerRun) -> dict[str, Any]:
    """Deterministic grade. status: pass | fail | skipped (busy) | review (off-topic
    answers that reached the LLM: there is no fixed decline phrase to check; and
    not-covered answers that give related facts after the partial-answer lead)."""
    row: dict[str, Any] = {
        "id": case.id,
        "type": case.type,
        "llm_called": run.llm_called,
        "provider": run.provider,
    }
    if run.error == BUSY:
        return {**row, "status": "skipped", "reason": "LLM busy"}
    if run.error or run.done is None:
        return {**row, "status": "fail", "reason": f"error: {run.error}"}

    done = run.done
    sources = done.get("sources", [])
    row.update(
        answer=done["answer"],
        cited=[
            {"source": s["source"], "page": s["page"], "title": s.get("title", "")} for s in sources
        ],
        verified=done["verified"],
        truncated=done["truncated"],
        no_match=done["no_match"],
    )
    reasons: list[str] = []
    if case.type == "answerable":
        if done["no_match"]:
            reasons.append("said not found")
        if not done["verified"]:
            reasons.append("no valid citation")
        elif not any(_cites_expected(case, sources)):
            reasons.append("cited the wrong source")
        missing = missing_facts(done["answer"], case.must_include)
        if missing:
            reasons.append(f"missing facts: {missing}")
        forbidden = forbidden_facts(done["answer"], case.must_not_include)
        if forbidden:
            reasons.append(f"contains {forbidden}")
        if done["truncated"]:
            reasons.append("truncated")
        row["cited_expected"] = any(_cites_expected(case, sources))
    elif case.type == "not_covered":
        if not done["no_match"]:
            if PARTIAL_MARKER in normalise(done["answer"]):
                # Related facts with the "don't answer this directly" lead: there are no
                # facts to check, so a human reads it (it could still assert something).
                return {**row, "status": "review", "reason": "partial answer; check it"}
            reasons.append("answered instead of saying not found")
    else:  # off_topic
        declined = any(m in normalise(done["answer"]) for m in DECLINE_MARKERS)
        if not (done["no_match"] or declined):  # gate / "not found" / the prompt's decline
            return {**row, "status": "review", "reason": "reached the LLM; check it declined"}
    return {**row, "status": "fail" if reasons else "pass", "reason": "; ".join(reasons)}


def summarise_answers(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for t in TYPES:
        group = [r for r in rows if r["type"] == t]
        graded = [r for r in group if r["status"] in ("pass", "fail")]
        counts = {
            s: sum(1 for r in group if r["status"] == s)
            for s in ("pass", "fail", "review", "skipped")
        }
        out[t] = {
            "n": len(group),
            **counts,
            "pass_rate": _rate(counts["pass"], len(graded)),
            "llm_called": _rate(sum(r["llm_called"] for r in group), len(group)),
        }
    answered = [r for r in rows if r["type"] == "answerable" and r["status"] in ("pass", "fail")]
    out["citations"] = {
        "answers_with_valid_citation": _rate(
            sum(r.get("verified", False) for r in answered), len(answered)
        ),
        "cited_expected_source": _rate(
            sum(r.get("cited_expected", False) for r in answered), len(answered)
        ),
    }
    out["failures"] = {r["id"]: r["reason"] for r in rows if r["status"] == "fail"}
    out["needs_review"] = [r["id"] for r in rows if r["status"] == "review"]
    return out


# --- Run bookkeeping (resume / regrade) ---------------------------------------

# Settings that change what an answers run measures; a resumed run warns if they moved.
COMPARABLE_META = (
    "top_k",
    "min_score",
    "keyword_top_n",
    "rrf_k",
    "embedding_model",
    "chunks",
    "llm",
)


def needs_run(row: dict[str, Any] | None) -> bool:
    """Run (again) if never run, skipped as busy, or failed with an error (blocked
    output, retrieval failure) rather than a graded wrong answer."""
    if row is None:
        return True
    return row["status"] == "skipped" or (
        row["status"] == "fail" and str(row.get("reason", "")).startswith("error:")
    )


def select_todo(
    cases: list[Case], saved: dict[str, dict[str, Any]], only: str = "", limit: int = 0
) -> list[Case]:
    if only:
        wanted = set(only.split(","))
        cases = [c for c in cases if c.id in wanted or c.type in wanted]
    todo = [c for c in cases if needs_run(saved.get(c.id))]
    return todo[:limit] if limit else todo


def merge_meta(old: dict[str, Any] | None, new: dict[str, Any]) -> tuple[dict[str, Any], list]:
    """Keep the meta of the run's first part; record each resume and which
    comparable settings differ from the original (returned so the CLI can warn)."""
    if not old:
        return new, []
    diffs = [k for k in COMPARABLE_META if old.get(k) != new.get(k)]
    merged = dict(old)
    merged["resumed"] = [
        *old.get("resumed", []),
        {"time": new.get("time"), "git": new.get("git"), "changed": diffs},
    ]
    return merged, diffs


def ordered_rows(
    cases: list[Case], saved: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Saved rows in golden order, and orphans: rows whose id is no longer in the
    golden set. Orphans are kept apart (not summarised) so a rename never
    silently drops a saved answer."""
    ids = {c.id for c in cases}
    rows = [saved[c.id] for c in cases if c.id in saved]
    return rows, [r for i, r in saved.items() if i not in ids]
