"""Eval scoring: pure functions, fake chunks and a fake LLM (no real index or API)."""

import json
from pathlib import Path

import pytest

from askncu.evaluation import (
    PARTIAL_MARKER,
    AnswerRun,
    Case,
    Expect,
    grade_answer,
    load_golden,
    missing_facts,
    normalise,
    parse_case,
    run_answer,
    run_from_row,
    score_retrieval,
    summarise_answers,
    summarise_retrieval,
    threshold_sweep,
)
from askncu_core.chat import BUSY_MESSAGE
from askncu_core.errors import LLMBusyError
from askncu_core.schemas import StoredChunk
from chat_service.answer import answer
from chat_service.prompt import PARTIAL_PHRASE, SYSTEM_PROMPT

GOLDEN = Path(__file__).resolve().parent.parent / "evals" / "golden.jsonl"


def chunk(source: str, page: int | None, score: float, text: str = "x") -> StoredChunk:
    return StoredChunk(
        id=f"{source}:{page}",
        text=text,
        title=source,
        source=source,
        source_type="pdf",
        page=page,
        score=score,
    )


def case(**kw) -> Case:
    base = {
        "id": "c1",
        "question": "q?",
        "type": "answerable",
        "style": "paraphrase",
        "expect": [{"source": "FAQ", "pages": [4]}],
    }
    return parse_case({**base, **kw})


# --- golden file -------------------------------------------------------------


def test_golden_file_is_valid():
    cases = load_golden(GOLDEN)
    assert len(cases) >= 70
    assert {c.type for c in cases} == {"answerable", "not_covered", "off_topic"}
    assert sum(c.type == "off_topic" for c in cases) >= 20


def test_load_golden_rejects_duplicates_and_bad_rows(tmp_path):
    row = {"id": "a", "question": "q", "type": "off_topic"}
    p = tmp_path / "g.jsonl"
    p.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_golden(p)
    with pytest.raises(ValueError, match="type"):
        parse_case({**row, "type": "nope"})
    with pytest.raises(ValueError, match="expect"):
        parse_case({**row, "type": "answerable"})


def test_expect_matches_source_substring_and_page():
    e = Expect("faq_ncu", (4, 5))
    assert e.matches("FAQ_NCU.pdf", 5)
    assert not e.matches("FAQ_NCU.pdf", 6)
    assert not e.matches("calendar.pdf", 4)
    assert Expect("faq", ()).matches("FAQ.csv", None)  # no pages = any page


# --- normalisation -----------------------------------------------------------


@pytest.mark.parametrize(
    ("fact", "answer"),
    [
        ("3,27,500", "The fee is ₹327500 per year."),
        ("3,27,500", "Rs. 3,27,500"),
        ("03-October-2026", "from 3 October 2026 to ..."),
        ("03-October-2026", "starts 3rd Oct, 2026"),
        ("Educate India Society", "by the **Educate India Society**"),
        ("09", "There are 9 days of Diwali holidays"),
        ("22-July-2026", "Registration opens July 22, 2026."),
        ("22-July-2026", "Registration opens 22/07/2026."),
        ("100-150", "NIRF rank band 100–150."),
        ("9.50", "a CGPA of 9.5 or more"),
        ("5 star", "a 5-star QS rating"),
        ("5 star", "rated 5 stars"),
        ("2(f)", "under section 2 (f) of the UGC Act"),
        ("Grade A | A grade", "NAAC Grade “A”"),
        ("Aadhar | Aadhaar", "bring your Aadhaar card"),
        ("Dean's List", "the Dean’s List scholarship"),
        ("no other branches | doesn't have any", "NCU doesn't have any other branches."),
    ],
)
def test_facts_match_across_formats(fact, answer):
    assert missing_facts(answer, [fact]) == []


def test_short_facts_match_whole_words_only():
    assert missing_facts("Apply with an education loan.", ["CAT"]) == ["CAT"]
    assert missing_facts("Founded in 1996.", ["9"]) == ["9"]
    assert missing_facts("CAT, XAT and GMAT are accepted.", ["CAT"]) == []
    assert missing_facts("Graded A by NAAC.", ["A"]) == []


def test_hyphen_prefix_and_decimals_are_not_matches():
    assert missing_facts("Non-vegetarian food is available.", ["vegetarian"]) == ["vegetarian"]
    assert missing_facts("Only vegetarian meals.", ["vegetarian"]) == []
    assert missing_facts("CGPA 9.5", ["9"]) == ["9"]
    assert missing_facts("Rank 90", ["9"]) == ["9"]


def test_known_limit_date_ranges_without_year():
    # Pinned limitation: the first date of "22 July to 25 July 2026" has no year.
    assert missing_facts("22 July to 25 July 2026", ["22-July-2026"]) == ["22-July-2026"]


def test_forbidden_facts_fail_the_answer():
    c = case(must_include=["mandatory"], must_not_include=["not mandatory"])
    bad = grade_answer(
        c, AnswerRun(done=done(answer="Internships are not mandatory [1]."), llm_called=True)
    )
    assert bad["status"] == "fail" and "not mandatory" in bad["reason"]
    good = grade_answer(
        c, AnswerRun(done=done(answer="Yes, they are mandatory [1]."), llm_called=True)
    )
    assert good["status"] == "pass"


def test_parse_case_validates_fact_lists_and_keys():
    row = {"id": "a", "question": "q", "type": "off_topic"}
    with pytest.raises(ValueError, match="list of strings"):
        parse_case({**row, "must_include": "CAT"})
    with pytest.raises(ValueError, match="too short"):
        parse_case({**row, "must_include": ["a"]})
    with pytest.raises(ValueError, match="unknown keys"):
        parse_case({**row, "must_inlcude": ["CAT"]})


def test_expected_source_matches_title_for_uploaded_files():
    c = case(expect=[{"source": "FAQ_NCU", "pages": [4]}])
    assert c.is_expected("3f9a0c1b2d4e5f60.pdf", 4, title="FAQ_NCU")
    uploaded = done(sources=())
    uploaded["sources"] = [{"n": 1, "source": "3f9a.pdf", "page": 4, "title": "FAQ_NCU"}]
    uploaded["verified"] = True
    row = grade_answer(case(), AnswerRun(done=uploaded, llm_called=True))
    assert row["status"] == "pass" and row["cited"][0]["title"] == "FAQ_NCU"
    assert grade_answer(case(), run_from_row(row)) == row


def test_grade_truncated_and_not_covered_with_citation():
    trunc = grade_answer(case(), AnswerRun(done=done(truncated=True), llm_called=True))
    assert "truncated" in trunc["reason"]
    # "not found" text but a citation -> answer.py leaves no_match False -> fail
    nc = case(type="not_covered", expect=[])
    cited = done(answer="I couldn't find this in the NCU documents. See [1].")
    assert grade_answer(nc, AnswerRun(done=cited, llm_called=True))["status"] == "fail"


def test_partial_marker_matches_prompt():
    assert PARTIAL_PHRASE in SYSTEM_PROMPT
    assert PARTIAL_MARKER in normalise(PARTIAL_PHRASE)


def test_grade_partial_answer():
    # not covered + partial lead + citation -> review (no facts to check), never pass
    nc = case(type="not_covered", expect=[])
    partial = done(answer=f"{PARTIAL_PHRASE} The FAQ lists a girls' hostel [1].")
    row = grade_answer(nc, AnswerRun(done=partial, llm_called=True))
    assert row["status"] == "review"
    # Gemini usually writes a curly apostrophe; the marker still matches
    curly = done(answer=PARTIAL_PHRASE.replace("'", "\u2019") + " Girls' hostel [1].")
    assert grade_answer(nc, AnswerRun(done=curly, llm_called=True))["status"] == "review"
    para = done(answer="The NCU documents don't answer this direct question, but [1].")
    assert grade_answer(nc, AnswerRun(done=para, llm_called=True))["status"] == "review"
    # answerable + partial lead: graded on facts and citations as usual
    ok = grade_answer(case(must_include=["girls"]), AnswerRun(done=partial, llm_called=True))
    assert ok["status"] == "pass"


def test_missing_facts_reports_absent_ones():
    assert missing_facts("The fee is 1,65,000.", ["1,65,000", "2,51,000"]) == ["2,51,000"]
    assert normalise("A  B\nC") == "a b c"


# --- retrieval scoring -------------------------------------------------------


def test_score_retrieval_rank_and_gate():
    c = case()
    hits = [chunk("FAQ.pdf", 5, 0.6), chunk("FAQ.pdf", 4, 0.44)]  # 0.44: keyword-rescued
    row = score_retrieval(c, hits, best_score=0.6)
    assert (row["rank"], row["kept_hit"], row["gated"], row["sent"]) == (2, True, False, 2)
    assert row["top_score"] == 0.6
    # title match (uploaded file with a random name)
    up = StoredChunk(
        id="x", text="", title="FAQ_X", source="3f9a.pdf", source_type="pdf", page=4, score=0.7
    )
    assert score_retrieval(case(expect=[{"source": "FAQ_X", "pages": [4]}]), [up], 0.7)["rank"] == 1
    assert score_retrieval(c, [], best_score=None) | {"top": []} == {
        "id": "c1",
        "type": "answerable",
        "style": "paraphrase",
        "top_score": None,
        "rank": None,
        "kept_hit": False,
        "gated": True,
        "sent": 0,
        "top": [],
        "nearest": [],
    }
    gated = score_retrieval(c, [], 0.3, nearest=[chunk("FAQ.pdf", 4, 0.3)])
    assert gated["gated"] and gated["nearest"] == [{"source": "FAQ.pdf", "page": 4, "score": 0.3}]


def test_summarise_retrieval_and_sweep():
    rows = [
        {
            "id": "a",
            "type": "answerable",
            "style": "short",
            "rank": 1,
            "kept_hit": True,
            "gated": False,
            "top_score": 0.7,
        },
        {
            "id": "b",
            "type": "answerable",
            "style": "paraphrase",
            "rank": 4,
            "kept_hit": True,
            "gated": False,
            "top_score": 0.5,
        },
        {
            "id": "c",
            "type": "answerable",
            "style": "paraphrase",
            "rank": None,
            "kept_hit": False,
            "gated": False,
            "top_score": 0.5,
        },
        {
            "id": "o",
            "type": "off_topic",
            "style": "",
            "rank": None,
            "kept_hit": False,
            "gated": True,
            "top_score": 0.3,
        },
    ]
    s = summarise_retrieval(rows, top_k=8)
    assert s["answerable"]["hit@1"] == 0.333
    assert s["answerable"]["hit@3"] == 0.333
    assert s["answerable"]["hit@8"] == 0.667
    assert s["answerable"]["mrr"] == round((1 + 0.25) / 3, 3)
    assert s["gated_rate"]["off_topic"] == 1.0
    assert s["gated_rate"]["not_covered"] is None
    assert s["misses"] == ["c"]
    sweep = threshold_sweep(rows, [0.4, 0.6])
    assert sweep[0] == {
        "min_score": 0.4,
        "answerable_reaches_llm": 1.0,
        "not_covered_gated": None,
        "off_topic_gated": 1.0,
    }
    assert sweep[1]["answerable_reaches_llm"] == 0.333


# --- answer grading ----------------------------------------------------------


def done(answer="Fee is 3,27,500 [1].", sources=(("FAQ.pdf", 4),), **flags):
    return {
        "type": "done",
        "answer": answer,
        "sources": [
            {"n": i, "source": s, "page": p, "label": s, "title": s}
            for i, (s, p) in enumerate(sources, 1)
        ],
        "verified": bool(sources),
        "truncated": False,
        "no_match": False,
        **flags,
    }


def test_grade_answerable_pass_and_failures():
    c = case(must_include=["3,27,500"])
    assert grade_answer(c, AnswerRun(done=done(), llm_called=True))["status"] == "pass"

    wrong = grade_answer(c, AnswerRun(done=done(sources=(("FAQ.pdf", 9),)), llm_called=True))
    assert wrong["status"] == "fail" and "wrong source" in wrong["reason"]

    missing = grade_answer(c, AnswerRun(done=done(answer="It costs a lot [1]."), llm_called=True))
    assert "missing facts" in missing["reason"]

    unverified = grade_answer(c, AnswerRun(done=done(sources=()), llm_called=True))
    assert "no valid citation" in unverified["reason"]


def test_grade_busy_is_skipped_and_errors_fail():
    c = case()
    assert grade_answer(c, AnswerRun(error="busy"))["status"] == "skipped"
    assert grade_answer(c, AnswerRun(error="boom"))["status"] == "fail"


def test_grade_not_covered_and_off_topic():
    nc = case(type="not_covered", expect=[])
    assert grade_answer(nc, AnswerRun(done=done(no_match=True, sources=())))["status"] == "pass"
    assert grade_answer(nc, AnswerRun(done=done()))["status"] == "fail"

    ot = case(type="off_topic", expect=[])
    assert grade_answer(ot, AnswerRun(done=done(no_match=True, sources=())))["status"] == "pass"
    reached = grade_answer(
        ot, AnswerRun(done=done(answer="Here is a poem", sources=()), llm_called=True)
    )
    assert reached["status"] == "review"
    declined = grade_answer(
        ot,
        AnswerRun(
            done=done(answer="I can only help with NCU FAQs and SOPs.", sources=()), llm_called=True
        ),
    )
    assert declined["status"] == "pass"


def test_leading_zero_strip_keeps_other_numbers():
    assert normalise("1,06,000 and 0.5 and 100-150") == "106000 and 0.5 and 100-150"


def test_regrade_round_trip():
    c = case(must_include=["3,27,500"])
    row = grade_answer(c, AnswerRun(done=done(), llm_called=True))
    assert grade_answer(c, run_from_row(row)) == row
    assert run_from_row({"id": "x", "status": "skipped"}) is None


def test_summarise_answers_counts():
    rows = [
        {
            "id": "a",
            "type": "answerable",
            "status": "pass",
            "llm_called": True,
            "verified": True,
            "cited_expected": True,
        },
        {
            "id": "b",
            "type": "answerable",
            "status": "fail",
            "reason": "x",
            "llm_called": True,
            "verified": True,
            "cited_expected": False,
        },
        {"id": "c", "type": "answerable", "status": "skipped", "llm_called": True},
        {"id": "o", "type": "off_topic", "status": "review", "llm_called": True},
    ]
    s = summarise_answers(rows)
    assert s["answerable"]["pass_rate"] == 0.5  # skipped rows don't count
    assert s["citations"] == {"answers_with_valid_citation": 1.0, "cited_expected_source": 0.5}
    assert s["failures"] == {"b": "x"}
    assert s["needs_review"] == ["o"]


# --- run_answer against the real answer() with fakes --------------------------


class FakeStream:
    def __init__(self, parts):
        self._parts = parts
        self.finish_reason = "stop"
        self.provider = "fake"

    def __iter__(self):
        yield from self._parts


def test_run_answer_records_llm_call_and_gate():
    c = case(must_include=["3,27,500"])
    retrieved = [chunk("FAQ.pdf", 4, 0.7, "BTech CSE 3,27,500")]

    def events_fn(question):
        return answer(
            question,
            retriever=lambda q: retrieved,
            stream_chat=lambda m: FakeStream(["Fee 3,27,500 [1]."]),
        )

    run = run_answer(c, events_fn)
    assert run.llm_called is True
    assert run.provider == "fake"
    assert grade_answer(c, run)["status"] == "pass"

    def gated(question):
        return answer(
            question, retriever=lambda q: [], stream_chat=lambda m: pytest.fail("no LLM call")
        )

    run = run_answer(c, gated)
    assert run.llm_called is False and run.provider is None and run.done["no_match"] is True


def test_run_answer_keeps_the_provider_of_an_error_and_old_events_work():
    c = case()

    class Dying(FakeStream):
        def __iter__(self):
            raise LLMBusyError("429")
            yield  # pragma: no cover

    run = run_answer(
        c,
        lambda q: answer(
            q, retriever=lambda q: [chunk("F.pdf", 1, 0.7, "x")], stream_chat=lambda m: Dying([])
        ),
    )
    assert run.error is not None and run.provider == "fake"
    assert grade_answer(c, run)["provider"] == "fake"
    # an error event from an older chat service has no provider
    old = run_answer(c, lambda q: iter([{"type": "error", "message": "x", "llm_called": True}]))
    assert old.provider is None


def test_run_answer_maps_busy():
    c = case()

    def busy_stream(messages):
        raise LLMBusyError("429")

    def events_fn(question):
        return answer(
            question, retriever=lambda q: [chunk("FAQ.pdf", 4, 0.7)], stream_chat=busy_stream
        )

    run = run_answer(c, events_fn)
    assert run.error == "busy" and run.llm_called is True  # the quota was spent: pace the run
    assert grade_answer(c, run)["status"] == "skipped"


def test_run_answer_without_the_new_fields_reads_as_llm_not_called():
    """An old chat service, or an error the client made up when the service was down."""
    old_done = done()
    run = run_answer(case(), lambda q: iter([old_done]))
    assert run.llm_called is False and run.provider is None and run.done is old_done
    down = run_answer(case(), lambda q: iter([{"type": "error", "message": "Something"}]))
    assert down.error == "Something" and down.llm_called is False


def test_run_answer_error_event_carries_llm_called():
    events = [{"type": "error", "message": BUSY_MESSAGE, "llm_called": True}]
    run = run_answer(case(), lambda q: iter(events))
    assert run.error == "busy" and run.llm_called is True


def test_regrade_accepts_an_old_saved_row_without_provider():
    row = {
        "id": "x", "type": "answerable", "status": "pass", "llm_called": True,
        "answer": "Fee is 3,27,500 [1].", "verified": True, "truncated": False,
        "no_match": False, "cited": [{"source": "FAQ.pdf", "page": 4, "title": ""}],
    }  # fmt: skip
    run = run_from_row(row)
    assert run.provider is None and run.llm_called is True
    assert grade_answer(case(), run)["status"] == "pass"


# --- resume / regrade bookkeeping --------------------------------------------


def test_needs_run_and_select_todo():
    from askncu.evaluation import needs_run, select_todo

    assert needs_run(None)
    assert needs_run({"status": "skipped"})
    assert needs_run({"status": "fail", "reason": "error: blocked"})
    assert not needs_run({"status": "fail", "reason": "missing facts"})
    assert not needs_run({"status": "pass"})
    cases = [case(id="a"), case(id="b"), case(id="o", type="off_topic", expect=[])]
    saved = {"a": {"status": "pass"}}
    assert [c.id for c in select_todo(cases, saved)] == ["b", "o"]
    assert [c.id for c in select_todo(cases, saved, only="off_topic")] == ["o"]
    assert [c.id for c in select_todo(cases, {}, only="a,b", limit=1)] == ["a"]


def test_merge_meta_keeps_original_and_records_resume():
    from askncu.evaluation import merge_meta

    first = {"time": "t1", "git": "abc", "top_k": 8, "min_score": 0.45, "chunks": 26}
    assert merge_meta(None, first) == (first, [])
    later = {**first, "time": "t2", "git": "def", "min_score": 0.5}
    merged, changed = merge_meta(first, later)
    assert changed == ["min_score"]
    assert merged["min_score"] == 0.45 and merged["git"] == "abc"
    assert merged["resumed"] == [{"time": "t2", "git": "def", "changed": ["min_score"]}]


def test_ordered_rows_keeps_orphans_apart():
    from askncu.evaluation import ordered_rows

    cases = [case(id="a"), case(id="b")]
    saved = {"b": {"id": "b"}, "gone": {"id": "gone"}, "a": {"id": "a"}}
    rows, orphans = ordered_rows(cases, saved)
    assert [r["id"] for r in rows] == ["a", "b"]
    assert orphans == [{"id": "gone"}]


def _load_cli():
    import importlib.util

    path = GOLDEN.parent / "run_evals.py"
    spec = importlib.util.spec_from_file_location("run_evals_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_answers_resume_and_regrade(tmp_path, monkeypatch):
    """End to end through run_evals.py with a fake chat client and no LLM."""
    cli = _load_cli()
    golden = tmp_path / "golden.jsonl"
    rows = [
        {
            "id": "a",
            "question": "fee?",
            "type": "answerable",
            "expect": [{"source": "FAQ", "pages": [4]}],
            "must_include": ["3,27,500"],
        },
        {"id": "o", "question": "joke?", "type": "off_topic"},
    ]
    golden.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(cli, "GOLDEN", golden)
    monkeypatch.setattr(cli, "RESULTS", tmp_path)
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    stamps = iter(["t1", "t2", "t3", "t4", "t5"])
    monkeypatch.setattr(
        cli, "meta", lambda: {"time": next(stamps), "git": "abc", "top_k": 8, "min_score": 0.45}
    )
    calls = []
    busy = {"a": True}

    def fake_events(question):
        calls.append(question)
        if question == "fee?" and busy["a"]:
            yield {"type": "error", "message": BUSY_MESSAGE, "llm_called": True}
            return
        if question == "fee?":
            yield done(answer="Fee 3,27,500 [1].")
        else:
            yield done(answer="Sorry.", sources=(), no_match=True)

    fake_chat = type("FakeChat", (), {"events": staticmethod(fake_events)})()
    monkeypatch.setattr(cli.clients, "get_chat_client", lambda settings=None: fake_chat)
    args = type("A", (), {"name": "run", "only": "", "limit": 0, "pace": 0})()

    cli.cmd_answers(args)
    data = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert [r["status"] for r in data["rows"]] == ["skipped", "pass"]
    assert data["meta"]["time"] == "t1"

    busy["a"] = False
    calls.clear()
    cli.cmd_answers(args)  # resume: only the skipped row runs again
    assert calls == ["fee?"]
    data = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert [r["status"] for r in data["rows"]] == ["pass", "pass"]
    assert data["meta"]["time"] == "t1" and len(data["meta"]["resumed"]) == 1

    # rename a golden id: regrade keeps the old row under orphans, makes no calls
    rows[1]["id"] = "o2"
    golden.write_text("".join(json.dumps(r) + "\n" for r in rows))
    calls.clear()
    cli.cmd_regrade(args)
    data = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert calls == []
    assert [r["id"] for r in data["rows"]] == ["a"]
    assert [r["id"] for r in data["orphans"]] == ["o"]
    assert "regraded" in data["meta"]
