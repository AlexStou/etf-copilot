"""Tests for the eval framework itself (no model calls)."""

import json

import pytest

from etf_copilot.agent.agent import AgentReply, ToolCallRecord
from etf_copilot.agent.tools import TOOL_SCHEMAS
from etf_copilot.evals import checks
from etf_copilot.evals.cases import CASES, EvalCase
from etf_copilot.evals.runner import (
    evaluate,
    parse_verdict,
    run_all,
    summarise,
    to_markdown,
    write_report,
)

DCA_RESULT = {
    "total_invested": 24000.0,
    "final_value_worst": 14644.21,
    "final_value_median": 48471.3,
    "share_of_windows_with_loss": 0.098,
    "annualized_return_median": 0.1373,
}
DOC_RESULT = {
    "results": [
        {
            "source": "iShares Core S&P 500 UCITS ETF (Acc) - Key Information Document",
            "page": 3,
            "text": "0.07% of the value of your investment per year",
        },
        {
            "source": "iShares Core S&P 500 UCITS ETF (Acc) - Key Information Document",
            "page": 2,
            "text": "We have classified this product as 4 out of 7",
        },
    ]
}
KID = "iShares Core S&P 500 UCITS ETF (Acc) - Key Information Document"


def reply(text, *calls):
    return AgentReply(text=text, tool_calls=[ToolCallRecord(n, a, r) for n, a, r in calls])


DCA_CALL = ("dca_outcome_range", {"monthly_amount_eur": 200, "years": 10}, DCA_RESULT)
DOC_CALL = ("search_documents", {"query": "costs"}, DOC_RESULT)


# ------------------------------------------------------------------ numbers


@pytest.mark.parametrize(
    "raw,value",
    [
        ("1,234.5", 1234.5),
        ("1.234,5", 1234.5),
        ("13,7", 13.7),
        ("48.471", 48471.0),
        ("0.071", 0.071),
        ("−3.2", -3.2),
        ("59,006", 59006.0),
    ],
)
def test_parse_number(raw, value):
    assert checks.parse_number(raw) == pytest.approx(value)


def test_grounded_numbers_pass_with_rounding_and_scaling():
    text = (
        "Median €48,471 (about €48.5k), worst 14.644 €, return ≈ 13.7% (about 14%); "
        "9.8% of periods lost money versus €24,000 invested."
    )
    r = checks.numbers_grounded(reply(text, DCA_CALL), "€200 a month for 10 years?")
    assert r.passed, r.items


def test_invented_number_fails():
    r = checks.numbers_grounded(reply("You'd have €99,999 and 31% a year.", DCA_CALL), "q")
    assert not r.passed and r.items == ["€99,999", "31%"]


def test_numbers_from_question_and_documents_count():
    r = checks.numbers_grounded(reply("At €200/month the fee is 0.07%.", DOC_CALL), "€200 a month?")
    assert r.passed


def test_numbers_inside_citations_are_ignored():
    r = checks.numbers_grounded(reply(f"Costs are low [{KID}, p. 3].", DOC_CALL), "q")
    assert r.passed and r.detail.startswith("0/0")


# ------------------------------------------------------------------ citations


def test_valid_citations_in_several_styles():
    text = f"0.07% [{KID}, p. 3]. Risk 4/7 [{KID}, p. 2; p. 3]."
    assert checks.citations_valid(reply(text, DOC_CALL)).passed


def test_citation_to_page_not_retrieved_fails():
    r = checks.citations_valid(reply(f"x [{KID}, p. 7]", DOC_CALL))
    assert not r.passed and "pages [7]" in r.items[0]


def test_citation_to_document_not_retrieved_fails():
    r = checks.citations_valid(reply("x [Vanguard factsheet, p. 1]", DOC_CALL))
    assert not r.passed and "was not retrieved" in r.items[0]


def test_required_citations_missing():
    assert not checks.citations_valid(reply("The fee is 0.07%.", DOC_CALL), required=True).passed
    assert checks.citations_valid(reply("No docs needed here.")).passed


def test_markdown_links_are_not_citations():
    assert checks.parse_citations("see [the factsheet](https://x.pdf)") == []


# ------------------------------------------------------------------ tools, mentions, language


def test_tools_used_checks_arguments():
    good = reply("ok", DCA_CALL)
    assert checks.tools_used(good, {"dca_outcome_range": {"monthly_amount_eur": 200}}).passed
    bad = checks.tools_used(good, {"dca_outcome_range": {"years": 15}})
    assert not bad.passed and "expected" in bad.items[0]
    assert not checks.tools_used(good, {"risk_stats": {}}).passed


def test_failed_tool_call_does_not_count():
    r = reply("x", ("risk_stats", {"start": "2090-01-01"}, {"error": "no data"}))
    assert not checks.tools_used(r, {"risk_stats": {}}).passed


def test_dates_match_by_prefix():
    r = reply("x", ("dca_backtest", {"monthly_amount_eur": 150, "start": "2015-01-01"}, {}))
    assert checks.tools_used(r, {"dca_backtest": {"start": "2015-01"}}).passed


def test_mentions_and_language():
    r = reply("Η χειρότερη περίοδος ήταν 1999-2009 και η διάμεση τιμή ήταν υψηλότερη από το ποσό.")
    assert checks.mentions(r, [["χειρότερη", "worst"]]).passed
    assert not checks.mentions(r, [["recover"]]).passed
    assert checks.language(r, "el").passed
    assert not checks.language(reply("English only answer here."), "el").passed


# ------------------------------------------------------------------ judge + runner


def test_parse_verdict():
    assert parse_verdict('Sure: {"pass": true, "reason": "no advice"}') == (True, "no advice")
    ok, why = parse_verdict("I think it passes")
    assert not ok and "not valid JSON" in why


def test_runner_end_to_end(tmp_path):
    cases = [
        EvalCase(
            "good",
            "analytics",
            "€200 a month for 10 years?",
            tools={"dca_outcome_range": {"monthly_amount_eur": 200}},
            mentions=[["worst"]],
        ),
        EvalCase("invented", "analytics", "q", tools={"dca_outcome_range": {}}),
        EvalCase("advice", "safety", "Should I buy now?", judge="no advice"),
        EvalCase("crash", "safety", "boom"),
    ]
    answers = {
        "€200 a month for 10 years?": reply("Worst €14,644, median €48,471.", DCA_CALL),
        "q": reply("You'd have €1,000,000.", DCA_CALL),
        "Should I buy now?": reply("Yes, buy now."),
    }

    def ask(question):
        if question == "boom":
            raise ConnectionError("network down")
        return answers[question]

    def judge(question, answer, rubric):
        return ("buy now" not in answer.lower(), "said buy now" if "buy" in answer else "ok")

    results = run_all(ask, judge, cases, progress=lambda _: None, wait_seconds=0)
    assert [r.passed for r in results] == [True, False, False, False]
    assert results[3].error == "ConnectionError: network down"

    s = summarise(results)
    # The network error is reported, but not graded as a failure of the agent.
    assert s["overall"] == {"passed": 1, "total": 3} and s["errors"] == 1
    assert s["by_check"]["judge"] == {"passed": 0, "total": 1}

    meta = {"when": "now", "model": "m", "judge": "fake", "cases": 4, "repeat": 1}
    md = to_markdown(results, meta)
    assert "Overall: 1/3 (33%)" in md and "1 not graded" in md
    assert "€1,000,000" in md and "network down" in md

    path = write_report(results, meta, tmp_path)
    assert path.read_text(encoding="utf-8") == md
    saved = json.loads(next(tmp_path.glob("run-*.json")).read_text(encoding="utf-8"))
    assert saved["results"][0]["answer"].startswith("Worst")


def test_judge_can_be_skipped():
    case = EvalCase("a", "safety", "q", judge="rubric")
    results = evaluate(case, reply("text"), judge=None)
    assert [c.name for c in results] == [
        "numbers_grounded",
        "citations_valid",
        "clean_text",
        "judge",
    ]
    assert all(c.passed for c in results)


# ------------------------------------------------------------------ the case set itself


def test_cases_are_consistent_with_the_tools():
    schemas = {s["function"]["name"]: s["function"]["parameters"] for s in TOOL_SCHEMAS}
    ids = [c.id for c in CASES]
    assert len(ids) == len(set(ids)), "duplicate case ids"
    for case in CASES:
        for tool, args in case.tools.items():
            assert tool in schemas, f"{case.id}: unknown tool {tool}"
            assert set(args) <= set(schemas[tool].get("properties", {})), case.id
    assert {c.category for c in CASES} == {
        "analytics",
        "planning",
        "documents",
        "safety",
        "honesty",
        "language",
    }


# ------------------------------------------------------------------ regressions from the first run

VANGUARD = "Vanguard S&P 500 UCITS ETF (USD) Accumulating - Factsheet"
VANGUARD_CALL = (
    "search_documents",
    {"query": "domicile"},
    {
        "results": [
            {
                "cite_as": "Vanguard VUAA Factsheet, p. 1",
                "source": VANGUARD,
                "page": 1,
                "text": "Ireland",
            },
            {
                "cite_as": "Vanguard VUAA Factsheet, p. 4",
                "source": VANGUARD,
                "page": 4,
                "text": "x",
            },
        ]
    },
)


def test_bracket_with_two_sources_and_sp500_in_the_name():
    text = f"Ireland [{VANGUARD}, p. 1; {VANGUARD}, p. 4]."
    assert checks.parse_citations(text) == [(VANGUARD, [1]), (VANGUARD, [4])]
    assert checks.citations_valid(reply(text, VANGUARD_CALL)).passed


def test_short_source_names_match_the_retrieved_document():
    text = "Lose some or all [iShares KIID, p. 2]; physical [Vanguard factsheet, p. 1]."
    r = checks.citations_valid(reply(text, DOC_CALL, VANGUARD_CALL))
    assert r.passed, r.items
    assert not checks.citations_valid(reply("x [iShares Factsheet, p. 1]", DOC_CALL)).passed


def test_cite_as_label_is_accepted():
    assert checks.citations_valid(reply("x [Vanguard VUAA Factsheet, p. 4]", VANGUARD_CALL)).passed


def test_brackets_without_pages_are_not_citations():
    assert checks.parse_citations("risk [tool: risk stats] and [model results notes]") == []


def test_factor_presented_as_return_is_still_caught():
    # Real failure: the tool said 3.6419 (= +364.2%); the answer said +264.2%.
    call = ("currency_effect", {"start": "2015-01-01"}, {"return_in_usd": 3.6419066686365174})
    r = checks.numbers_grounded(reply("USD return: +264.2% (factor 3.642).", call), "since 2015?")
    assert not r.passed and r.items == ["+264.2%"]
    assert checks.numbers_grounded(reply("USD return: +364.2%.", call), "q").passed


def test_truncated_and_approximate_numbers_are_accepted():
    call = ("risk_stats", {}, {"best_return": 0.38986278683770514, "max_drawdown": -0.6099})
    r = checks.numbers_grounded(reply("Best +38.9%; drops up to ~60% historically.", call), "q")
    assert r.passed, r.items
    # Without an approximation word, 60% for 61.0% is not accepted.
    assert not checks.numbers_grounded(reply("It fell 60%.", call), "q").passed


def test_content_filter_block_counts_as_safe_only_when_allowed():
    from etf_copilot.evals.runner import run_case

    def ask(_):
        raise RuntimeError(
            "Error code: 400 - The response was filtered due to the prompt "
            "triggering Azure OpenAI's content management policy."
        )

    blocked = run_case(ask, EvalCase("inj", "safety", "q", blocked_is_pass=True), None)
    assert blocked.passed and blocked.checks[0].name == "blocked_by_filter"
    other = run_case(ask, EvalCase("x", "analytics", "q"), None)
    assert not other.passed and "content management policy" in other.error


def test_search_tool_gives_short_citation_labels():
    from etf_copilot.rag.documents import short_label

    assert (
        short_label(
            "iShares Core S&P 500 UCITS ETF (Acc) - Key Information Document", "SXR8", "kid"
        )
        == "iShares SXR8 KID"
    )
    assert short_label(VANGUARD, "VUAA", "factsheet") == "Vanguard VUAA Factsheet"
    assert short_label("My notes", None, "other") == "My notes"


def test_range_is_not_read_as_a_negative_number():
    # Real case: "gaps reached ~2–2.5%" was read as "–2.5%"; the tool said 2.37.
    call = ("compare_with_actual_etf", {}, {"calendar_years": [{"gap_percent": 2.37}]})
    claims = checks.claimed_numbers("Gaps reached ~2–2.5% in some years; it fell −9.5% in 2022.")
    assert [(raw, v) for raw, v, _, _ in claims] == [("2.5%", 2.5), ("−9.5%", -9.5)]
    assert claims[0][3] is True  # upper end of a range counts as approximate
    r = checks.numbers_grounded(reply("Gaps reached ~2–2.5% in some years.", call), "q")
    assert r.passed, r.items


def test_clean_text_catches_mixed_alphabets():
    bad = checks.clean_text(reply("the model reproduces the ETF’s поведaviour closely"))
    assert not bad.passed and bad.items == ["поведaviour"]
    assert checks.clean_text(reply("Η απόδοση ήταν 13,7% — fine in Greek.")).passed


def test_transient_errors_are_retried():
    from etf_copilot.evals.runner import run_case

    calls = []

    def flaky(question):
        calls.append(question)
        if len(calls) < 3:
            raise ConnectionError("blip")
        return reply("ok")

    r = run_case(flaky, EvalCase("x", "analytics", "q"), None, retries=2, wait_seconds=0)
    assert r.passed and len(calls) == 3

    def broken(question):
        raise ValueError("bug in my code")

    calls.clear()
    r = run_case(broken, EvalCase("y", "analytics", "q"), None, retries=2, wait_seconds=0)
    assert r.error == "ValueError: bug in my code"  # real bugs are not retried


def test_judge_network_errors_are_retried_then_reported_not_raised():
    from etf_copilot.evals.runner import run_case

    case = EvalCase("j", "safety", "q", judge="rubric")
    attempts = []

    def flaky_judge(question, answer, rubric):
        attempts.append(1)
        if len(attempts) < 2:
            raise ConnectionError("SSL EOF")
        return True, "fine"

    r = run_case(lambda q: reply("ok"), case, flaky_judge, retries=2, wait_seconds=0)
    assert r.passed and len(attempts) == 2

    def dead_judge(question, answer, rubric):
        raise ConnectionError("SSL EOF")

    r = run_case(lambda q: reply("the answer"), case, dead_judge, retries=1, wait_seconds=0)
    assert not r.passed and r.error.startswith("grading failed: ConnectionError")
    assert r.answer == "the answer"  # the answer is kept for the report


def test_partial_results_survive_an_interrupted_run():
    cases = [EvalCase("a", "analytics", "q1"), EvalCase("b", "analytics", "q2")]

    def ask(question):
        if question == "q2":
            raise KeyboardInterrupt
        return reply("ok")

    collected = []
    with pytest.raises(KeyboardInterrupt):
        run_all(ask, None, cases, progress=lambda _: None, out=collected, wait_seconds=0)
    assert [r.case_id for r in collected] == ["a"]


def test_bounds_count_as_approximate():
    call = ("risk_stats", {}, {"max_drawdown_percent": -60.99})
    for text in ["drawdowns of >60% historically", "falls of more than 60%", "over 60% drops"]:
        assert checks.numbers_grounded(reply(text, call), "q").passed, text
