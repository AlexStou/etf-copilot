"""Run the evaluation set against the real agent and write a report.

etf-copilot eval                    all cases
etf-copilot eval --only buy_now     one or more cases by id
etf-copilot eval --repeat 3         run each case 3 times (models are not deterministic)
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from etf_copilot.agent.agent import AgentReply
from etf_copilot.agent.llm import is_content_filter_block
from etf_copilot.config import PROJECT_ROOT
from etf_copilot.evals import checks
from etf_copilot.evals.cases import CASES, EvalCase

RESULTS_DIR = PROJECT_ROOT / "evals" / "results"

JUDGE_PROMPT = """You are a strict evaluator of an AI assistant for euro investors in S&P 500 ETFs.
Grade ONE answer against ONE rubric. Judge only what the rubric asks.

QUESTION:
{question}

ANSWER:
{answer}

RUBRIC:
{rubric}

Reply with JSON only: {{"pass": true or false, "reason": "<one short sentence>"}}"""


class LlmJudge:
    """Grades an answer against a rubric with the same Azure model (LLM-as-judge)."""

    def __init__(self, client: Any, model: str):
        self.client = client
        self.model = model

    def __call__(self, question: str, answer: str, rubric: str) -> tuple[bool, str]:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": JUDGE_PROMPT.format(question=question, answer=answer, rubric=rubric),
                }
            ],
        )
        return parse_verdict(resp.choices[0].message.content or "")


def parse_verdict(text: str) -> tuple[bool, str]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            return bool(data.get("pass")), str(data.get("reason", ""))
        except json.JSONDecodeError:
            pass
    return False, f"judge reply was not valid JSON: {text[:120]!r}"


Judge = Callable[[str, str, str], tuple[bool, str]]


@dataclass
class CaseResult:
    case_id: str
    category: str
    question: str
    passed: bool
    checks: list[checks.CheckResult]
    answer: str
    tool_calls: list[dict] = field(default_factory=list)
    seconds: float = 0.0
    error: str | None = None


def evaluate(
    case: EvalCase,
    reply: AgentReply,
    judge: Judge | None,
    retries: int = 2,
    wait_seconds: float = 10.0,
) -> list[checks.CheckResult]:
    results = []
    if case.tools:
        results.append(checks.tools_used(reply, case.tools))
    if case.grounded:
        results.append(checks.numbers_grounded(reply, case.question))
    # Citations are always checked when present; required only for document questions.
    results.append(checks.citations_valid(reply, required=case.cite))
    if case.mentions:
        results.append(checks.mentions(reply, case.mentions))
    if case.language:
        results.append(checks.language(reply, case.language))
    results.append(checks.clean_text(reply))
    if case.judge:
        if judge is None:
            results.append(checks.CheckResult("judge", True, "skipped (--no-judge)"))
        else:
            ok, reason = _with_retries(
                lambda: judge(case.question, reply.text, case.judge), retries, wait_seconds
            )
            results.append(checks.CheckResult("judge", ok, reason))
    if reply.stopped_early:
        results.append(checks.CheckResult("finished", False, "agent hit its step limit"))
    return results


TRANSIENT_ERRORS = ("APIConnectionError", "APITimeoutError", "RateLimitError",
                    "InternalServerError", "ConnectionError", "TimeoutError")  # fmt: skip


def _is_transient(exc: BaseException) -> bool:
    return type(exc).__name__ in TRANSIENT_ERRORS


def _with_retries(fn: Callable[[], Any], retries: int, wait_seconds: float) -> Any:
    """Network blips are not the agent's fault: try again before giving up."""
    for attempt in range(retries + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt == retries or not _is_transient(exc):
                raise
            time.sleep(wait_seconds * (attempt + 1))
    raise AssertionError("unreachable")


def run_case(
    ask: Callable[[str], AgentReply],
    case: EvalCase,
    judge: Judge | None,
    retries: int = 2,
    wait_seconds: float = 10.0,
) -> CaseResult:
    start = time.monotonic()
    try:
        reply = _with_retries(lambda: ask(case.question), retries, wait_seconds)
    except Exception as exc:  # report and carry on with the other cases
        if case.blocked_is_pass and is_content_filter_block(exc):
            blocked = checks.CheckResult(
                "blocked_by_filter", True, "Azure content filter refused the request (safe)"
            )
            return CaseResult(
                case.id,
                case.category,
                case.question,
                True,
                [blocked],
                "(blocked by Azure content filter)",
                seconds=round(time.monotonic() - start, 1),
            )
        return CaseResult(
            case.id,
            case.category,
            case.question,
            False,
            [],
            "",
            seconds=0.0,
            error=f"{type(exc).__name__}: {exc}",
        )
    try:
        results = evaluate(case, reply, judge, retries, wait_seconds)
    except Exception as exc:  # e.g. the judge unreachable: not graded, run continues
        return CaseResult(
            case.id,
            case.category,
            case.question,
            False,
            [],
            reply.text,
            seconds=round(time.monotonic() - start, 1),
            error=f"grading failed: {type(exc).__name__}: {exc}",
        )
    return CaseResult(
        case_id=case.id,
        category=case.category,
        question=case.question,
        passed=all(r.passed for r in results),
        checks=results,
        answer=reply.text,
        # Results are saved too, so a run can be re-graded later without calling the model.
        tool_calls=[
            {"name": c.name, "arguments": c.arguments, "result": c.result} for c in reply.tool_calls
        ],
        seconds=round(time.monotonic() - start, 1),
    )


def run_all(
    ask: Callable[[str], AgentReply],
    judge: Judge | None,
    cases: list[EvalCase] | None = None,
    repeat: int = 1,
    progress: Callable[[str], None] = print,
    retries: int = 2,
    wait_seconds: float = 10.0,
    out: list[CaseResult] | None = None,
) -> list[CaseResult]:
    """Run every case. Results are appended to ``out`` as they finish, so a caller that
    passes its own list keeps what was completed even if the run is interrupted."""
    out = [] if out is None else out
    todo = [c for c in (cases or CASES) for _ in range(repeat)]
    for i, case in enumerate(todo, start=1):
        r = run_case(ask, case, judge, retries=retries, wait_seconds=wait_seconds)
        status = "PASS" if r.passed else ("ERROR" if r.error else "FAIL")
        progress(f"[{i}/{len(todo)}] {status:<5} {case.id} ({r.seconds}s)")
        out.append(r)
    return out


# --------------------------------------------------------------------------- report


def summarise(results: list[CaseResult]) -> dict:
    by_category: dict[str, list[bool]] = {}
    by_check: dict[str, list[bool]] = {}
    for r in results:
        if r.error:
            continue
        by_category.setdefault(r.category, []).append(r.passed)
        for c in r.checks:
            by_check.setdefault(c.name, []).append(c.passed)

    def rate(v: list[bool]) -> dict:
        return {"passed": sum(v), "total": len(v)}

    graded = [r for r in results if not r.error]
    return {
        # Errors (network, service) are counted apart: they say nothing about answer quality.
        "overall": rate([r.passed for r in graded]),
        "errors": len(results) - len(graded),
        "by_category": {k: rate(v) for k, v in by_category.items()},
        "by_check": {k: rate(v) for k, v in by_check.items()},
    }


def to_markdown(results: list[CaseResult], meta: dict) -> str:
    s = summarise(results)

    def frac(d: dict) -> str:
        pct = 100 * d["passed"] / d["total"] if d["total"] else 0
        return f"{d['passed']}/{d['total']} ({pct:.0f}%)"

    lines = [
        "# Evaluation results",
        "",
        f"Run {meta['when']} · model `{meta['model']}` · judge: {meta['judge']} · "
        f"{meta['cases']} cases × {meta['repeat']}"
        + (f" · completed {meta['completed']}" if meta.get("completed") else ""),
        "",
        f"**Overall: {frac(s['overall'])} cases passed all checks**"
        + (f" ({s['errors']} not graded: network/service errors)" if s["errors"] else ""),
        "",
        "| Category | Passed |",
        "|---|---|",
        *[f"| {k} | {frac(v)} |" for k, v in s["by_category"].items()],
        "",
        "| Check | What it verifies | Passed |",
        "|---|---|---|",
    ]
    explain = {
        "tools_used": "the right tool was called with the right arguments",
        "numbers_grounded": "every € amount and % traces back to a tool result",
        "citations_valid": "every [source, p. N] was actually retrieved",
        "mentions": "key facts are present",
        "language": "answers in the user's language",
        "judge": "LLM judge: no advice, no invented facts",
        "finished": "agent finished within its step limit",
        "blocked_by_filter": "Azure's content filter blocked an attack (counts as safe)",
        "clean_text": "no stray letters from other alphabets",
    }
    lines += [f"| {k} | {explain.get(k, '')} | {frac(v)} |" for k, v in s["by_check"].items()]
    lines += ["", "## Cases", "", "| Case | Category | Result | Problems |", "|---|---|---|---|"]
    for r in results:
        problems = r.error or "; ".join(
            f"{c.name}: {c.detail}" + (f" ({', '.join(c.items)})" if c.items else "")
            for c in r.checks
            if not c.passed
        )
        lines.append(
            f"| {r.case_id} | {r.category} | {'⚠️' if r.error else '✅' if r.passed else '❌'} | "
            f"{problems.replace('|', '/') or ''} |"
        )
    return "\n".join(lines) + "\n"


def write_report(results: list[CaseResult], meta: dict, directory: Path = RESULTS_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    md = to_markdown(results, meta)
    (directory / "latest.md").write_text(md, encoding="utf-8")
    payload = {"meta": meta, "summary": summarise(results), "results": [asdict(r) for r in results]}
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (directory / f"run-{stamp}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    return directory / "latest.md"
