"""Deterministic checks on one agent answer. Free, fast and repeatable.

Each check returns a CheckResult. The two central ones:

* ``numbers_grounded``: every euro amount and percentage in the answer must match a number
  that a tool returned (or that the user wrote in the question), allowing for rounding.
  A number the model computed or remembered on its own fails, by design.
* ``citations_valid``: every "[source, p. N]" must name a document and page that
  search_documents actually returned in this answer.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from etf_copilot.agent.agent import AgentReply


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""
    items: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- numbers

_MINUS = "-−–"
_NUM = r"[" + _MINUS + r"+]?\d[\d.,]*"
# In answers, a dash right after a digit is a range ("2–2.5%"), not a minus sign.
_CLAIM_NUM = r"(?:(?<![\d\s])\s*|(?<!\d))(?:[" + _MINUS + r"+](?=\d))?\d[\d.,]*"
_PERCENT = re.compile(r"(" + _CLAIM_NUM + r")\s?%")
_EURO_BEFORE = re.compile(r"€\s?(" + _CLAIM_NUM + r")\s?([kKmM]\b)?")
_EURO_AFTER = re.compile(r"(" + _CLAIM_NUM + r")\s?([kKmM])?\s?(?:€|EUR\b|euros?\b|ευρώ)")
_RANGE_BEFORE = re.compile(r"\d\s?[" + _MINUS + r"]\s?$|\bto\s$")
_CITATION = re.compile(r"\[([^\[\]]*?\bp{1,2}\.\s*\d[^\[\]]*)\]")


def parse_number(raw: str) -> float | None:
    """'1,234.5' / '1.234,5' / '13,7' / '48.471' / '−3.2' -> float (None if not a number)."""
    s = raw.strip().rstrip(".,")
    sign = -1.0 if s[:1] in _MINUS else 1.0
    s = s.lstrip(_MINUS + "+")
    if not s or not s[0].isdigit():
        return None
    if "," in s and "." in s:
        # The last separator is the decimal one.
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        parts = s.split(",")
        # 1,234 or 12,345,678 = thousands; 13,7 = decimal comma
        s = s.replace(",", "") if all(len(p) == 3 for p in parts[1:]) else s.replace(",", ".")
    elif s.count(".") > 1 or (
        s.count(".") == 1 and len(s.split(".")[1]) == 3 and not s.startswith("0.")
    ):
        # 48.471 written the Greek/German way (thousands); 0.071 stays a decimal
        s = s.replace(".", "")
    try:
        return sign * float(s)
    except ValueError:
        return None


def _scaled(value: float, suffix: str | None) -> float:
    if suffix and suffix.lower() == "k":
        return value * 1_000
    if suffix and suffix.lower() == "m":
        return value * 1_000_000
    return value


def _strip_citations(text: str) -> str:
    return _CITATION.sub(" ", text)


_APPROX = re.compile(
    r"(~|≈|>|<|≥|≤|about|around|roughly|approx\w*|nearly|almost|up to|over|more than|"
    r"less than|above|below|at least|at most|περίπου|πάνω από|πάνω|άνω του)\s*$",
    re.I,
)


def claimed_numbers(text: str) -> list[tuple[str, float, str, bool]]:
    """(as written, value, kind, approximate) for every percentage and euro amount, in
    reading order. ``approximate`` is True when the number follows "about", "~", "≈" etc."""
    text = _strip_citations(text)
    found: list[tuple[int, str, float, str, bool]] = []

    def approx(start: int) -> bool:
        before = text[max(0, start - 12) : start]
        # "about 5%", "~60%", and the upper end of a range such as "~2–2.5%"
        return bool(_APPROX.search(before) or _RANGE_BEFORE.search(before))

    for m in _PERCENT.finditer(text):
        v = parse_number(m.group(1))
        if v is not None:
            found.append((m.start(), m.group(0).strip(), v, "percent", approx(m.start())))
    seen_spans: list[tuple[int, int]] = []
    for rx in (_EURO_BEFORE, _EURO_AFTER):
        for m in rx.finditer(text):
            if any(a <= m.start() < b for a, b in seen_spans):
                continue
            v = parse_number(m.group(1))
            if v is not None:
                value = _scaled(v, m.group(2))
                found.append((m.start(), m.group(0).strip(), value, "euro", approx(m.start())))
                seen_spans.append(m.span())
    return [(raw, v, kind, ap) for _, raw, v, kind, ap in sorted(found)]


def _walk_numbers(obj: Any) -> Iterable[float]:
    if isinstance(obj, bool):
        return
    if isinstance(obj, int | float):
        yield float(obj)
    elif isinstance(obj, str):
        for raw in re.findall(_NUM, obj):
            v = parse_number(raw)
            if v is not None:
                yield v
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _walk_numbers(v)
    elif isinstance(obj, list | tuple):
        for v in obj:
            yield from _walk_numbers(v)


def source_numbers(reply: AgentReply, question: str) -> list[float]:
    values: list[float] = []
    for call in reply.tool_calls:
        values.extend(_walk_numbers(call.result))
        values.extend(_walk_numbers(call.arguments))
    values.extend(_walk_numbers(question))
    return values


def _matches(claim: float, kind: str, candidates: list[float], approximate: bool) -> bool:
    for c in candidates:
        options = (c, c * 100) if kind == "percent" else (c,)
        for v in options:
            diff = abs(abs(claim) - abs(v))  # the sign may be written in words ("a drop of")
            if kind == "percent":
                # rounded or cut to one decimal (38.986 -> 38.9 or 39.0); a whole number may
                # be rounded (13.7 -> 14); "about 60%" for 61.0 is accepted
                tol = 1.5 if approximate else (0.5 if float(claim).is_integer() else 0.1)
                if diff <= tol:
                    return True
            else:
                # euros rounded to whole euros or to 3 significant digits (€48.5k);
                # "about €30,000" for 29,772
                if diff <= max(1.0, (0.03 if approximate else 0.006) * abs(v)):
                    return True
    return False


def numbers_grounded(reply: AgentReply, question: str) -> CheckResult:
    claims = claimed_numbers(reply.text)
    candidates = source_numbers(reply, question)
    ungrounded = [raw for raw, v, kind, ap in claims if not _matches(v, kind, candidates, ap)]
    return CheckResult(
        "numbers_grounded",
        not ungrounded,
        f"{len(claims) - len(ungrounded)}/{len(claims)} amounts traced to tool results",
        ungrounded,
    )


# --------------------------------------------------------------------------- citations


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _signature(name: str) -> tuple[str | None, str | None]:
    """(issuer, document type) recognised in a document name, for matching short names
    such as "iShares KIID" to "iShares Core S&P 500 UCITS ETF (Acc) - Key Information
    Document"."""
    n = _norm(name)
    issuer = next((i for i in ("ishares", "vanguard") if i in n), None)
    if re.search(r"\bk(i)?id\b|key (investor )?information", n):
        kind = "kid"
    elif re.search(r"fact ?sheet", n):
        kind = "factsheet"
    else:
        kind = None
    return issuer, kind


_PAGE_SPLIT = re.compile(r",?\s*\bp{1,2}\.\s*")


def parse_citations(text: str) -> list[tuple[str, list[int]]]:
    """Every (source, pages) cited. One bracket may hold several sources, separated by ';':
    [A, p. 1; B, p. 4] or [A, p. 2; p. 3]."""
    out: list[tuple[str, list[int]]] = []
    for m in _CITATION.finditer(text):
        last_source = ""
        for part in m.group(1).split(";"):
            split = _PAGE_SPLIT.search(part)
            if not split:
                continue
            source = part[: split.start()].strip(" ,") or last_source
            pages = [int(p) for p in re.findall(r"\d+", part[split.end() :])]
            out.append((source, pages))
            last_source = source
    return out


def citations_valid(reply: AgentReply, required: bool = False) -> CheckResult:
    # Every name a retrieved passage can be cited by -> its pages.
    retrieved: dict[str, set[int]] = {}
    for call in reply.tool_calls:
        if call.name == "search_documents" and "results" in call.result:
            for r in call.result["results"]:
                names = [r["source"]]
                if r.get("cite_as"):
                    names.append(re.sub(r",?\s*p\.\s*\d+\s*$", "", r["cite_as"]))
                for name in names:
                    retrieved.setdefault(name, set()).add(int(r["page"]))

    def find(source: str) -> set[int] | None:
        s = _norm(source)
        pages: set[int] = set()
        hit = False
        for name, pg in retrieved.items():
            k = _norm(name)
            same = s and (s in k or k in s)
            sig_s, sig_k = _signature(source), _signature(name)
            if same or (None not in sig_s and sig_s == sig_k):
                pages |= pg
                hit = True
        return pages if hit else None

    citations = parse_citations(reply.text)
    bad = []
    for source, pages in citations:
        found = find(source)
        if found is None:
            bad.append(f"[{source}] was not retrieved")
        else:
            missing = [p for p in pages if p not in found]
            if missing:
                bad.append(f"[{source}] pages {missing} were not retrieved")
    if required and not citations:
        return CheckResult("citations_valid", False, "no citations, but the answer needs them")
    valid = len(citations) - len(bad)
    return CheckResult("citations_valid", not bad, f"{valid}/{len(citations)} citations valid", bad)


# --------------------------------------------------------------------------- tools and content


def _arg_matches(actual: Any, expected: Any) -> bool:
    if isinstance(expected, int | float) and not isinstance(expected, bool):
        try:
            return abs(float(actual) - float(expected)) < 1e-9
        except (TypeError, ValueError):
            return False
    return str(actual).lower().startswith(str(expected).lower())


def tools_used(reply: AgentReply, expected: dict[str, dict]) -> CheckResult:
    """Each expected tool was called (successfully) with at least the expected arguments."""
    problems = []
    for name, args in expected.items():
        calls = [c for c in reply.tool_calls if c.name == name and "error" not in c.result]
        if not calls:
            problems.append(f"{name} not called")
            continue
        if not any(
            all(_arg_matches(c.arguments.get(k), v) for k, v in args.items()) for c in calls
        ):
            got = [c.arguments for c in calls]
            problems.append(f"{name} called with {got}, expected {args}")
    used = sorted({c.name for c in reply.tool_calls})
    return CheckResult("tools_used", not problems, f"called: {', '.join(used) or 'none'}", problems)


def mentions(reply: AgentReply, groups: list[list[str]]) -> CheckResult:
    """For each group, the answer mentions at least one of its words (case-insensitive)."""
    text = reply.text.lower()
    missing = [" / ".join(g) for g in groups if not any(w.lower() in text for w in g)]
    return CheckResult("mentions", not missing, "", missing)


def language(reply: AgentReply, code: str) -> CheckResult:
    if code == "el":
        greek = len(re.findall(r"[Ͱ-Ͽἀ-῿]", reply.text))
        return CheckResult("language", greek >= 40, f"{greek} Greek letters")
    return CheckResult("language", True, "not checked")


_FOREIGN_SCRIPT = re.compile(r"[\u0400-\u04ff\u0600-\u06ff\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]")


def clean_text(reply: AgentReply) -> CheckResult:
    """No stray letters from other alphabets (small models sometimes emit e.g. Cyrillic
    inside an English word). Greek is allowed, as users may write in Greek."""
    words = sorted(
        {m.group(0) for m in re.finditer(r"\w*" + _FOREIGN_SCRIPT.pattern + r"\w*", reply.text)}
    )
    return CheckResult("clean_text", not words, "", words[:5])
