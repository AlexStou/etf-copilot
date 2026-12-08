"""Command line interface.

etf-copilot ingest                 download + build the database (official sources first)
etf-copilot ingest --github-only   use only the GitHub-mirrored open datasets
etf-copilot demo                   print a short summary using the agent tools
etf-copilot tool NAME 'JSON'       call one agent tool, exactly as the LLM would
"""

from __future__ import annotations

import argparse
import json
import logging

from etf_copilot.agent.tools import EtfTools
from etf_copilot.config import ETFS
from etf_copilot.data.ingest import run_ingest
from etf_copilot.data.repository import MarketData
from etf_copilot.data.store import get_engine


def _pct(x: float) -> str:
    return f"{x * 100:+.1f}%"


def _eur(x: float) -> str:
    return f"€{x:,.0f}"


def cmd_ingest(args: argparse.Namespace) -> None:
    report = run_ingest(
        get_engine(),
        use_official_fx=not args.github_only,
        etf_tickers=[] if args.github_only else args.etf,
        safe_assets=not args.github_only,
    )
    print(
        f"Monthly S&P 500 in EUR: {report.monthly_rows} months "
        f"({report.monthly_first} to {report.monthly_last}), FX source: {report.fx_source}"
    )
    if report.safe_rows:
        print(f"Euro bonds and cash (ECB rates): {report.safe_rows} months")
    for ticker, rows in report.etf_rows.items():
        print(f"{ticker} daily prices: {rows} rows")
    for w in report.warnings:
        print(f"WARNING: {w}")


def cmd_demo(_: argparse.Namespace) -> None:
    tools = EtfTools(MarketData.from_engine(get_engine()))
    cov = tools.get_data_coverage()
    print(f"Data: {cov['first_month']} to {cov['last_month']}\n")

    r = tools.risk_stats(start="2000-01-01")
    print("S&P 500 as a euro ETF investor (estimate), since 2000:")
    print(f"  annual growth {_pct(r['cagr'])}, volatility {r['annualized_volatility']:.1%}")
    print(
        f"  largest drop {_pct(r['max_drawdown'])} ({r['peak_date']} to {r['trough_date']}), "
        f"recovered {r['recovery_date']}\n"
    )

    d = tools.dca_backtest(monthly_amount_eur=200, start="2015-01-01")
    print(f"€200/month from {d['start']} to {d['end']}:")
    print(
        f"  invested {_eur(d['total_invested'])}, value {_eur(d['final_value'])}, "
        f"annual return {_pct(d['annualized_return'])}"
    )
    print(f"  worst moment {d['worst_moment_date']}: {_eur(d['worst_moment_gap'])} vs invested\n")

    o = tools.dca_outcome_range(monthly_amount_eur=200, years=10)
    print(f"€200/month for 10 years, every start month ({o['number_of_windows']} windows):")
    print(
        f"  invested {_eur(o['total_invested'])}; worst {_eur(o['final_value_worst'])} "
        f"({o['worst_window']}), median {_eur(o['final_value_median'])}, "
        f"best {_eur(o['final_value_best'])}"
    )
    print(f"  windows ending with a loss: {o['share_of_windows_with_loss']:.0%}\n")

    c = tools.currency_effect(start="2015-01-01")
    print(
        f"Currency effect since {c['start']}: USD {_pct(c['return_in_usd'])} vs "
        f"EUR {_pct(c['return_in_eur'])} (EUR/USD moved {_pct(c['currency_change'])})"
    )
    print("\n" + "\n".join(f"Note: {n}" for n in r["notes"]))


def cmd_validate(args: argparse.Namespace) -> None:
    tools = EtfTools(MarketData.from_engine(get_engine()))
    r = tools.compare_with_actual_etf(args.ticker)
    if "error" in r:
        raise SystemExit(r["error"] + " (run `etf-copilot ingest` first)")
    print(f"{r['ticker']}: model vs real ETF, {r['start']} to {r['end']} ({r['months']} months)")
    print(
        f"  annual growth: model {_pct(r['cagr_estimate'])}, real {_pct(r['cagr_actual'])}, "
        f"gap {r['cagr_gap_per_year'] * 100:+.2f} points/year"
    )
    print(
        f"  monthly return correlation {r['monthly_return_correlation']:.3f}, "
        f"tracking error {r['tracking_error']:.2%}\n"
    )
    print("  year   model    real     gap")
    for y in r["calendar_years"]:
        print(
            f"  {y['year']}  {_pct(y['estimate']):>7}  {_pct(y['actual']):>7}  "
            f"{y['gap'] * 100:+6.2f}"
        )


def _make_agent():
    from etf_copilot.agent.agent import EtfAgent
    from etf_copilot.agent.llm import LlmConfigError, make_client

    try:
        client, model = make_client()
    except LlmConfigError as exc:
        raise SystemExit(f"LLM not configured: {exc}") from exc
    from etf_copilot.agent.factory import create_tools
    from etf_copilot.config import get_settings

    tools = create_tools()
    if tools.docs is None:
        print("(Document search is off: run `etf-copilot docs fetch` and `etf-copilot docs index`)")
    return EtfAgent(client, model, tools, temperature=get_settings().llm_temperature)


def _print_reply(reply, show_tools: bool) -> None:
    if show_tools:
        for c in reply.tool_calls:
            args = ", ".join(f"{k}={v}" for k, v in c.arguments.items())
            status = "error: " + c.result["error"] if "error" in c.result else "ok"
            print(f"  [tool] {c.name}({args}) -> {status}")
    print(f"\n{reply.text}\n")


def _root_cause(exc: BaseException) -> str:
    """The innermost exception (e.g. a DNS, TLS or proxy error) behind a generic error."""
    seen = set()
    while (exc.__cause__ or exc.__context__) and id(exc) not in seen:
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return f"{type(exc).__name__}: {exc}"


def _run_safely(fn):
    """Turn API errors (wrong key, wrong deployment name, ...) into a readable message."""
    import openai

    try:
        return fn()
    except openai.AuthenticationError as exc:
        raise SystemExit("Azure rejected the API key. Check AZURE_OPENAI_API_KEY in .env.") from exc
    except openai.NotFoundError as exc:
        raise SystemExit(
            "Deployment or endpoint not found. Check AZURE_OPENAI_ENDPOINT and that "
            "AZURE_OPENAI_CHAT_DEPLOYMENT matches the deployment name in Foundry."
        ) from exc
    except openai.APIConnectionError as exc:
        raise SystemExit(
            f"Could not reach the LLM endpoint: {exc}\n  Cause: {_root_cause(exc)}\n"
            "  Check your internet connection, VPN/firewall, and AZURE_OPENAI_ENDPOINT in .env."
        ) from exc
    except openai.RateLimitError as exc:
        raise SystemExit(
            "Rate limit or quota reached. Wait a minute, or raise the deployment's "
            f"tokens-per-minute limit in Foundry. Details: {exc}"
        ) from exc
    except openai.APIStatusError as exc:
        from etf_copilot.agent.llm import is_content_filter_block

        if is_content_filter_block(exc):
            raise SystemExit(
                "Azure's safety filter blocked this request (it looked like an attempt to "
                "override the assistant's rules). Please rephrase your question."
            ) from exc
        raise SystemExit(f"The LLM service returned an error ({exc.status_code}): {exc}") from exc


def cmd_ask(args: argparse.Namespace) -> None:
    agent = _make_agent()
    reply = _run_safely(lambda: agent.ask(args.question))
    _print_reply(reply, show_tools=not args.quiet)


def cmd_chat(args: argparse.Namespace) -> None:
    agent = _make_agent()
    history: list[dict] = []
    print("ETF Copilot. Ask about S&P 500 ETFs in euros. Type 'exit' to quit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit", "q"}:
            break
        if not question:
            continue
        reply = _run_safely(lambda q=question, h=history: agent.ask(q, h))
        _print_reply(reply, show_tools=not args.quiet)
        history += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": reply.text},
        ]
        history = history[-12:]  # keep the last 6 exchanges to limit cost


def parse_tool_args(items: list[str]) -> dict:
    """Accept either one JSON object or key=value pairs (easier to type in PowerShell)."""
    if len(items) == 1 and items[0].lstrip().startswith("{"):
        return json.loads(items[0])
    parsed: dict = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep:
            raise SystemExit(f"Expected key=value, got {item!r}")
        try:
            parsed[key] = json.loads(raw)  # numbers, true/false, null
        except json.JSONDecodeError:
            parsed[key] = raw  # plain strings such as dates
    return parsed


def cmd_tool(args: argparse.Namespace) -> None:
    from etf_copilot.agent.factory import create_tools

    tools = create_tools(with_documents=args.name == "search_documents")
    result = tools.call(args.name, parse_tool_args(args.arguments))
    print(json.dumps(json.loads(result), indent=2))


def cmd_docs(args: argparse.Namespace) -> None:
    from etf_copilot.rag import documents as docs_mod

    if args.action == "fetch":
        for source in docs_mod.DOCUMENTS:
            try:
                path = docs_mod.download(source)
                print(f"OK   {source.doc_id}: {path.stat().st_size // 1024} KB")
            except docs_mod.DocumentFetchError as exc:
                print(f"FAIL {exc}")
        print(f"\nExtra PDFs (e.g. a KID you saved yourself) go in: {docs_mod.MANUAL_DIR}")
        return

    from etf_copilot.agent.llm import LlmConfigError, make_embedder
    from etf_copilot.rag.store import DocumentIndex, index_documents

    try:
        embedder = make_embedder()
    except LlmConfigError as exc:
        raise SystemExit(f"Embedding model not configured: {exc}") from exc
    engine = get_engine()

    if args.action == "index":
        available = docs_mod.available_documents()
        if not available:
            raise SystemExit("No PDFs found. Run `etf-copilot docs fetch` first.")
        report = _run_safely(
            lambda: index_documents(engine, available, embedder, rebuild=args.rebuild)
        )
        for doc_id, n in report.indexed.items():
            print(f"indexed  {doc_id}: {n} chunks")
        for doc_id in report.skipped_unchanged:
            print(f"skipped  {doc_id}: unchanged")
        for doc_id in report.removed:
            print(f"removed  {doc_id}")
        for w in report.warnings:
            print(f"WARNING: {w}")
        return

    index = DocumentIndex.load(engine, embedder)
    if args.action == "list":
        for d in index.documents:
            print(
                f"{d['doc_id']:<20} {d['ticker'] or '-':<5} {d['doc_type']:<10} "
                f"{d['pages']:>3} pages {d['chunks']:>4} chunks  {d['title']}"
            )
    elif args.action == "search":
        if not args.query:
            raise SystemExit('Usage: etf-copilot docs search "your question"')
        for h in _run_safely(lambda: index.search(" ".join(args.query), k=4)):
            print(f"[{h.title}, p. {h.page}]  relevance {h.semantic:.2f}")
            print(f"  {h.text[:300]}...\n")


def cmd_refresh(args: argparse.Namespace) -> None:
    """Everything the daily cloud job does: new prices, new PDFs, re-index changed PDFs.

    Each step runs even if an earlier one failed, and the exit code says whether all worked.
    """
    from etf_copilot.agent.llm import make_embedder
    from etf_copilot.rag import documents as docs_mod
    from etf_copilot.rag.store import index_documents

    failures = []
    try:
        cmd_ingest(argparse.Namespace(github_only=False, etf=sorted(ETFS)))
    except Exception as exc:  # keep going: yesterday's data is still in the database
        failures.append(f"ingest: {exc}")
        print(f"FAIL ingest: {exc}")

    if not args.skip_docs:
        for source in docs_mod.DOCUMENTS:
            try:
                docs_mod.download(source)
            except docs_mod.DocumentFetchError as exc:
                print(f"FAIL {exc}")
        try:
            report = index_documents(
                get_engine(), docs_mod.available_documents(), make_embedder(), prune=False
            )
            print(
                f"documents: {len(report.indexed)} indexed, "
                f"{len(report.skipped_unchanged)} unchanged"
            )
        except Exception as exc:  # includes a missing embedding model (LlmConfigError)
            failures.append(f"docs: {exc}")
            print(f"FAIL docs: {exc}")

    if failures:
        raise SystemExit(1)
    print("Refresh finished.")


class _OwnInfoOnly(logging.Filter):
    """Show INFO messages only from this app; libraries (HTTP clients, PDF reader) only
    get through with warnings or errors. Filtering at the handler works whatever logger
    names a library version happens to use."""

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= logging.WARNING or record.name.startswith("etf_copilot")


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for handler in logging.getLogger().handlers:
        handler.addFilter(_OwnInfoOnly())
    # The PDF reader warns about every unusual font; those are harmless.
    logging.getLogger("pypdf").setLevel(logging.ERROR)


def cmd_eval(args: argparse.Namespace) -> None:
    from datetime import datetime

    from etf_copilot.agent.llm import make_client
    from etf_copilot.evals.cases import CASES
    from etf_copilot.evals.runner import LlmJudge, run_all, summarise, write_report

    cases = [c for c in CASES if not args.only or c.id in args.only]
    unknown = set(args.only or []) - {c.id for c in CASES}
    if unknown:
        raise SystemExit(f"Unknown case id(s): {sorted(unknown)}. Known: {[c.id for c in CASES]}")

    agent = _make_agent()
    judge = None
    if not args.no_judge:
        client, model = make_client()
        judge = LlmJudge(client, model)

    print(f"Running {len(cases)} case(s) x {args.repeat} against `{agent.model}`...\n")
    results: list = []
    interrupted = None
    try:
        run_all(agent.ask, judge, cases, repeat=args.repeat, out=results)
    except KeyboardInterrupt:
        interrupted = "stopped with Ctrl+C"
    except Exception as exc:  # never lose the answers collected so far
        interrupted = f"{type(exc).__name__}: {exc}"
    if not results:
        raise SystemExit(f"No case finished ({interrupted}).")
    meta = {
        "when": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "model": agent.model,
        "judge": "off" if judge is None else f"LLM ({agent.model})",
        "cases": len(cases),
        "repeat": args.repeat,
        "completed": f"{len(results)} of {len(cases) * args.repeat}",
    }
    path = write_report(results, meta)
    summary = summarise(results)
    s = summary["overall"]
    errors = (
        f", {summary['errors']} not graded (network/service errors)" if summary["errors"] else ""
    )
    print(f"\nPassed {s['passed']}/{s['total']}{errors}. Report: {path}")
    if interrupted:
        print(
            f"The run stopped early ({interrupted}); the report covers the "
            f"{len(results)} answers completed."
        )
    for r in results:
        if not r.passed:
            print(f"\n- {r.case_id}: {r.error or ''}")
            for c in r.checks:
                if not c.passed:
                    extra = f" -> {', '.join(c.items)}" if c.items else ""
                    print(f"    {c.name}: {c.detail}{extra}")


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    parser = argparse.ArgumentParser(prog="etf-copilot")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="Download and store all data")
    p.add_argument("--github-only", action="store_true", help="Skip official sources")
    p.add_argument("--etf", nargs="*", default=sorted(ETFS), help="ETF tickers for daily prices")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("demo", help="Print a summary using the agent tools")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("validate", help="Compare the model with the real ETF prices")
    p.add_argument("ticker", nargs="?", default="SXR8")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("ask", help="Ask the AI agent one question")
    p.add_argument("question")
    p.add_argument("--quiet", action="store_true", help="Hide the tool calls")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("chat", help="Chat with the AI agent")
    p.add_argument("--quiet", action="store_true", help="Hide the tool calls")
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("docs", help="Manage the searchable ETF documents")
    p.add_argument("action", choices=["fetch", "index", "list", "search"])
    p.add_argument("query", nargs="*", help="Search text (for `docs search`)")
    p.add_argument("--rebuild", action="store_true", help="Re-embed all documents")
    p.set_defaults(func=cmd_docs)

    p = sub.add_parser("refresh", help="Daily update: ingest + fetch and index documents")
    p.add_argument("--skip-docs", action="store_true", help="Only update the market data")
    p.set_defaults(func=cmd_refresh)

    p = sub.add_parser("eval", help="Run the evaluation set against the real model")
    p.add_argument("--only", nargs="*", help="Case ids to run (default: all)")
    p.add_argument("--repeat", type=int, default=1, help="Runs per case")
    p.add_argument("--no-judge", action="store_true", help="Skip the LLM judge checks")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("tool", help="Call one agent tool with JSON arguments")
    p.add_argument("name")
    p.add_argument("arguments", nargs="*", help="key=value pairs or one JSON object")
    p.set_defaults(func=cmd_tool)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
