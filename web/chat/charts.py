"""Build chart data (for Chart.js) from the tool calls behind an answer.

The tool results sent to the LLM are kept small, so for the monthly-investing chart we
recompute the month-by-month path with the same arguments. It is the same tested function,
so the chart always matches the numbers in the answer.
"""

from __future__ import annotations

from etf_copilot.agent.tools import EtfTools
from etf_copilot.analytics.dca import dca_timeline

from .models import Message


def _dca_chart(tools: EtfTools, args: dict) -> dict:
    prices = tools.market.series("etf_estimate", "EUR", args.get("start"), args.get("end"))
    tl = dca_timeline(
        prices,
        float(args["monthly_amount_eur"]),
        float(args.get("purchase_fee_pct") or 0.0),
        float(args.get("purchase_fee_fixed_eur") or 0.0),
    )
    return {
        "type": "line",
        "title": f"€{float(args['monthly_amount_eur']):,.0f} per month: invested vs value",
        "labels": [d.strftime("%Y-%m") for d in tl.index],
        "datasets": [
            {"label": "Money invested (€)", "data": [round(v, 2) for v in tl["invested"]]},
            {"label": "Portfolio value (€)", "data": [round(v, 2) for v in tl["value"]]},
        ],
    }


def _range_chart(result: dict) -> dict:
    keys = [
        ("Worst", "final_value_worst"),
        ("10th pct", "final_value_p10"),
        ("Median", "final_value_median"),
        ("90th pct", "final_value_p90"),
        ("Best", "final_value_best"),
    ]
    return {
        "type": "bar",
        "title": (
            f"€{result['monthly_amount']:,.0f}/month for {result['years']} years: "
            f"final value vs €{result['total_invested']:,.0f} invested"
        ),
        "labels": [label for label, _ in keys],
        "datasets": [
            {"label": "Final value (€)", "data": [round(result[k], 2) for _, k in keys]},
        ],
        "reference": round(result["total_invested"], 2),
    }


def _mix_chart(result: dict) -> dict:
    """Grouped bars: worst, median and 90th-percentile outcome for each mix."""
    rows = result["portfolios"]
    keys = [
        ("Worst", "final_value_worst"),
        ("Median", "final_value_median"),
        ("90th pct", "final_value_p90"),
    ]
    return {
        "type": "bar",
        "title": (
            f"€{result['monthly_amount_eur']:,.0f}/month for {result['years']} years, by mix: "
            "final value"
        ),
        "labels": [r["name"] for r in rows],
        "datasets": [
            {"label": f"{label} (€)", "data": [round(r[k], 2) for r in rows]} for label, k in keys
        ],
        "reference": round(rows[0]["total_invested"], 2),
    }


def _goal_chart(result: dict) -> dict | None:
    """Outcome range for the user's monthly amount, against the goal."""
    if "final_value_median" not in result:
        return None
    chart = _range_chart(
        {**result, "monthly_amount": result["monthly_amount"], "years": result["years"]}
    )
    chart["title"] = (
        f"€{result['monthly_amount']:,.0f}/month for {result['years']} years vs a "
        f"€{result['goal_eur']:,.0f} goal"
    )
    chart["reference"] = round(result["goal_eur"], 2)
    chart["referenceLabel"] = "Goal (€)"
    return chart


def chart_for_message(message: Message, tools: EtfTools) -> dict | None:
    """Chart for the most recent chartable tool call in an answer (None if there isn't one)."""
    for call in reversed(list(message.tool_calls.all())):
        if call.failed:
            continue
        try:
            if call.name == "dca_backtest":
                return _dca_chart(tools, call.arguments)
            if call.name == "dca_outcome_range":
                return _range_chart(call.result)
            if call.name == "portfolio_compare":
                return _mix_chart(call.result)
            if call.name == "goal_planner" and (chart := _goal_chart(call.result)):
                return chart
        except (KeyError, ValueError, TypeError):
            continue  # never break the page because of a chart
    return None
