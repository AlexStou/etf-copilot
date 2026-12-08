"""Mixed portfolios (stocks, bonds, cash) and goal planning.

Model: the investor holds a fixed mix of three assets and brings it back to the target
weights on a schedule. Monthly contributions buy the mix. All series are monthly, in euros.

Goal planning uses every historical window of the requested length: "in how many of the
past N-year periods would this plan have reached the goal?" Windows overlap, so the share is
a description of history, not a probability forecast.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from etf_copilot.analytics.risk import risk_summary

ASSETS = ("stocks", "bonds", "cash")
Rebalance = Literal["monthly", "yearly", "never"]


def weights_from_percent(stocks: float = 100, bonds: float = 0, cash: float = 0) -> dict:
    """{'stocks': 0.8, ...} from percentages that must add up to 100."""
    values = {"stocks": stocks, "bonds": bonds, "cash": cash}
    if any(v < 0 for v in values.values()):
        raise ValueError("Percentages can't be negative")
    total = sum(values.values())
    if abs(total - 100) > 0.5:
        raise ValueError(f"Stocks + bonds + cash must add up to 100%, not {total:g}%")
    return {k: v / total for k, v in values.items()}


def portfolio_index(
    prices: pd.DataFrame, weights: dict, rebalance: Rebalance = "yearly"
) -> pd.Series:
    """Value of 100 invested in the mix, month by month.

    ``prices`` has one column per asset (stocks, bonds, cash). With "yearly", the mix is
    reset to the target every January; with "never", the starting mix drifts freely.
    """
    if rebalance not in ("monthly", "yearly", "never"):
        raise ValueError("rebalance must be 'monthly', 'yearly' or 'never'")
    cols = [a for a in ASSETS if weights.get(a, 0) > 0]
    growth = prices[cols].pct_change().fillna(0.0).to_numpy() + 1.0
    target = np.array([weights[a] for a in cols])

    holdings = 100.0 * target
    values = np.empty(len(prices))
    for t in range(len(prices)):
        if t > 0:
            holdings = holdings * growth[t]
        total = holdings.sum()
        values[t] = total
        if rebalance == "monthly" or (rebalance == "yearly" and prices.index[t].month == 1):
            holdings = total * target
    return pd.Series(values, index=prices.index)


def mix_summary(prices: pd.DataFrame, weights: dict, rebalance: Rebalance = "yearly") -> dict:
    """Return and risk statistics of a mix over the given months."""
    return risk_summary(portfolio_index(prices, weights, rebalance))


def _window_factors(index: pd.Series, months: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """For every window of ``months`` months: how much 1 euro per month grows to (A) and how
    much 1 euro invested at the start grows to (B), valued at the window's last month."""
    p = index.to_numpy(dtype=float)
    n = len(p)
    if n < months:
        raise ValueError(f"Need at least {months} months of data, have {n}")
    inv = 1.0 / p
    csum = np.concatenate([[0.0], np.cumsum(inv)])
    starts = np.arange(0, n - months + 1)
    ends = starts + months - 1
    a = p[ends] * (csum[ends + 1] - csum[starts])  # sum of p_end / p_k over the window
    b = p[ends] / p[starts]
    windows = pd.DataFrame(
        {"start": index.index[starts].date, "end": index.index[ends].date}
    ).astype(str)
    return windows, a, b


def goal_analysis(
    index: pd.Series,
    years: int,
    goal_eur: float,
    monthly_amount: float | None = None,
    initial_amount: float = 0.0,
) -> dict:
    """How often history reached ``goal_eur`` after ``years`` with this plan, and what monthly
    amount would have reached it in 50%, 75%, 90% and 100% of the periods.

    Contributions are made at the start of each month (the first one at the start), and
    there are no purchase fees here.
    """
    if goal_eur <= 0 or years <= 0:
        raise ValueError("goal_eur and years must be positive")
    if initial_amount < 0 or (monthly_amount is not None and monthly_amount < 0):
        raise ValueError("Amounts can't be negative")
    months = int(years * 12)
    windows, a, b = _window_factors(index, months)

    # The monthly amount each window needed to end exactly at the goal.
    needed = np.maximum(0.0, (goal_eur - initial_amount * b) / a)
    needed_sorted = np.sort(needed)

    def needed_for(share: float) -> float:
        k = int(np.ceil(share * len(needed_sorted))) - 1
        return float(needed_sorted[max(k, 0)])

    out = {
        "goal_eur": float(goal_eur),
        "years": years,
        "initial_amount": float(initial_amount),
        "number_of_periods": len(windows),
        "first_period": f"{windows['start'].iloc[0]} to {windows['end'].iloc[0]}",
        "last_period": f"{windows['start'].iloc[-1]} to {windows['end'].iloc[-1]}",
        "monthly_needed_in_half_of_periods": needed_for(0.5),
        "monthly_needed_in_75pct_of_periods": needed_for(0.75),
        "monthly_needed_in_90pct_of_periods": needed_for(0.9),
        "monthly_needed_in_every_period": float(needed_sorted[-1]),
        "hardest_period": " to ".join(windows.iloc[int(np.argmax(needed))]),
        # For comparison: saving without any growth at all.
        "monthly_needed_without_growth": max(0.0, (goal_eur - initial_amount) / months),
    }
    if monthly_amount is not None:
        final = monthly_amount * a + initial_amount * b
        invested = monthly_amount * months + initial_amount
        q = np.quantile(final, [0.1, 0.5, 0.9])
        out |= {
            "monthly_amount": float(monthly_amount),
            "total_invested": float(invested),
            "share_of_periods_reaching_goal": float((final >= goal_eur).mean()),
            "final_value_worst": float(final.min()),
            "final_value_p10": float(q[0]),
            "final_value_median": float(q[1]),
            "final_value_p90": float(q[2]),
            "final_value_best": float(final.max()),
            "share_of_periods_with_loss": float((final < invested).mean()),
        }
    return out


def compare_mixes(
    prices: pd.DataFrame,
    mixes: dict[str, dict],
    years: int,
    monthly_amount: float,
    rebalance: Rebalance = "yearly",
) -> list[dict]:
    """Same monthly plan in several mixes: full-history risk plus the range of outcomes."""
    rows = []
    for name, weights in mixes.items():
        index = portfolio_index(prices, weights, rebalance)
        risk = risk_summary(index)
        windows, a, _ = _window_factors(index, int(years * 12))
        final = monthly_amount * a
        invested = monthly_amount * years * 12
        q = np.quantile(final, [0.1, 0.5, 0.9])
        rows.append(
            {
                "name": name,
                "mix_percent": {k: round(v * 100, 1) for k, v in weights.items() if v},
                "cagr": risk["cagr"],
                "annualized_volatility": risk["annualized_volatility"],
                "max_drawdown": risk["max_drawdown"],
                "max_drawdown_period": f"{risk['peak_date']} to {risk['trough_date']}",
                "months_to_recover": risk["months_trough_to_recovery"],
                "worst_12_months": risk.get("rolling_12m", {}).get("worst_return"),
                "total_invested": float(invested),
                "final_value_worst": float(final.min()),
                "final_value_p10": float(q[0]),
                "final_value_median": float(q[1]),
                "final_value_p90": float(q[2]),
                "share_of_windows_with_loss": float((final < invested).mean()),
                "number_of_windows": len(windows),
            }
        )
    return rows
