"""Monthly investing (dollar/euro-cost averaging) backtests.

Model: on every month in the price series you invest ``monthly_amount`` euros, pay the
broker's purchase fee, and buy fractional units at that month's price. Most EU brokers'
"savings plans" work this way.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass
class DcaResult:
    start: str
    end: str
    months: int
    monthly_amount: float
    total_invested: float
    total_fees: float
    final_value: float
    gain: float
    gain_pct: float  # gain relative to the total invested
    annualized_return: float  # money-weighted (internal rate of return), per year
    worst_moment_date: str  # when the portfolio was furthest below the money put in
    worst_moment_gap: float  # value minus invested at that moment (negative = a paper loss)
    worst_moment_gap_pct: float  # the same gap relative to the money invested by then
    # Largest fall of the ETF price during the plan. (The portfolio value itself is a poor
    # measure: new monthly deposits make it rise even while the market is falling.)
    market_max_drawdown: float

    def to_dict(self) -> dict:
        return asdict(self)


def _monthly_irr(cashflows: np.ndarray) -> float:
    """Monthly internal rate of return by bisection (robust, no extra dependencies).

    ``cashflows[t]`` is the flow at month t; investments are negative, the final value positive.
    We find the rate where the flows' value at the END of the plan sums to zero. That has the
    same root as the usual present-value formula, but only multiplies (never divides by tiny
    numbers), so it stays numerically safe for plans of 25+ years.
    """
    months_to_end = np.arange(len(cashflows))[::-1]

    def npv(rate: float) -> float:
        return float(np.sum(cashflows * (1.0 + rate) ** months_to_end))

    lo, hi = -0.99, 1.0
    f_lo, f_hi = npv(lo), npv(hi)
    if f_lo * f_hi > 0:
        raise ValueError("Could not bracket the internal rate of return")
    for _ in range(200):
        mid = (lo + hi) / 2
        f_mid = npv(mid)
        if abs(f_mid) < 1e-9:
            break
        if f_lo * f_mid < 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return (lo + hi) / 2


def dca_timeline(
    prices: pd.Series,
    monthly_amount: float,
    purchase_fee_pct: float = 0.0,
    purchase_fee_fixed: float = 0.0,
) -> pd.DataFrame:
    """Month-by-month table: invested so far, fees so far, units held, portfolio value."""
    if monthly_amount <= 0:
        raise ValueError("monthly_amount must be positive")
    s = prices.dropna()
    if len(s) < 2:
        raise ValueError("Need at least two monthly prices")
    fee = monthly_amount * purchase_fee_pct + purchase_fee_fixed
    if fee >= monthly_amount:
        raise ValueError("Fees are larger than the monthly amount")

    units_bought = (monthly_amount - fee) / s
    df = pd.DataFrame(index=s.index)
    df["price"] = s
    df["invested"] = monthly_amount * np.arange(1, len(s) + 1)
    df["fees"] = fee * np.arange(1, len(s) + 1)
    df["units"] = units_bought.cumsum()
    df["value"] = df["units"] * df["price"]
    return df


def dca_backtest(
    prices: pd.Series,
    monthly_amount: float,
    purchase_fee_pct: float = 0.0,
    purchase_fee_fixed: float = 0.0,
) -> DcaResult:
    tl = dca_timeline(prices, monthly_amount, purchase_fee_pct, purchase_fee_fixed)
    last = tl.iloc[-1]

    cashflows = np.full(len(tl), -monthly_amount, dtype=float)
    # The final month's purchase and the final valuation happen on the same date.
    cashflows[-1] += last["value"]
    irr_month = _monthly_irr(cashflows)

    gap = tl["value"] - tl["invested"]
    worst_date = gap.idxmin()
    market_dd = tl["price"] / tl["price"].cummax() - 1.0

    return DcaResult(
        start=tl.index[0].date().isoformat(),
        end=tl.index[-1].date().isoformat(),
        months=len(tl),
        monthly_amount=float(monthly_amount),
        total_invested=float(last["invested"]),
        total_fees=float(last["fees"]),
        final_value=float(last["value"]),
        gain=float(last["value"] - last["invested"]),
        gain_pct=float(last["value"] / last["invested"] - 1.0),
        annualized_return=float((1.0 + irr_month) ** 12 - 1.0),
        worst_moment_date=worst_date.date().isoformat(),
        worst_moment_gap=float(gap.loc[worst_date]),
        worst_moment_gap_pct=float(gap.loc[worst_date] / tl.loc[worst_date, "invested"]),
        market_max_drawdown=float(market_dd.min()),
    )


def rolling_dca_outcomes(
    prices: pd.Series,
    monthly_amount: float,
    years: int,
    purchase_fee_pct: float = 0.0,
    purchase_fee_fixed: float = 0.0,
) -> dict:
    """Run the same plan from every possible start month and summarise the outcomes.

    Answers "if I invest X per month for N years, what range of results did history give?"
    Windows overlap, so they are not independent experiments; treat the range as a description
    of the past, not a probability forecast.
    """
    s = prices.dropna()
    n = years * 12
    if len(s) < n:
        raise ValueError(f"Need at least {n} months of data for a {years}-year plan")

    rows = []
    for i in range(len(s) - n + 1):
        r = dca_backtest(s.iloc[i : i + n], monthly_amount, purchase_fee_pct, purchase_fee_fixed)
        rows.append((r.start, r.end, r.final_value, r.annualized_return))
    out = pd.DataFrame(rows, columns=["start", "end", "final_value", "annualized_return"])
    invested = monthly_amount * n
    worst = out.loc[out["final_value"].idxmin()]
    best = out.loc[out["final_value"].idxmax()]
    q = out["final_value"].quantile([0.1, 0.5, 0.9])

    return {
        "years": years,
        "monthly_amount": float(monthly_amount),
        "total_invested": float(invested),
        "number_of_windows": len(out),
        "first_window_start": out["start"].iloc[0],
        "last_window_start": out["start"].iloc[-1],
        "final_value_worst": float(worst["final_value"]),
        "worst_window": f"{worst['start']} to {worst['end']}",
        "final_value_p10": float(q.loc[0.1]),
        "final_value_median": float(q.loc[0.5]),
        "final_value_p90": float(q.loc[0.9]),
        "final_value_best": float(best["final_value"]),
        "best_window": f"{best['start']} to {best['end']}",
        "share_of_windows_with_loss": float((out["final_value"] < invested).mean()),
        # Gain or loss relative to the money invested, for each outcome above.
        "vs_invested_worst": float(worst["final_value"] / invested - 1),
        "vs_invested_p10": float(q.loc[0.1] / invested - 1),
        "vs_invested_median": float(q.loc[0.5] / invested - 1),
        "vs_invested_p90": float(q.loc[0.9] / invested - 1),
        "vs_invested_best": float(best["final_value"] / invested - 1),
        "annualized_return_median": float(out["annualized_return"].median()),
    }
