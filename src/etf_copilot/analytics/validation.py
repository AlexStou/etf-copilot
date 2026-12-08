"""Check the modelled ETF series against the real ETF's prices.

The long-history series (``etf_est_eur``) is a model built from index data. When daily prices
of the actual ETF are available, this measures how closely the model tracks reality, so the
README can say how far the backtests can be trusted.
"""

from __future__ import annotations

import math

import pandas as pd

from etf_copilot.analytics.risk import cagr


def monthly_average(daily: pd.DataFrame, value_col: str = "close") -> pd.Series:
    """Average daily prices per calendar month, dated on the 1st (matches the model's data)."""
    s = daily.set_index("date")[value_col].astype(float)
    return s.groupby(s.index.to_period("M")).mean().to_timestamp()


def compare_with_actual(estimate_monthly: pd.Series, actual_daily: pd.DataFrame) -> dict:
    actual = monthly_average(actual_daily)
    both = pd.concat({"estimate": estimate_monthly, "actual": actual}, axis=1, join="inner")
    both = both.dropna()
    # Drop the current, still incomplete month of the real ETF if the model has it too.
    if len(both) < 13:
        raise ValueError("Need at least 13 overlapping months to compare")

    rets = both.pct_change().dropna()
    diff = rets["estimate"] - rets["actual"]

    yearly = both[both.index.month == 12]
    yearly_rows = []
    for prev, cur in zip(yearly.index[:-1], yearly.index[1:], strict=False):
        e = yearly.loc[cur, "estimate"] / yearly.loc[prev, "estimate"] - 1
        a = yearly.loc[cur, "actual"] / yearly.loc[prev, "actual"] - 1
        yearly_rows.append(
            {"year": cur.year, "estimate": float(e), "actual": float(a), "gap": float(e - a)}
        )

    cagr_est, cagr_act = cagr(both["estimate"]), cagr(both["actual"])
    return {
        "start": both.index[0].date().isoformat(),
        "end": both.index[-1].date().isoformat(),
        "months": len(both),
        "cagr_estimate": cagr_est,
        "cagr_actual": cagr_act,
        "cagr_gap_per_year": cagr_est - cagr_act,
        "monthly_return_correlation": float(rets["estimate"].corr(rets["actual"])),
        # Annualised standard deviation of the monthly return differences.
        "tracking_error": float(diff.std(ddof=1) * math.sqrt(12)),
        "calendar_years": yearly_rows,
    }
