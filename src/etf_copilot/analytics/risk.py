"""Return and risk statistics for a price or total return series.

All functions take a pandas Series indexed by date and return plain Python values, so they
are easy to test and to hand to an LLM as JSON.
"""

from __future__ import annotations

import math

import pandas as pd


def _check(series: pd.Series) -> pd.Series:
    s = series.dropna()
    if len(s) < 2:
        raise ValueError("Need at least two observations")
    if (s <= 0).any():
        raise ValueError("Series must be strictly positive (prices or index levels)")
    return s


def years_between(start: pd.Timestamp, end: pd.Timestamp) -> float:
    return (end - start).days / 365.25


def total_return(series: pd.Series) -> float:
    s = _check(series)
    return float(s.iloc[-1] / s.iloc[0] - 1.0)


def cagr(series: pd.Series) -> float:
    """Compound annual growth rate between the first and last observation."""
    s = _check(series)
    years = years_between(s.index[0], s.index[-1])
    if years <= 0:
        raise ValueError("Series must span a positive amount of time")
    return float((s.iloc[-1] / s.iloc[0]) ** (1.0 / years) - 1.0)


def annualized_volatility(series: pd.Series, periods_per_year: int = 12) -> float:
    """Standard deviation of periodic returns, scaled to one year."""
    r = _check(series).pct_change().dropna()
    if len(r) < 2:
        raise ValueError("Need at least three observations for volatility")
    return float(r.std(ddof=1) * math.sqrt(periods_per_year))


def drawdown_series(series: pd.Series) -> pd.Series:
    """How far below its previous peak the series is at each date.

    0 means at a peak; -0.3 means 30% below the highest value so far.
    """
    s = _check(series)
    return s / s.cummax() - 1.0


def max_drawdown(series: pd.Series) -> dict:
    """The largest peak-to-trough fall, and how long it took to get back to the old peak."""
    s = _check(series)
    dd = drawdown_series(s)
    trough_date = dd.idxmin()
    depth = float(dd.loc[trough_date])
    peak_date = s.loc[:trough_date].idxmax()
    peak_value = s.loc[peak_date]

    after = s.loc[trough_date:]
    recovered = after[after >= peak_value]
    recovery_date = recovered.index[0] if len(recovered) else None

    def months(a: pd.Timestamp, b: pd.Timestamp) -> int:
        return (b.year - a.year) * 12 + (b.month - a.month)

    return {
        "max_drawdown": depth,
        "peak_date": peak_date.date().isoformat(),
        "trough_date": trough_date.date().isoformat(),
        "recovery_date": recovery_date.date().isoformat() if recovery_date is not None else None,
        "months_peak_to_trough": months(peak_date, trough_date),
        "months_trough_to_recovery": (
            months(trough_date, recovery_date) if recovery_date is not None else None
        ),
    }


def rolling_return_extremes(series: pd.Series, window_months: int = 12) -> dict:
    """Best and worst return over any window of ``window_months`` (monthly data)."""
    s = _check(series)
    if len(s) <= window_months:
        raise ValueError(f"Need more than {window_months} observations")
    roll = s / s.shift(window_months) - 1.0
    roll = roll.dropna()
    worst_end, best_end = roll.idxmin(), roll.idxmax()
    return {
        "window_months": window_months,
        "worst_return": float(roll.loc[worst_end]),
        "worst_window_end": worst_end.date().isoformat(),
        "best_return": float(roll.loc[best_end]),
        "best_window_end": best_end.date().isoformat(),
        "share_of_windows_negative": float((roll < 0).mean()),
    }


def risk_summary(series: pd.Series, periods_per_year: int = 12) -> dict:
    s = _check(series)
    summary = {
        "start": s.index[0].date().isoformat(),
        "end": s.index[-1].date().isoformat(),
        "years": round(years_between(s.index[0], s.index[-1]), 2),
        "total_return": total_return(s),
        "cagr": cagr(s),
        "annualized_volatility": annualized_volatility(s, periods_per_year),
        **max_drawdown(s),
    }
    if len(s) > 12:
        summary["rolling_12m"] = rolling_return_extremes(s, 12)
    return summary
