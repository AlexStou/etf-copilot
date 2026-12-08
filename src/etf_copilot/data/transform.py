"""Turn raw source data into the monthly euro series the analytics use.

The key output is a monthly table with, for each month:

* ``price_usd`` / ``price_eur``     S&P 500 price index (no dividends)
* ``tr_usd`` / ``tr_eur``           gross total return index (dividends reinvested, no costs)
* ``etf_est_eur``                   estimate of what an Irish-domiciled accumulating UCITS ETF
                                    (like SXR8) delivered in euros: dividends after 15% US
                                    withholding tax, minus the annual fee (TER)
* ``eur_per_usd``                   average exchange rate in that month
* ``dividend_estimated``            True where the source had no dividend yet and we assumed
                                    the last known dividend yield
"""

from __future__ import annotations

import numpy as np
import pandas as pd

US_DIVIDEND_WITHHOLDING_IRISH_FUND = 0.15  # US tax on dividends paid to Irish-domiciled funds


def monthly_average_fx(fx_daily: pd.DataFrame) -> pd.DataFrame:
    """Average the daily EUR/USD rate per calendar month (date = first day of the month).

    The Shiller S&P 500 price is also a monthly average of daily closes, so this keeps the
    two series consistent.
    """
    fx = fx_daily.copy()
    fx["date"] = fx["date"].dt.to_period("M").dt.to_timestamp()
    return fx.groupby("date", as_index=False)["eur_per_usd"].mean()


def fill_missing_dividends(sp: pd.DataFrame) -> pd.DataFrame:
    """For recent months without dividend data, assume the last known dividend yield.

    Adds a boolean ``dividend_estimated`` column so the estimate is never hidden.
    """
    out = sp.copy()
    known = out["dividend_usd"].notna()
    out["dividend_estimated"] = ~known
    if not known.any():
        raise ValueError("No dividend data at all; cannot build a total return index")

    last_idx = known[known].index[-1]
    last_yield = out.loc[last_idx, "dividend_usd"] / out.loc[last_idx, "price_usd"]
    after = out.index > last_idx
    out.loc[after, "dividend_usd"] = out.loc[after, "price_usd"] * last_yield
    # Gaps before the last known value (rare) are filled from the previous month.
    out["dividend_usd"] = out["dividend_usd"].ffill()
    return out


def total_return_index(
    price: pd.Series,
    annual_dividend: pd.Series,
    dividend_tax: float = 0.0,
    annual_fee: float = 0.0,
) -> pd.Series:
    """Monthly total return index, starting at the first price.

    Each month: growth = (P_t + net_dividend_t / 12) / P_{t-1}, then the fee for one month
    is deducted. ``annual_dividend`` is the dividend per index unit over a year.
    """
    p = price.to_numpy(dtype=float)
    d = annual_dividend.to_numpy(dtype=float) * (1.0 - dividend_tax)
    growth = np.ones_like(p)
    growth[1:] = (p[1:] + d[1:] / 12.0) / p[:-1]
    growth[1:] *= (1.0 - annual_fee) ** (1.0 / 12.0)
    return pd.Series(p[0] * np.cumprod(growth), index=price.index)


def build_sp500_eur_monthly(
    sp_monthly: pd.DataFrame,
    fx_daily: pd.DataFrame,
    ter: float = 0.0007,
) -> pd.DataFrame:
    """Combine the S&P 500 monthly data with EUR/USD into the euro investor's view.

    Only months where an exchange rate exists are kept (the euro started in 1999).
    """
    sp = fill_missing_dividends(sp_monthly)
    fx = monthly_average_fx(fx_daily)
    df = sp.merge(fx, on="date", how="inner").sort_values("date").reset_index(drop=True)
    if df.empty:
        raise ValueError("No overlapping months between S&P 500 and EUR/USD data")

    df["tr_usd"] = total_return_index(df["price_usd"], df["dividend_usd"])
    etf_usd = total_return_index(
        df["price_usd"],
        df["dividend_usd"],
        dividend_tax=US_DIVIDEND_WITHHOLDING_IRISH_FUND,
        annual_fee=ter,
    )
    df["price_eur"] = df["price_usd"] * df["eur_per_usd"]
    df["tr_eur"] = df["tr_usd"] * df["eur_per_usd"]
    df["etf_est_eur"] = etf_usd * df["eur_per_usd"]

    cols = [
        "date",
        "price_usd",
        "dividend_usd",
        "dividend_estimated",
        "eur_per_usd",
        "tr_usd",
        "price_eur",
        "tr_eur",
        "etf_est_eur",
    ]
    return df[cols]


# --------------------------------------------------------------------------- bonds and cash

BOND_MODEL_MATURITY_YEARS = 8.0  # close to the average maturity of a euro government bond ETF
BOND_ETF_TER = 0.0015  # e.g. Xtrackers Eurozone Government Bond (DBXN)
CASH_FUND_FEE = 0.001  # e.g. a euro overnight-rate money-market ETF


def bond_price(coupon: float, years: float, yield_: float) -> float:
    """Price (per 1 of face value) of a bond paying ``coupon`` once a year, at ``yield_``.

    Uses the annuity formula, which also works for a fractional number of years and for
    negative yields (as in 2015-2021).
    """
    if abs(yield_) < 1e-9:
        return coupon * years + 1.0
    discount = (1.0 + yield_) ** -years
    return coupon * (1.0 - discount) / yield_ + discount


def bond_total_return_index(
    yields: pd.Series,
    maturity_years: float = BOND_MODEL_MATURITY_YEARS,
    annual_fee: float = BOND_ETF_TER,
) -> pd.Series:
    """Model a fund that always holds a bond of ``maturity_years`` bought at par.

    Each month the fund earns one month of coupon and gains or loses value as yields move:
    the bond bought last month at yield y0 (coupon = y0) is valued at this month's yield y1
    with one month less to maturity, then rolled into a new bond. Standard textbook way to
    turn a yield series into a total return series.
    """
    y = yields.to_numpy(dtype=float)
    growth = np.ones_like(y)
    for t in range(1, len(y)):
        price = bond_price(y[t - 1], maturity_years - 1 / 12, y[t])
        growth[t] = (price + y[t - 1] / 12) * (1.0 - annual_fee) ** (1 / 12)
    return pd.Series(100.0 * np.cumprod(growth), index=yields.index)


def cash_index(annual_rates: pd.Series, annual_fee: float = CASH_FUND_FEE) -> pd.Series:
    """A money-market fund earning the given rate, minus its fee. The rate of month t-1 is
    earned during month t."""
    r = annual_rates.to_numpy(dtype=float)
    growth = np.ones_like(r)
    growth[1:] = (1.0 + r[:-1] - annual_fee) ** (1 / 12)
    return pd.Series(100.0 * np.cumprod(growth), index=annual_rates.index)


def monthly_average_rate(daily: pd.DataFrame, until: pd.Timestamp | None = None) -> pd.Series:
    """Daily rate (published on business days or only when it changes) -> monthly average.

    The last rate stays in force until ``until`` (default: the end of its month), so a rate
    that was last changed months ago still counts for every month since.
    """
    s = daily.set_index("date")["rate"].sort_index()
    end = max(s.index[-1], pd.Timestamp(until) if until is not None else s.index[-1])
    s = s.reindex(pd.date_range(s.index[0], end + pd.offsets.MonthEnd(0), freq="D")).ffill()
    return s.groupby(s.index.to_period("M")).mean().to_timestamp()


def build_safe_assets_monthly(
    bond_yields: pd.DataFrame, deposit_daily: pd.DataFrame
) -> pd.DataFrame:
    """Monthly euro bond and cash indices (start at 100), from ECB rates.

    Columns: date, bond_yield, deposit_rate, bonds_eur, cash_eur.
    """
    y = bond_yields.copy()
    y["date"] = y["date"].dt.to_period("M").dt.to_timestamp()
    y = y.groupby("date")["rate"].mean()
    dep = monthly_average_rate(deposit_daily, until=y.index[-1])
    df = pd.concat({"bond_yield": y, "deposit_rate": dep}, axis=1, join="inner").dropna()
    if len(df) < 13:
        raise ValueError("Not enough overlapping months of bond yields and deposit rates")
    df["bonds_eur"] = bond_total_return_index(df["bond_yield"])
    df["cash_eur"] = cash_index(df["deposit_rate"])
    return df.rename_axis("date").reset_index()
