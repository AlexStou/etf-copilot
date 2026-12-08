"""Download raw data from public sources.

Every fetcher returns a tidy pandas DataFrame with a ``date`` column and checks that the
data looks sane, so a silent format change at the source fails loudly instead of
producing wrong numbers further down.

Sources
-------
Long history (always reachable, open licences, mirrored on GitHub):
* S&P 500 monthly price + dividends (Robert Shiller's dataset), via github.com/datasets/s-and-p-500
* EUR/USD daily rate (US Federal Reserve / FRED), via github.com/datasets/exchange-rates

Official / direct (used when running on your own PC or in Azure):
* EUR/USD reference rate from the European Central Bank data API (no key needed)
* Daily prices of the euro-listed ETF itself (e.g. SXR8.DE on Xetra) from Yahoo Finance,
  via the unofficial ``yfinance`` library (fine for personal/educational use)
* For bonds and cash, also from the ECB: the euro-area 10-year government bond yield
  (monthly) and the ECB deposit facility rate (daily)
"""

from __future__ import annotations

import io

import pandas as pd
import requests

from etf_copilot.config import get_settings

SP500_MONTHLY_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv"
FX_DAILY_URL = "https://raw.githubusercontent.com/datasets/exchange-rates/main/data/daily.csv"
ECB_EURUSD_URL = (
    "https://data-api.ecb.europa.eu/service/data/EXR/D.USD.EUR.SP00.A"
    "?format=csvdata&startPeriod={start}"
)


ECB_DATA_URL = (
    "https://data-api.ecb.europa.eu/service/data/{key}?format=csvdata&startPeriod={start}"
)
# Long-term interest rate (10-year government bonds), euro area, monthly average.
ECB_BOND_YIELD_10Y = "IRS/M.U2.L.L40.CI.0000.EUR.N.Z"
# ECB deposit facility rate: what banks earn overnight at the ECB; money-market funds track it.
ECB_DEPOSIT_RATE = "FM/D.U2.EUR.4F.KR.DFR.LEV"


class DataSourceError(RuntimeError):
    """Raised when a source is unreachable or returns data in an unexpected shape."""


def _get_text(url: str) -> str:
    try:
        resp = requests.get(url, timeout=get_settings().http_timeout)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise DataSourceError(f"Could not download {url}: {exc}") from exc
    return resp.text


# --------------------------------------------------------------------------- S&P 500 index


def parse_sp500_monthly(csv_text: str) -> pd.DataFrame:
    """Parse the Shiller-style monthly CSV.

    Returns columns: date, price_usd, dividend_usd (annualised dividend per index unit;
    NaN where the source has no dividend data yet).
    Note: Shiller's monthly price is the average of daily closes in that month.
    """
    df = pd.read_csv(io.StringIO(csv_text), parse_dates=["Date"])
    missing = {"Date", "SP500", "Dividend"} - set(df.columns)
    if missing:
        raise DataSourceError(f"S&P 500 file is missing columns: {missing}")

    out = pd.DataFrame(
        {
            "date": df["Date"],
            "price_usd": df["SP500"].astype(float),
            # The source writes 0.0 for months where dividends are not published yet.
            "dividend_usd": df["Dividend"].astype(float).where(df["Dividend"] > 0),
        }
    )
    out = out.dropna(subset=["price_usd"]).sort_values("date").reset_index(drop=True)
    if (out["price_usd"] <= 0).any():
        raise DataSourceError("S&P 500 file contains non-positive prices")
    return out


def fetch_sp500_monthly() -> pd.DataFrame:
    return parse_sp500_monthly(_get_text(SP500_MONTHLY_URL))


# --------------------------------------------------------------------------- EUR/USD


def _check_eur_per_usd(df: pd.DataFrame) -> pd.DataFrame:
    """EUR per 1 USD has stayed roughly between 0.6 and 1.25 since 1999."""
    if df.empty:
        raise DataSourceError("No EUR/USD observations returned")
    lo, hi = df["eur_per_usd"].min(), df["eur_per_usd"].max()
    if lo < 0.5 or hi > 1.4:
        raise DataSourceError(
            f"EUR/USD values {lo:.3f}-{hi:.3f} look inverted or wrong (expected EUR per USD)"
        )
    return df


def parse_fx_daily_github(csv_text: str) -> pd.DataFrame:
    """Parse the FRED mirror. For 'Euro' the values are EUR per 1 USD (e.g. 0.85).

    Returns columns: date, eur_per_usd.
    """
    df = pd.read_csv(io.StringIO(csv_text), parse_dates=["Date"])
    euro = df[df["Country"] == "Euro"].dropna(subset=["Exchange rate"])
    out = pd.DataFrame(
        {"date": euro["Date"], "eur_per_usd": euro["Exchange rate"].astype(float)}
    ).sort_values("date")
    return _check_eur_per_usd(out.reset_index(drop=True))


def fetch_eurusd_daily_github() -> pd.DataFrame:
    return parse_fx_daily_github(_get_text(FX_DAILY_URL))


def parse_ecb_csv(csv_text: str) -> pd.DataFrame:
    """The ECB publishes USD per 1 EUR (e.g. 1.08); we store the inverse, EUR per USD."""
    df = pd.read_csv(io.StringIO(csv_text))
    if not {"TIME_PERIOD", "OBS_VALUE"} <= set(df.columns):
        raise DataSourceError("Unexpected ECB CSV format")
    df = df.dropna(subset=["OBS_VALUE"])
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df["TIME_PERIOD"]),
            "eur_per_usd": 1.0 / df["OBS_VALUE"].astype(float),
        }
    ).sort_values("date")
    return _check_eur_per_usd(out.reset_index(drop=True))


def fetch_eurusd_ecb(start: str = "1999-01-01") -> pd.DataFrame:
    return parse_ecb_csv(_get_text(ECB_EURUSD_URL.format(start=start)))


# --------------------------------------------------------------------------- rates (ECB)


def parse_ecb_rate(csv_text: str, name: str) -> pd.DataFrame:
    """Parse an ECB rate series published in percent. Returns columns: date, rate (fraction).

    Monthly periods ("1999-01") become the first day of the month.
    """
    df = pd.read_csv(io.StringIO(csv_text))
    if not {"TIME_PERIOD", "OBS_VALUE"} <= set(df.columns):
        raise DataSourceError(f"Unexpected ECB CSV format for {name}")
    df = df.dropna(subset=["OBS_VALUE"])
    if df.empty:
        raise DataSourceError(f"No observations for {name}")
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df["TIME_PERIOD"].astype(str)),
            "rate": df["OBS_VALUE"].astype(float) / 100.0,
        }
    ).sort_values("date")
    # Euro rates since 1999 stayed between about -1% and +15%; anything else is a unit error.
    if out["rate"].min() < -0.02 or out["rate"].max() > 0.2:
        raise DataSourceError(f"{name} values look wrong (expected percent per year)")
    return out.reset_index(drop=True)


def fetch_ecb_rate(key: str, name: str, start: str = "1999-01") -> pd.DataFrame:
    return parse_ecb_rate(_get_text(ECB_DATA_URL.format(key=key, start=start)), name)


def fetch_bond_yield_10y() -> pd.DataFrame:
    return fetch_ecb_rate(ECB_BOND_YIELD_10Y, "euro area 10-year bond yield")


def fetch_deposit_rate() -> pd.DataFrame:
    return fetch_ecb_rate(ECB_DEPOSIT_RATE, "ECB deposit rate", start="1999-01-01")


# --------------------------------------------------------------------------- ETF prices


def parse_yahoo_history(history: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Turn a yfinance ``Ticker.history()`` frame into columns: date, close.

    Close is in the listing currency (EUR for Xetra). For accumulating ETFs no dividends are
    paid out, so the close price already reflects reinvested dividends and fees.
    """
    if history is None or history.empty or "Close" not in history.columns:
        raise DataSourceError(f"Yahoo returned no price history for '{symbol}'")
    idx = pd.DatetimeIndex(history.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out = pd.DataFrame({"date": idx.normalize(), "close": history["Close"].to_numpy(dtype=float)})
    out = out.dropna().drop_duplicates("date").sort_values("date").reset_index(drop=True)
    if out.empty or (out["close"] <= 0).any():
        raise DataSourceError(f"Yahoo data for '{symbol}' is empty or invalid")
    return out


def fetch_etf_daily_yahoo(symbol: str) -> pd.DataFrame:
    try:
        import yfinance as yf  # imported here so the rest of the package works without it
    except ImportError as exc:
        raise DataSourceError("yfinance is not installed: pip install yfinance") from exc
    try:
        history = yf.Ticker(symbol).history(period="max", auto_adjust=False)
    except Exception as exc:  # yfinance raises many different error types
        raise DataSourceError(f"Could not download '{symbol}' from Yahoo: {exc}") from exc
    return parse_yahoo_history(history, symbol)
