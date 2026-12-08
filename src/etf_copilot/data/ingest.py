"""The batch job: download, transform and store all data.

Run it with ``etf-copilot ingest``. In the cloud phase the same function is called by an
Azure Function on a daily timer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from sqlalchemy.engine import Engine

from etf_copilot.config import BOND_ETF, DEFAULT_ETF, ETFS
from etf_copilot.data import sources, store
from etf_copilot.data.quality import clean_daily_prices
from etf_copilot.data.transform import build_safe_assets_monthly, build_sp500_eur_monthly

log = logging.getLogger(__name__)


@dataclass
class IngestReport:
    monthly_rows: int = 0
    monthly_first: str = ""
    monthly_last: str = ""
    fx_source: str = ""
    etf_rows: dict[str, int] = field(default_factory=dict)
    safe_rows: int = 0  # months of euro bond + cash data
    warnings: list[str] = field(default_factory=list)


def run_ingest(
    engine: Engine,
    use_official_fx: bool = True,
    etf_tickers: list[str] | None = None,
    safe_assets: bool = True,
) -> IngestReport:
    report = IngestReport()

    # 1. Exchange rates: ECB first (official), the FRED mirror on GitHub as a fallback.
    fx = None
    if use_official_fx:
        try:
            fx = sources.fetch_eurusd_ecb()
            report.fx_source = "ECB"
        except sources.DataSourceError as exc:
            report.warnings.append(f"ECB unavailable, using FRED mirror instead ({exc})")
    if fx is None:
        fx = sources.fetch_eurusd_daily_github()
        report.fx_source = "FRED (GitHub mirror)"
    store.write_table(fx, store.EURUSD_DAILY, engine)

    # 2. S&P 500 long history converted to euros.
    sp = sources.fetch_sp500_monthly()
    monthly = build_sp500_eur_monthly(sp, fx, ter=ETFS[DEFAULT_ETF].ter)
    store.write_table(monthly, store.SP500_EUR_MONTHLY, engine)
    report.monthly_rows = len(monthly)
    report.monthly_first = monthly["date"].min().date().isoformat()
    report.monthly_last = monthly["date"].max().date().isoformat()
    n_est = int(monthly["dividend_estimated"].sum())
    if n_est:
        first_est = monthly.loc[monthly["dividend_estimated"], "date"].min().date()
        report.warnings.append(
            f"Dividends from {first_est} onward ({n_est} months) are estimated from the last "
            "known dividend yield."
        )

    # 3. Daily prices of the actual euro-listed ETFs (optional: a failure is not fatal).
    for ticker in etf_tickers or []:
        info = ETFS[ticker]
        try:
            daily = sources.fetch_etf_daily_yahoo(info.yahoo_symbol)
        except sources.DataSourceError as exc:
            report.warnings.append(f"{ticker}: daily prices skipped ({exc})")
            continue
        cleaned = clean_daily_prices(daily)
        if cleaned.rows_removed:
            report.warnings.append(
                f"{ticker}: removed {cleaned.rows_removed} bad rows up to {cleaned.removed_until} "
                f"({cleaned.reason})"
            )
        store.write_table(cleaned.data, store.etf_daily_table(ticker), engine)
        report.etf_rows[ticker] = len(cleaned.data)

    # 4. Euro bonds and cash for mixed portfolios (optional: stocks-only tools still work).
    if safe_assets:
        try:
            safe = build_safe_assets_monthly(
                sources.fetch_bond_yield_10y(), sources.fetch_deposit_rate()
            )
            store.write_table(safe, store.SAFE_ASSETS_MONTHLY, engine)
            report.safe_rows = len(safe)
        except (sources.DataSourceError, ValueError) as exc:
            report.warnings.append(f"Bonds and cash skipped ({exc})")
        try:  # a real bond ETF, to check the bond model against
            daily = clean_daily_prices(sources.fetch_etf_daily_yahoo(BOND_ETF.yahoo_symbol))
            store.write_table(daily.data, store.etf_daily_table(BOND_ETF.ticker), engine)
            report.etf_rows[BOND_ETF.ticker] = len(daily.data)
        except sources.DataSourceError as exc:
            report.warnings.append(f"{BOND_ETF.ticker}: daily prices skipped ({exc})")

    return report
