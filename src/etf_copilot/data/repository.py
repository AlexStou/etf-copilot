"""One place that answers "give me series X between dates A and B"."""

from __future__ import annotations

from typing import Literal

import pandas as pd
from sqlalchemy.engine import Engine

from etf_copilot.data import store

Measure = Literal["etf_estimate", "total_return", "price"]
Currency = Literal["EUR", "USD"]

_COLUMNS: dict[tuple[str, str], str] = {
    ("etf_estimate", "EUR"): "etf_est_eur",
    ("total_return", "EUR"): "tr_eur",
    ("total_return", "USD"): "tr_usd",
    ("price", "EUR"): "price_eur",
    ("price", "USD"): "price_usd",
}

MEASURE_DESCRIPTIONS = {
    "etf_estimate": "estimated accumulating UCITS ETF in EUR (dividends after 15% US tax, "
    "minus 0.07% annual fee)",
    "total_return": "S&P 500 total return index (dividends reinvested, no costs)",
    "price": "S&P 500 price index (dividends excluded)",
}


ASSET_DESCRIPTIONS = {
    "stocks": "S&P 500 in euros, as an accumulating UCITS ETF like SXR8 (estimate)",
    "bonds": "euro-area government bonds, as an accumulating bond ETF with ~8-year maturity "
    "(modelled from the ECB 10-year yield, 0.15% fee)",
    "cash": "euro money-market fund earning the ECB deposit rate minus 0.1% "
    "(negative in 2015-2022, like real money-market funds)",
}


class MarketData:
    def __init__(
        self,
        monthly: pd.DataFrame,
        etf_daily: dict[str, pd.DataFrame] | None = None,
        safe_assets: pd.DataFrame | None = None,
    ):
        self.monthly = monthly.sort_values("date").set_index("date")
        # Daily prices of the real ETFs, keyed by ticker (only those that were downloaded).
        self.etf_daily = etf_daily or {}
        # Monthly euro bond and cash indices (None if not downloaded).
        self.safe = (
            None if safe_assets is None else safe_assets.sort_values("date").set_index("date")
        )

    @classmethod
    def from_engine(cls, engine: Engine) -> MarketData:
        from etf_copilot.config import BOND_ETF, ETFS

        etf_daily = {}
        for ticker in [*ETFS, BOND_ETF.ticker]:
            try:
                etf_daily[ticker] = store.read_table(store.etf_daily_table(ticker), engine)
            except LookupError:
                pass
        try:
            safe = store.read_table(store.SAFE_ASSETS_MONTHLY, engine)
        except LookupError:
            safe = None
        return cls(store.read_table(store.SP500_EUR_MONTHLY, engine), etf_daily, safe)

    @property
    def has_safe_assets(self) -> bool:
        return self.safe is not None

    def asset_prices(self, start: str | None = None, end: str | None = None) -> pd.DataFrame:
        """Monthly prices of stocks, bonds and cash in euros, over the months all three have."""
        if self.safe is None:
            raise LookupError(
                "Bond and cash data not loaded. Run `etf-copilot ingest` (needs the ECB API)."
            )
        df = pd.concat(
            {
                "stocks": self.monthly["etf_est_eur"],
                "bonds": self.safe["bonds_eur"],
                "cash": self.safe["cash_eur"],
            },
            axis=1,
            join="inner",
        ).dropna()
        df = df.loc[pd.Timestamp(start) if start else None : pd.Timestamp(end) if end else None]
        if len(df) < 2:
            raise ValueError(f"Not enough bond/cash data between {start} and {end}")
        return df

    @property
    def first_date(self) -> pd.Timestamp:
        return self.monthly.index.min()

    @property
    def last_date(self) -> pd.Timestamp:
        return self.monthly.index.max()

    def series(
        self,
        measure: Measure = "etf_estimate",
        currency: Currency = "EUR",
        start: str | None = None,
        end: str | None = None,
    ) -> pd.Series:
        key = (measure, currency.upper())
        if key not in _COLUMNS:
            raise ValueError(f"No data for measure={measure!r} in currency={currency!r}")
        s = self.monthly[_COLUMNS[key]]
        s = s.loc[pd.Timestamp(start) if start else None : pd.Timestamp(end) if end else None]
        if len(s) < 2:
            raise ValueError(
                f"Not enough data between {start} and {end}. Available: "
                f"{self.first_date.date()} to {self.last_date.date()}"
            )
        return s

    def eur_per_usd(self, start: str | None = None, end: str | None = None) -> pd.Series:
        s = self.monthly["eur_per_usd"]
        return s.loc[pd.Timestamp(start) if start else None : pd.Timestamp(end) if end else None]

    def estimated_dividends_from(self) -> pd.Timestamp | None:
        est = self.monthly.index[self.monthly["dividend_estimated"].astype(bool)]
        return est.min() if len(est) else None
