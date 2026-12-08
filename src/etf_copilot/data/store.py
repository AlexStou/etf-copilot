"""Read and write tables with SQLAlchemy.

SQLite on your PC, Azure Database for PostgreSQL in the cloud: only DATABASE_URL changes.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, inspect
from sqlalchemy.engine import Engine

from etf_copilot.config import get_settings

SP500_EUR_MONTHLY = "sp500_eur_monthly"
EURUSD_DAILY = "eurusd_daily"
SAFE_ASSETS_MONTHLY = "safe_assets_monthly"  # euro bonds and cash (money market)


def etf_daily_table(ticker: str) -> str:
    return f"etf_daily_{ticker.lower()}"


def normalize_database_url(url: str) -> str:
    """Accept the usual `postgres://` / `postgresql://` URLs and use the psycopg 3 driver."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url.removeprefix(prefix)
    return url


def get_engine(database_url: str | None = None) -> Engine:
    url = normalize_database_url(database_url or get_settings().database_url)
    if url.startswith("sqlite:///"):
        Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        return create_engine(url)
    # pool_pre_ping: a cloud database closes idle connections; check before reusing one.
    return create_engine(url, pool_pre_ping=True, pool_recycle=1800)


def write_table(df: pd.DataFrame, name: str, engine: Engine) -> None:
    """Replace the whole table. Fine for daily batch refreshes of a few thousand rows."""
    df.to_sql(name, engine, if_exists="replace", index=False)


def read_table(name: str, engine: Engine) -> pd.DataFrame:
    if not inspect(engine).has_table(name):
        raise LookupError(f"Table '{name}' not found. Run `etf-copilot ingest` first.")
    df = pd.read_sql_table(name, engine)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True) if "date" in df.columns else df
