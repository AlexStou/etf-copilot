import numpy as np
import pandas as pd
import pytest

from etf_copilot.data.sources import DataSourceError, parse_ecb_csv, parse_fx_daily_github
from etf_copilot.data.transform import (
    fill_missing_dividends,
    monthly_average_fx,
    total_return_index,
)


def test_total_return_without_dividends_equals_price():
    price = pd.Series([100.0, 110.0, 99.0])
    tr = total_return_index(price, pd.Series([0.0, 0.0, 0.0]))
    assert np.allclose(tr, price)


def test_total_return_adds_dividends():
    price = pd.Series([100.0, 100.0])
    # 12 per year -> 1 per month on a price of 100 -> +1% in one month.
    tr = total_return_index(price, pd.Series([12.0, 12.0]))
    assert tr.iloc[-1] == pytest.approx(101.0)


def test_fee_and_dividend_tax_reduce_return():
    price = pd.Series([100.0] * 13)
    div = pd.Series([12.0] * 13)
    gross = total_return_index(price, div)
    net = total_return_index(price, div, dividend_tax=0.15, annual_fee=0.0007)
    assert net.iloc[-1] < gross.iloc[-1]


def test_missing_dividends_use_last_known_yield():
    sp = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=3, freq="MS"),
            "price_usd": [100.0, 200.0, 400.0],
            "dividend_usd": [2.0, 4.0, np.nan],
        }
    )
    out = fill_missing_dividends(sp)
    assert out["dividend_usd"].iloc[-1] == pytest.approx(8.0)  # 2% yield kept
    assert out["dividend_estimated"].tolist() == [False, False, True]


def test_monthly_average_fx():
    fx = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02", "2020-01-30", "2020-02-03"]),
            "eur_per_usd": [0.80, 0.90, 1.00],
        }
    )
    out = monthly_average_fx(fx)
    assert out["eur_per_usd"].tolist() == pytest.approx([0.85, 1.00])


def test_ecb_rates_are_inverted_to_eur_per_usd():
    csv = "KEY,TIME_PERIOD,OBS_VALUE\nX,2024-01-02,1.25\nX,2024-01-03,1.0\n"
    out = parse_ecb_csv(csv)
    assert out["eur_per_usd"].tolist() == pytest.approx([0.8, 1.0])


def test_inverted_fx_is_rejected():
    csv = "Date,Country,Exchange rate\n2024-01-02,Euro,1.10\n2024-01-03,Euro,1.45\n"
    with pytest.raises(DataSourceError):
        parse_fx_daily_github(csv)


def test_eur_series_is_usd_times_rate(synthetic_market):
    m = synthetic_market.monthly
    assert np.allclose(m["price_eur"], m["price_usd"] * m["eur_per_usd"])
    assert np.allclose(m["tr_eur"], m["tr_usd"] * m["eur_per_usd"])
    assert (m["etf_est_eur"] <= m["tr_eur"] + 1e-9).all()


def test_parse_yahoo_history_handles_timezones_and_bad_rows():
    from etf_copilot.data.sources import parse_yahoo_history

    idx = pd.DatetimeIndex(
        ["2024-01-02 00:00", "2024-01-03 00:00", "2024-01-04 00:00"], tz="Europe/Berlin"
    )
    hist = pd.DataFrame({"Open": [1, 2, 3], "Close": [500.0, np.nan, 505.0]}, index=idx)
    out = parse_yahoo_history(hist, "SXR8.DE")
    assert out["date"].dt.tz is None
    assert out["date"].dt.strftime("%Y-%m-%d").tolist() == ["2024-01-02", "2024-01-04"]
    assert out["close"].tolist() == [500.0, 505.0]


def test_parse_yahoo_history_rejects_empty():
    from etf_copilot.data.sources import parse_yahoo_history

    with pytest.raises(DataSourceError):
        parse_yahoo_history(pd.DataFrame(), "BAD")


def test_postgres_urls_use_the_psycopg_driver():
    from etf_copilot.data.store import normalize_database_url

    assert normalize_database_url("postgres://u:p@h:5432/db?sslmode=require") == (
        "postgresql+psycopg://u:p@h:5432/db?sslmode=require"
    )
    assert normalize_database_url("postgresql://u@h/db").startswith("postgresql+psycopg://")
    assert normalize_database_url("sqlite:///x.db") == "sqlite:///x.db"


def test_django_reads_the_same_database_url():
    import sys

    sys.path.insert(0, "web")
    from etf_web.settings import database_from_url

    db = database_from_url(
        "postgresql://etf%40admin:p%3Ass@srv.postgres.database.azure.com:5432/etf?sslmode=require"
    )
    assert db["ENGINE"] == "django.db.backends.postgresql"
    assert db["USER"] == "etf@admin" and db["PASSWORD"] == "p:ss"
    assert db["HOST"] == "srv.postgres.database.azure.com" and db["NAME"] == "etf"
    assert db["OPTIONS"] == {"sslmode": "require"}
