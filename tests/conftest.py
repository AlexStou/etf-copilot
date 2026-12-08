import numpy as np
import pandas as pd
import pytest

from etf_copilot.data.repository import MarketData
from etf_copilot.data.transform import build_sp500_eur_monthly


def monthly_index(n: int, start: str = "2010-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="MS")


@pytest.fixture
def synthetic_market() -> MarketData:
    """10 years of fake but well-behaved data: prices grow, fall 30%, then recover."""
    n = 120
    dates = monthly_index(n)
    price = np.concatenate(
        [np.linspace(100, 150, 48), np.linspace(150, 105, 12), np.linspace(105, 200, 60)]
    )
    sp = pd.DataFrame(
        {
            "date": dates,
            "price_usd": price,
            "dividend_usd": np.where(np.arange(n) < 100, price * 0.02, np.nan),
        }
    )
    fx_dates = pd.date_range(dates[0], dates[-1] + pd.offsets.MonthEnd(0), freq="D")
    fx = pd.DataFrame({"date": fx_dates, "eur_per_usd": np.linspace(0.80, 0.90, len(fx_dates))})
    return MarketData(build_sp500_eur_monthly(sp, fx))


@pytest.fixture
def mixed_market(synthetic_market) -> MarketData:
    """The synthetic stocks plus euro bonds and cash built from made-up ECB rates: yields fall
    from 4% to 0% (bonds gain), then jump to 3% (bonds lose); the deposit rate goes negative
    and back up."""
    from etf_copilot.data.transform import build_safe_assets_monthly

    dates = synthetic_market.monthly.index
    n = len(dates)
    yields = np.concatenate([np.linspace(0.04, 0.0, 80), np.linspace(0.0, 0.03, n - 80)])
    deposit = np.concatenate([np.linspace(0.03, -0.005, 70), np.linspace(-0.005, 0.035, n - 70)])
    safe = build_safe_assets_monthly(
        pd.DataFrame({"date": dates, "rate": yields}),
        pd.DataFrame({"date": dates, "rate": deposit}),
    )
    monthly = synthetic_market.monthly.reset_index()
    return MarketData(monthly, synthetic_market.etf_daily, safe)
