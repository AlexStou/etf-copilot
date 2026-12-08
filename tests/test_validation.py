import numpy as np
import pandas as pd
import pytest

from etf_copilot.agent.tools import EtfTools
from etf_copilot.analytics.validation import compare_with_actual, monthly_average


def daily_prices(start: str, months: int, monthly_growth: float) -> pd.DataFrame:
    days = pd.bdate_range(start, periods=months * 21)
    level = 100 * (1 + monthly_growth) ** (np.arange(len(days)) / 21)
    return pd.DataFrame({"date": days, "close": level})


def test_monthly_average_dates_on_first_of_month():
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-31", "2024-02-01"]),
            "close": [10.0, 20.0, 30.0],
        }
    )
    s = monthly_average(df)
    assert s.index.strftime("%Y-%m-%d").tolist() == ["2024-01-01", "2024-02-01"]
    assert s.tolist() == [15.0, 30.0]


def test_identical_series_have_no_gap():
    daily = daily_prices("2015-01-01", 60, 0.01)
    estimate = monthly_average(daily) * 3.0  # different level, same growth
    r = compare_with_actual(estimate, daily)
    assert r["cagr_gap_per_year"] == pytest.approx(0.0, abs=1e-12)
    assert r["tracking_error"] == pytest.approx(0.0, abs=1e-12)
    assert len(r["calendar_years"]) >= 3


def test_needs_enough_overlap():
    daily = daily_prices("2015-01-01", 6, 0.01)
    with pytest.raises(ValueError):
        compare_with_actual(monthly_average(daily), daily)


def test_tool_reports_missing_etf_data(synthetic_market):
    assert "error" in EtfTools(synthetic_market).compare_with_actual_etf("SXR8")


def test_tool_with_real_etf_data(synthetic_market):
    synthetic_market.etf_daily["SXR8"] = daily_prices("2011-01-01", 100, 0.008)
    r = EtfTools(synthetic_market).compare_with_actual_etf("sxr8")
    assert r["ticker"] == "SXR8" and r["months"] >= 13
