"""Bonds, cash, mixed portfolios and goal planning."""

import json

import numpy as np
import pandas as pd
import pytest

from etf_copilot.agent.tools import EtfTools
from etf_copilot.analytics import dca, portfolio
from etf_copilot.data.sources import DataSourceError, parse_ecb_rate
from etf_copilot.data.transform import (
    bond_price,
    bond_total_return_index,
    cash_index,
    monthly_average_rate,
)

# --------------------------------------------------------------------------- data


def test_parse_ecb_rate_converts_percent_and_months():
    csv = "KEY,TIME_PERIOD,OBS_VALUE\nX,1999-01,3.95\nX,1999-02,4.05\nX,1999-03,\n"
    df = parse_ecb_rate(csv, "test")
    assert list(df["date"]) == [pd.Timestamp("1999-01-01"), pd.Timestamp("1999-02-01")]
    assert df["rate"].tolist() == pytest.approx([0.0395, 0.0405])


def test_parse_ecb_rate_rejects_wrong_units():
    with pytest.raises(DataSourceError):
        parse_ecb_rate("TIME_PERIOD,OBS_VALUE\n1999-01,395\n", "test")  # basis points?


def test_bond_price_basics():
    assert bond_price(0.03, 8, 0.03) == pytest.approx(1.0)  # at par when coupon = yield
    assert bond_price(0.03, 8, 0.04) < 1.0 < bond_price(0.03, 8, 0.02)
    assert bond_price(0.0, 8, -0.005) > 1.0  # negative yields: price above par
    assert bond_price(0.01, 5, 0.0) == pytest.approx(1.05)


def test_bond_index_rises_when_yields_fall_and_falls_when_they_rise():
    idx = pd.date_range("2020-01-01", periods=13, freq="MS")
    flat = bond_total_return_index(pd.Series(0.03, index=idx), annual_fee=0)
    assert flat.iloc[-1] / flat.iloc[0] - 1 == pytest.approx(0.03, abs=0.002)  # earns the coupon
    jump = pd.Series([0.01] * 6 + [0.03] * 7, index=idx)
    ret = bond_total_return_index(jump, annual_fee=0).pct_change()
    assert ret.iloc[6] == pytest.approx(-0.14, abs=0.03)  # ~duration 7.5 x 2% rise


def test_cash_index_follows_the_rate_including_negative_rates():
    idx = pd.date_range("2016-01-01", periods=13, freq="MS")
    neg = cash_index(pd.Series(-0.004, index=idx), annual_fee=0.001)
    assert neg.iloc[-1] / neg.iloc[0] - 1 == pytest.approx(-0.005, abs=1e-4)


def test_daily_rate_changes_become_monthly_averages():
    daily = pd.DataFrame(
        {"date": pd.to_datetime(["2022-07-27", "2022-09-14"]), "rate": [0.0, 0.0075]}
    )
    m = monthly_average_rate(daily)
    assert m.loc["2022-08-01"] == pytest.approx(0.0)
    assert m.loc["2022-09-01"] == pytest.approx(0.0075 * 17 / 30)  # from the 14th on
    later = monthly_average_rate(daily, until=pd.Timestamp("2022-12-01"))
    assert later.loc["2022-12-01"] == pytest.approx(0.0075)  # still in force months later


# --------------------------------------------------------------------------- portfolios


def test_weights_must_add_up_to_100():
    assert portfolio.weights_from_percent(80, 20, 0) == {"stocks": 0.8, "bonds": 0.2, "cash": 0}
    with pytest.raises(ValueError):
        portfolio.weights_from_percent(80, 30, 0)


def test_100_percent_stocks_mix_equals_the_stock_series(mixed_market):
    prices = mixed_market.asset_prices()
    idx = portfolio.portfolio_index(prices, portfolio.weights_from_percent(100), "monthly")
    stocks = prices["stocks"] / prices["stocks"].iloc[0] * 100
    np.testing.assert_allclose(idx.to_numpy(), stocks.to_numpy())


def test_rebalancing_rules():
    idx = pd.date_range("2020-01-01", periods=13, freq="MS")
    prices = pd.DataFrame(
        {"stocks": np.linspace(100, 200, 13), "bonds": 100.0, "cash": 100.0}, index=idx
    )
    w = portfolio.weights_from_percent(50, 50, 0)
    never = portfolio.portfolio_index(prices, w, "never")
    assert never.iloc[-1] == pytest.approx(150.0)  # 50 doubled + 50 flat
    monthly = portfolio.portfolio_index(prices, w, "monthly")
    expected = 100 * np.prod(1 + 0.5 * prices["stocks"].pct_change().dropna())
    assert monthly.iloc[-1] == pytest.approx(expected)
    assert monthly.iloc[-1] < never.iloc[-1]  # selling winners every month costs in a rally


def test_bonds_make_the_drop_smaller(mixed_market):
    prices = mixed_market.asset_prices()
    rows = portfolio.compare_mixes(
        prices,
        {
            "all stocks": portfolio.weights_from_percent(100),
            "60/40": portfolio.weights_from_percent(60, 40),
        },
        years=5,
        monthly_amount=100,
    )
    assert rows[1]["max_drawdown"] > rows[0]["max_drawdown"]  # less negative
    assert rows[1]["annualized_volatility"] < rows[0]["annualized_volatility"]


# --------------------------------------------------------------------------- goals


def test_goal_analysis_matches_a_month_by_month_simulation(synthetic_market):
    s = synthetic_market.series("etf_estimate", "EUR")
    out = portfolio.goal_analysis(s, years=5, goal_eur=7000, monthly_amount=100)
    finals = [dca.dca_backtest(s.iloc[i : i + 60], 100).final_value for i in range(len(s) - 59)]
    assert out["number_of_periods"] == len(finals)
    assert out["final_value_worst"] == pytest.approx(min(finals))
    assert out["share_of_periods_reaching_goal"] == pytest.approx(np.mean(np.array(finals) >= 7000))


def test_required_monthly_amounts_are_consistent(synthetic_market):
    s = synthetic_market.series("etf_estimate", "EUR")
    out = portfolio.goal_analysis(s, years=5, goal_eur=10000)
    half = out["monthly_needed_in_half_of_periods"]
    assert (
        half <= out["monthly_needed_in_90pct_of_periods"] <= out["monthly_needed_in_every_period"]
    )
    # Using the "every period" amount reaches the goal in every period.
    check = portfolio.goal_analysis(
        s, 5, 10000, monthly_amount=out["monthly_needed_in_every_period"] + 0.01
    )
    assert check["share_of_periods_reaching_goal"] == 1.0
    assert out["monthly_needed_without_growth"] == pytest.approx(10000 / 60)


def test_a_large_starting_amount_needs_no_monthly_savings(synthetic_market):
    s = synthetic_market.series("etf_estimate", "EUR")
    out = portfolio.goal_analysis(s, 5, 1000, initial_amount=5000)
    assert out["monthly_needed_in_every_period"] == 0.0


# --------------------------------------------------------------------------- tools


def test_planner_tools_return_percentages(mixed_market):
    tools = EtfTools(mixed_market)
    cmp = json.loads(
        tools.call(
            "portfolio_compare",
            {
                "portfolios": [
                    {"stocks_pct": 100},
                    {"name": "70/30", "stocks_pct": 70, "bonds_pct": 30},
                ],
                "monthly_amount_eur": 200,
                "years": 5,
            },
        )
    )
    assert [p["name"] for p in cmp["portfolios"]] == ["Portfolio 1", "70/30"]
    assert "max_drawdown_percent" in cmp["portfolios"][0]
    goal = json.loads(
        tools.call(
            "goal_planner",
            {
                "goal_eur": 15000,
                "years": 5,
                "monthly_amount_eur": 200,
                "stocks_pct": 80,
                "cash_pct": 20,
            },
        )
    )
    assert 0 <= goal["share_of_periods_reaching_goal_percent"] <= 100
    assert goal["mix_percent"] == {"stocks": 80.0, "cash": 20.0}


def test_planner_without_bond_data_explains_instead_of_crashing(synthetic_market):
    tools = EtfTools(synthetic_market)
    stocks_only = json.loads(tools.call("goal_planner", {"goal_eur": 10000, "years": 5}))
    assert "error" not in stocks_only
    mixed = json.loads(
        tools.call(
            "goal_planner", {"goal_eur": 10000, "years": 5, "stocks_pct": 60, "bonds_pct": 40}
        )
    )
    assert "ingest" in mixed["error"]


def test_coverage_lists_assets_when_loaded(mixed_market):
    cov = EtfTools(mixed_market).get_data_coverage()
    assert set(cov["mixed_portfolios"]["assets"]) == {"stocks", "bonds", "cash"}


def test_web_charts_for_planner_results(mixed_market):
    from chat.charts import _goal_chart, _mix_chart

    tools = EtfTools(mixed_market)
    cmp = json.loads(
        tools.call(
            "portfolio_compare",
            {
                "portfolios": [{"stocks_pct": 100}, {"stocks_pct": 60, "bonds_pct": 40}],
                "monthly_amount_eur": 100,
                "years": 5,
            },
        )
    )
    chart = _mix_chart(cmp)
    assert len(chart["datasets"]) == 3 and len(chart["labels"]) == 2
    goal = json.loads(
        tools.call("goal_planner", {"goal_eur": 8000, "years": 5, "monthly_amount_eur": 100})
    )
    gchart = _goal_chart(goal)
    assert gchart["reference"] == 8000 and gchart["referenceLabel"] == "Goal (€)"
    no_amount = json.loads(tools.call("goal_planner", {"goal_eur": 8000, "years": 5}))
    assert _goal_chart(no_amount) is None
