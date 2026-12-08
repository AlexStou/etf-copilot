import numpy as np
import pandas as pd
import pytest

from etf_copilot.analytics import currency, dca, risk


def series(values, start="2010-01-01"):
    return pd.Series(
        values, index=pd.date_range(start, periods=len(values), freq="MS"), dtype=float
    )


# ------------------------------------------------------------------ risk


def test_cagr_doubling_in_about_ten_years():
    s = pd.Series([100.0, 200.0], index=pd.to_datetime(["2010-01-01", "2020-01-01"]))
    assert risk.cagr(s) == pytest.approx(2 ** (1 / 10) - 1, rel=1e-3)


def test_max_drawdown_dates_and_recovery():
    s = series([100, 120, 90, 60, 80, 121, 130])
    dd = risk.max_drawdown(s)
    assert dd["max_drawdown"] == pytest.approx(-0.5)
    assert dd["peak_date"] == "2010-02-01"
    assert dd["trough_date"] == "2010-04-01"
    assert dd["recovery_date"] == "2010-06-01"
    assert dd["months_trough_to_recovery"] == 2


def test_max_drawdown_not_recovered():
    dd = risk.max_drawdown(series([100, 50, 60]))
    assert dd["recovery_date"] is None and dd["months_trough_to_recovery"] is None


def test_volatility_zero_for_constant_growth():
    s = series(100 * 1.01 ** np.arange(24))
    assert risk.annualized_volatility(s) == pytest.approx(0.0, abs=1e-12)


def test_rejects_non_positive_values():
    with pytest.raises(ValueError):
        risk.cagr(series([100, 0, 50]))


# ------------------------------------------------------------------ DCA


def test_dca_flat_price_returns_money_minus_fees():
    r = dca.dca_backtest(series([50.0] * 12), monthly_amount=100, purchase_fee_fixed=1)
    assert r.total_invested == pytest.approx(1200)
    assert r.total_fees == pytest.approx(12)
    assert r.final_value == pytest.approx(1188)


def test_dca_irr_matches_constant_growth():
    monthly = 0.01
    r = dca.dca_backtest(series(100 * (1 + monthly) ** np.arange(60)), monthly_amount=100)
    assert r.annualized_return == pytest.approx((1 + monthly) ** 12 - 1, rel=1e-4)


@pytest.mark.filterwarnings("error")  # any numpy overflow warning fails the test
def test_dca_irr_long_plan_is_stable():
    monthly = 0.006
    r = dca.dca_backtest(series(100 * (1 + monthly) ** np.arange(300)), monthly_amount=100)
    assert r.annualized_return == pytest.approx((1 + monthly) ** 12 - 1, rel=1e-4)


@pytest.mark.filterwarnings("error")
def test_dca_irr_heavy_loss():
    r = dca.dca_backtest(series(np.linspace(100, 5, 240)), monthly_amount=100)
    assert -1 < r.annualized_return < 0


def test_dca_worst_moment_and_drawdown():
    r = dca.dca_backtest(series([100, 50, 100, 150]), monthly_amount=100)
    # After month 2: 1 + 2 units = 3 units * 50 = 150 value vs 200 invested.
    assert r.worst_moment_date == "2010-02-01"
    assert r.worst_moment_gap == pytest.approx(-50)
    assert r.worst_moment_gap_pct == pytest.approx(-0.25)
    # The portfolio value rose from 100 to 150 thanks to the new deposit, but the market
    # itself fell 50%: that is the drawdown we report.
    assert r.market_max_drawdown == pytest.approx(-0.5)


def test_dca_rejects_bad_inputs():
    with pytest.raises(ValueError):
        dca.dca_backtest(series([1.0, 2.0]), monthly_amount=0)
    with pytest.raises(ValueError):
        dca.dca_backtest(series([1.0, 2.0]), monthly_amount=10, purchase_fee_fixed=10)


def test_rolling_outcomes_window_count_and_order():
    s = series(100 * 1.005 ** np.arange(36))
    out = dca.rolling_dca_outcomes(s, monthly_amount=100, years=2)
    assert out["number_of_windows"] == 36 - 24 + 1
    assert out["final_value_worst"] <= out["final_value_median"] <= out["final_value_best"]
    assert out["share_of_windows_with_loss"] == 0.0


# ------------------------------------------------------------------ currency


def test_currency_effect_decomposition():
    usd = series([100, 110])
    fx = series([0.90, 0.81])  # dollar weakens 10%
    eur = usd * fx
    out = currency.currency_effect(usd, eur, fx)
    assert out["return_in_usd"] == pytest.approx(0.10)
    assert out["currency_change"] == pytest.approx(-0.10)
    assert out["return_in_eur"] == pytest.approx(1.10 * 0.90 - 1)
    assert out["currency_helped"] is False


def test_rolling_outcomes_report_result_vs_invested():
    s = series(100 * 1.01 ** np.arange(36))
    out = dca.rolling_dca_outcomes(s, monthly_amount=100, years=2)
    assert out["vs_invested_median"] == pytest.approx(out["final_value_median"] / 2400 - 1)
    assert out["vs_invested_worst"] <= out["vs_invested_median"] <= out["vs_invested_best"]
