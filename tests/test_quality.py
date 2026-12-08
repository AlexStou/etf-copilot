import numpy as np
import pandas as pd

from etf_copilot.data.quality import clean_daily_prices


def frame(prices, start="2010-05-03"):
    return pd.DataFrame({"date": pd.bdate_range(start, periods=len(prices)), "close": prices})


def test_clean_data_is_untouched():
    df = frame(100 * 1.001 ** np.arange(300))
    r = clean_daily_prices(df)
    assert r.rows_removed == 0 and len(r.data) == 300


def test_history_before_implausible_jump_is_removed():
    prices = np.concatenate([np.full(5, 97.0) + np.arange(5), 73 * 1.001 ** np.arange(100)])
    r = clean_daily_prices(frame(prices))
    assert r.rows_removed == 5
    assert r.data["close"].iloc[0] == 73.0
    assert "one-day move" in r.reason


def test_leading_frozen_prices_are_removed():
    frozen = np.full(60, 92.67)
    frozen[::5] += 0.1  # a few small changes, still mostly frozen
    live = 92 * 1.001 ** np.arange(200)
    r = clean_daily_prices(frame(np.concatenate([frozen, live])))
    assert 40 <= r.rows_removed <= 60
    assert "frozen" in r.reason


def test_real_crash_day_is_kept():
    prices = 100 * 1.001 ** np.arange(200)
    prices[100:] *= 0.88  # a -12% day, like March 2020
    assert clean_daily_prices(frame(prices)).rows_removed == 0
