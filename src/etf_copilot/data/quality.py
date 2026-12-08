"""Data-quality checks for daily ETF prices from free sources.

Free price feeds sometimes contain bad history. Example found in practice: Yahoo's SXR8.DE
data before November 2010 repeats the same price on most days and then "falls" 25% in one day
to the correct level. A broad index fund cannot move that much in a day (the worst day of the
2020 crash was about -12%), so such a jump marks a data break, not a market move.

Strategy: keep only the clean, most recent part of the history and report what was removed.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

MAX_PLAUSIBLE_DAILY_MOVE = 0.15  # broad equity index fund
STALE_WINDOW_DAYS = 20
MAX_STALE_SHARE = 0.5  # more than half the days unchanged = frozen feed


@dataclass
class CleanResult:
    data: pd.DataFrame
    rows_removed: int
    removed_until: str | None  # last date of the removed segment
    reason: str | None


def clean_daily_prices(daily: pd.DataFrame) -> CleanResult:
    """Drop the history before the last implausible jump, then any leading frozen stretch."""
    df = daily.sort_values("date").reset_index(drop=True)
    start = 0
    reasons = []

    moves = df["close"].pct_change().abs()
    jumps = moves.index[moves > MAX_PLAUSIBLE_DAILY_MOVE]
    if len(jumps):
        start = int(jumps[-1])
        reasons.append(
            f"one-day move of {moves.iloc[start]:.0%} on {df['date'].iloc[start].date()}"
        )

    unchanged = (df["close"].diff() == 0).astype(float)
    # Share of unchanged days in the window starting at each day.
    stale_share = unchanged[::-1].rolling(STALE_WINDOW_DAYS, min_periods=1).mean()[::-1]
    while start < len(df) - STALE_WINDOW_DAYS and stale_share.iloc[start] > MAX_STALE_SHARE:
        start += 1
        if not reasons or "frozen" not in reasons[-1]:
            reasons.append("frozen prices (same value repeated on most days)")

    if start == 0:
        return CleanResult(df, 0, None, None)
    return CleanResult(
        data=df.iloc[start:].reset_index(drop=True),
        rows_removed=start,
        removed_until=df["date"].iloc[start - 1].date().isoformat(),
        reason="; ".join(reasons),
    )
