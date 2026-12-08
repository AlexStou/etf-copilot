"""How much of a euro investor's return came from the US market, and how much from EUR/USD."""

from __future__ import annotations

import pandas as pd


def currency_effect(usd_series: pd.Series, eur_series: pd.Series, eur_per_usd: pd.Series) -> dict:
    """Split the euro return into market return (in USD) and currency return.

    (1 + return_eur) = (1 + return_usd) * (1 + fx_change), where fx_change is the change in
    EUR per USD. A positive fx_change means the dollar got stronger, which helps a euro investor.
    """
    usd, eur, fx = usd_series.dropna(), eur_series.dropna(), eur_per_usd.dropna()
    if min(len(usd), len(eur), len(fx)) < 2:
        raise ValueError("Need at least two observations in each series")

    r_usd = usd.iloc[-1] / usd.iloc[0] - 1.0
    r_eur = eur.iloc[-1] / eur.iloc[0] - 1.0
    r_fx = fx.iloc[-1] / fx.iloc[0] - 1.0
    return {
        "start": usd.index[0].date().isoformat(),
        "end": usd.index[-1].date().isoformat(),
        "return_in_usd": float(r_usd),
        "return_in_eur": float(r_eur),
        "eur_per_usd_start": float(fx.iloc[0]),
        "eur_per_usd_end": float(fx.iloc[-1]),
        "currency_change": float(r_fx),
        "currency_helped": bool(r_fx > 0),
        # Difference in percentage points between the euro and the dollar result.
        "currency_impact_pct_points": float(r_eur - r_usd),
    }
