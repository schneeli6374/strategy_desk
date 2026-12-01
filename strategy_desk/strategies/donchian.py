"""Template donchian: Breakout ueber Hoch/Tief der letzten n Bars (SPEC §4).

hi = donchian_high(n), lo = donchian_low(n) (letzte n Bars OHNE aktuelle Bar).
Zustand: +1 wenn close[t] > hi[t], -1 wenn close[t] < lo[t], sonst Zustand halten
(ffill, Start 0); 0 solange hi oder lo NaN ist (Warm-up: t < n).
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from .. import indicators
from .base import Template, latch

__all__ = ["TEMPLATE", "positions"]


def positions(bars: Any, params: Dict[str, Any]) -> np.ndarray:
    n = params["n"]
    hi = indicators.donchian_high(bars, n)
    lo = indicators.donchian_low(bars, n)
    close = bars.close
    valid = ~(np.isnan(hi) | np.isnan(lo))
    ev = np.full(len(close), np.nan)         # NaN = Zustand halten
    ev[valid & (close < lo)] = -1.0
    ev[valid & (close > hi)] = 1.0           # Vorrang Long (nur bei high < low denkbar)
    ev[~valid] = 0.0
    return latch(ev)


TEMPLATE = Template(
    name="donchian",
    axes={"n": (10, 15, 20, 30, 40, 55, 70, 90, 120, 150)},
    defaults={"n": 55},
    positions=positions,
    edge="Ausbrueche aus einer n-Bar-Spanne setzen sich oft fort, weil Stops, Liquidationen und "
         "Trendfolger in dieselbe Richtung nachziehen.",
    who_loses="Range-Haendler, die am Rand der Spanne gegen den Ausbruch verkaufen bzw. kaufen, und "
              "Shorts/Longs, deren Stops ausgeloest werden.",
    description="Long bei Schluss ueber dem Hoch, Short bei Schluss unter dem Tief der letzten n Bars "
                "(ohne aktuelle Bar), sonst Zustand halten; Warm-up flat bis n.",
)
