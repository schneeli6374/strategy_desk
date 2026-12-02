"""Template rsi_revert: Mean-Reversion mit Wilder-RSI (SPEC §4).

r = rsi(n) (Wilder, indicators). Zwei getrennte Zustaende:
L[t] = 1 wenn r[t] < thr; 0 wenn r[t] >= 50; sonst L[t-1].
S[t] = 1 wenn r[t] > 100 - thr; 0 wenn r[t] <= 50; sonst S[t-1].
r NaN (Warm-up t < n) -> L = S = 0. pos = L - S. thr < 50, daher nie beide
Einstiegsbedingungen gleichzeitig.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from .. import indicators
from .base import Template, latch

__all__ = ["TEMPLATE", "positions"]


def positions(bars: Any, params: Dict[str, Any]) -> np.ndarray:
    thr = float(params["thr"])
    r = indicators.rsi(bars, params["n"])
    nan = np.isnan(r)
    ev_l = np.full(len(r), np.nan)           # NaN = Zustand halten
    ev_l[r >= 50.0] = 0.0
    ev_l[r < thr] = 1.0
    ev_l[nan] = 0.0
    ev_s = np.full(len(r), np.nan)
    ev_s[r <= 50.0] = 0.0
    ev_s[r > 100.0 - thr] = 1.0
    ev_s[nan] = 0.0
    return latch(ev_l) - latch(ev_s) + 0.0


TEMPLATE = Template(
    name="rsi_revert",
    axes={"n": (7, 10, 14, 20, 28), "thr": (15, 20, 25, 30, 35)},
    defaults={"n": 14, "thr": 30},
    positions=positions,
    edge="Kurzfristige Uebertreibungen (RSI extrem) bilden sich oft zurueck, weil Panik- und "
         "FOMO-Orders den Preis kurz vom fairen Wert wegdruecken.",
    who_loses="Haendler, die nach starken Bewegungen spaet und emotional hinterherkaufen bzw. in "
              "Panik verkaufen.",
    description="Long bei RSI < thr, Short bei RSI > 100 - thr, Ausstieg bei 50; zwei getrennte "
                "Zustaende, Position = long - short; Warm-up flat bis n.",
)
