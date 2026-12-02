"""Template ema_cross: Long/Short-Flip bei EMA-Kreuzung (SPEC §4).

Parameter: fast (EMA-Span der schnellen Linie), mult (slow = fast * mult).
slow = int(floor(fast * mult + 0.5)) (kaufmaennisch gerundet), muss > fast sein.
ef = EMA(fast), es = EMA(slow) auf close (indicators, Cache).
pos[t] = +1 wenn ef[t] > es[t], -1 wenn ef[t] < es[t], bei Gleichheit pos[t-1]
(Start 0); 0 solange es[t] NaN ist (Warm-up: t < slow - 1).
"""
from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np

from .. import indicators
from .base import Template, latch

__all__ = ["TEMPLATE", "slow_span", "positions"]


def slow_span(fast: int, mult: float) -> int:
    """slow = int(floor(fast * mult + 0.5)); slow <= fast -> ValueError."""
    slow = int(math.floor(fast * mult + 0.5))
    if slow <= fast:
        raise ValueError("ema_cross: slow = fast * mult (gerundet) = %d muss groesser als fast = %d sein"
                         % (slow, fast))
    return slow


def positions(bars: Any, params: Dict[str, Any]) -> np.ndarray:
    fast = params["fast"]
    slow = slow_span(fast, params["mult"])
    ef = indicators.ema(bars, fast)
    es = indicators.ema(bars, slow)
    valid = ~(np.isnan(ef) | np.isnan(es))
    ev = np.full(len(ef), np.nan)            # NaN = Zustand halten (Gleichheit)
    ev[valid & (ef > es)] = 1.0
    ev[valid & (ef < es)] = -1.0
    ev[~valid] = 0.0                         # Warm-up: flat, Zustand zurueckgesetzt
    return latch(ev)


TEMPLATE = Template(
    name="ema_cross",
    axes={"fast": (5, 8, 10, 13, 15, 20, 25, 30, 40, 50), "mult": (1.5, 2.0, 2.5, 3.0, 4.0, 5.0)},
    defaults={"fast": 20, "mult": 2.5},
    positions=positions,
    edge="Trends halten laenger an als zufaellig erwartet (Herdenverhalten, langsame "
         "Informationsverarbeitung).",
    who_loses="Spaete Gegentrend-Haendler und Mean-Reversion-Positionen, die gegen den Trend nachkaufen.",
    description="Long/Short-Flip bei Kreuzung von EMA(fast) und EMA(slow), slow = fast * mult kaufmaennisch gerundet; "
                "Warm-up flat bis slow - 1.",
)
