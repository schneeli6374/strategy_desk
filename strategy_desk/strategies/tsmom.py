"""Template tsmom: Time-Series-Momentum (SPEC §4).

pos[t] = sign(close[t] - close[t-n]) fuer t >= n (gleich -> 0), 0 fuer t < n.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from .base import Template

__all__ = ["TEMPLATE", "positions"]


def positions(bars: Any, params: Dict[str, Any]) -> np.ndarray:
    n = int(params["n"])
    close = bars.close
    pos = np.zeros(len(close), dtype=np.float64)
    if len(close) > n:
        pos[n:] = np.sign(close[n:] - close[:-n])
    return pos + 0.0  # -0.0 -> +0.0


TEMPLATE = Template(
    name="tsmom",
    axes={"n": (5, 10, 20, 30, 50, 80, 120, 180, 250)},
    defaults={"n": 50},
    positions=positions,
    edge="Die Richtung der letzten n Bars setzt sich leicht fort (Unterreaktion auf Nachrichten, "
         "Kapitalfluesse folgen der Performance).",
    who_loses="Haendler, die zu frueh gegen eine laufende Bewegung wetten oder Gewinne zu frueh "
              "mitnehmen.",
    description="Long, wenn close ueber dem Schluss vor n Bars liegt, Short, wenn darunter, flat bei "
                "Gleichheit; Warm-up flat bis n.",
)
