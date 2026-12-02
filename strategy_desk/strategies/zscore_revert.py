"""Template zscore_revert: Mean-Reversion mit z-Score (SPEC §4).

zs = (close - sma(n)) / rolling_std(n) (ddof 1, indicators). std == 0 oder NaN ->
zs NaN (kein Signal, Zustand 0).
L[t] = 1 wenn zs[t] < -z; 0 wenn zs[t] >= 0; sonst L[t-1].
S[t] = 1 wenn zs[t] > z; 0 wenn zs[t] <= 0; sonst S[t-1].
zs NaN -> L = S = 0 (Warm-up t < n - 1 und jede Bar mit std == 0). pos = L - S.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from .. import indicators
from .base import Template, latch

__all__ = ["TEMPLATE", "zscore", "positions"]


def zscore(bars: Any, n: int) -> np.ndarray:
    """(close - SMA(n)) / Std(n), std == 0 -> NaN; gecacht unter ("zscore_revert.zs", n)."""
    n = int(n)

    def compute() -> np.ndarray:
        m = indicators.sma(bars, n)
        sd = indicators.rolling_std(bars, n)
        ok = sd > 0.0                        # NaN > 0 ist False
        zs = np.full(len(sd), np.nan)
        np.divide(bars.close - m, sd, out=zs, where=ok)
        return zs

    return indicators.cached(bars, ("zscore_revert.zs", n), compute)


def positions(bars: Any, params: Dict[str, Any]) -> np.ndarray:
    z = float(params["z"])
    zs = zscore(bars, params["n"])
    nan = np.isnan(zs)
    ev_l = np.full(len(zs), np.nan)          # NaN = Zustand halten
    ev_l[zs >= 0.0] = 0.0
    ev_l[zs < -z] = 1.0
    ev_l[nan] = 0.0
    ev_s = np.full(len(zs), np.nan)
    ev_s[zs <= 0.0] = 0.0
    ev_s[zs > z] = 1.0
    ev_s[nan] = 0.0
    return latch(ev_l) - latch(ev_s) + 0.0


TEMPLATE = Template(
    name="zscore_revert",
    # Bekannte Grenze: mit ddof=1 gilt |z| <= (n-1)/sqrt(n); fuer n=10 ist z=3.0 unerreichbar
    # (Zelle n=10/z=3.0 handelt nie, PF 0). Achsen bleiben laut Vertrag/SPEC-Phasenplan.
    axes={"n": (10, 20, 30, 50, 80, 120), "z": (1.0, 1.5, 2.0, 2.5, 3.0)},
    defaults={"n": 20, "z": 2.0},
    positions=positions,
    edge="Grosse Abweichungen vom gleitenden Mittel (mehrere Standardabweichungen) sind oft "
         "Liquiditaetsstoesse, die sich wieder zum Mittel zurueckbilden.",
    who_loses="Ungeduldige Haendler, die mit grossen Market-Orders Liquiditaet nehmen und den Preis "
              "kurzfristig ueberdehnen.",
    description="Long bei z-Score < -z, Short bei z-Score > z, Ausstieg beim Mittel (z-Score 0); "
                "Warm-up flat bis n - 1.",
)
