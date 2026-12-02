"""Strategie-Templates und ihre Registry (SPEC §4).

Registrierte Templates (Reihenfolge = ``names()``): ema_cross, donchian, rsi_revert,
zscore_revert, tsmom. Jedes Template liegt in einer eigenen Datei und wird hier beim
Import registriert.

API:
  REGISTRY            dict Name -> Template
  register(t)         Template registrieren (doppelter Name -> ValueError), gibt t zurueck
  get(name)           Template zum Namen (unbekannt -> ValueError mit allen Namen)
  names()             Liste der Namen in Registrierungsreihenfolge
  Template            siehe base.py (axes, defaults, grid(), check_params(), position_fn())

Neues Template ergaenzen (eine Datei, wenige Zeilen), z. B. strategies/sma_cross.py::

    import numpy as np

    from .. import indicators
    from .base import Template, latch

    def positions(bars, params):
        fast, slow = indicators.sma(bars, params["n"]), indicators.sma(bars, 4 * params["n"])
        ev = np.where(np.isnan(slow), 0.0, np.sign(fast - slow))   # 0 im Warm-up
        ev[(ev == 0.0) & ~np.isnan(slow)] = np.nan                  # Gleichheit: halten
        return latch(ev)

    TEMPLATE = Template(name="sma_cross", axes={"n": (5, 10, 20, 40)}, defaults={"n": 10},
                        positions=positions, edge="...", who_loses="...", description="...")

und unten in dieser Datei ``register(sma_cross.TEMPLATE)`` ergaenzen. Regeln:
Indikatoren nur ueber ``indicators`` (Cache), kausal (pos[t] nur aus Daten bis
close[t]), Warm-up -> 0, Ergebnis float64 in {-1, 0, +1} mit Laenge len(bars).
"""
from __future__ import annotations

from typing import Dict, List

from .base import Template, latch

__all__ = ["Template", "latch", "REGISTRY", "register", "get", "names"]

REGISTRY: Dict[str, Template] = {}


def register(t: Template) -> Template:
    """Registriert ein Template unter t.name; doppelter Name -> ValueError."""
    if not isinstance(t, Template):
        raise ValueError("register: Template erwartet, nicht %s" % type(t).__name__)
    if t.name in REGISTRY:
        raise ValueError("Template '%s' ist bereits registriert" % t.name)
    REGISTRY[t.name] = t
    return t


def names() -> List[str]:
    """Namen aller registrierten Templates (Registrierungsreihenfolge)."""
    return list(REGISTRY)


def get(name: str) -> Template:
    """Template zum Namen; unbekannt -> ValueError mit der Liste aller Namen."""
    t = REGISTRY.get(name) if isinstance(name, str) else None
    if t is None:
        raise ValueError("Template %s unbekannt. Verfuegbar: %s" % (
            ascii(name) if not isinstance(name, str) else "'%s'" % name, ", ".join(REGISTRY) or "keine"))
    return t


def _register_builtin() -> None:
    from . import donchian, ema_cross, rsi_revert, tsmom, zscore_revert

    for mod in (ema_cross, donchian, rsi_revert, zscore_revert, tsmom):
        register(mod.TEMPLATE)


_register_builtin()
