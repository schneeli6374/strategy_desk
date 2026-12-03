---
title: Modul strategies __init__
tags: [strategy_desk, code]
---

# Modul strategies __init__

Datei: `strategy_desk/strategies/__init__.py`

Strategie-Templates und ihre Registry (SPEC §4).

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

## Oeffentliche Namen

- `register`
- `names`
- `get`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
