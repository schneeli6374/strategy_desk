---
title: Modul strategies tsmom
tags: [strategy_desk, code]
---

# Modul strategies tsmom

Datei: `strategy_desk/strategies/tsmom.py`

Template tsmom: Time-Series-Momentum (SPEC §4).

pos[t] = sign(close[t] - close[t-n]) fuer t >= n (gleich -> 0), 0 fuer t < n.

## Oeffentliche Namen

- `positions`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
