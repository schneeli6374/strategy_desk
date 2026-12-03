---
title: Modul strategies rsi_revert
tags: [strategy_desk, code]
---

# Modul strategies rsi_revert

Datei: `strategy_desk/strategies/rsi_revert.py`

Template rsi_revert: Mean-Reversion mit Wilder-RSI (SPEC §4).

r = rsi(n) (Wilder, indicators). Zwei getrennte Zustaende:
L[t] = 1 wenn r[t] < thr; 0 wenn r[t] >= 50; sonst L[t-1].
S[t] = 1 wenn r[t] > 100 - thr; 0 wenn r[t] <= 50; sonst S[t-1].
r NaN (Warm-up t < n) -> L = S = 0. pos = L - S. thr < 50, daher nie beide
Einstiegsbedingungen gleichzeitig.

## Oeffentliche Namen

- `positions`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
