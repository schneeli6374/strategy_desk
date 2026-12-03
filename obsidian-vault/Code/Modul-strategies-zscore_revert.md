---
title: Modul strategies zscore_revert
tags: [strategy_desk, code]
---

# Modul strategies zscore_revert

Datei: `strategy_desk/strategies/zscore_revert.py`

Template zscore_revert: Mean-Reversion mit z-Score (SPEC §4).

zs = (close - sma(n)) / rolling_std(n) (ddof 1, indicators). std == 0 oder NaN ->
zs NaN (kein Signal, Zustand 0).
L[t] = 1 wenn zs[t] < -z; 0 wenn zs[t] >= 0; sonst L[t-1].
S[t] = 1 wenn zs[t] > z; 0 wenn zs[t] <= 0; sonst S[t-1].
zs NaN -> L = S = 0 (Warm-up t < n - 1 und jede Bar mit std == 0). pos = L - S.

## Oeffentliche Namen

- `zscore`
- `positions`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
