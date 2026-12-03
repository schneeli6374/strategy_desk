---
title: Modul metrics
tags: [strategy_desk, code]
---

# Modul metrics

Datei: `strategy_desk/metrics.py`

Metriken auf Per-Bar-Returns (SPEC §3) - reine numpy-Funktionen.

Konventionen (gelten fuer alle Funktionen dieses Moduls):

- Eingabe r: Per-Bar-Returns, normalerweise die Netto-Log-Returns der Engine
  (engine.unit_returns / engine.returns_matrix). Erlaubt sind 1D (n,) oder 2D (K, n);
  gerechnet wird immer entlang der LETZTEN Achse (eine Zeile = eine Parameterkombination).
  1D -> Python-float, 2D -> np.ndarray (K,) float64.
  Der Lab-Backtest (lab.py) nutzt profit_factor/sharpe auch auf einfachen Equity-Returns;
  die Formeln sind dieselben, nur die Eingabe ist eine andere Return-Art.
- Alle Werte muessen endlich sein: NaN/inf in r -> ValueError (nie stillschweigend mit
  kaputten Zahlen weiterrechnen). Leere Reihen (n = 0) sind erlaubt und liefern 0.0.
- Bitgleichheit 1D/2D: jede Zeile eines 2D-Arrays liefert exakt (bitgleich) dasselbe
  Ergebnis wie dieselbe Zeile als 1D-Array. Dazu werden 1D-Eingaben intern als (1, n)
  gerechnet, und ALLE Summen laufen ueber _rowsum, eine deterministische paarweise
  Baumsumme aus elementweisen Additionen. Deren Ergebnis haengt nicht von K, vom
  Speicherlayout (C/Fortran, Slices R[:, a:b]) oder von numpys interner Summations-
  reihenfolge ab; die Rundungsfehler wachsen wie bei paarweiser Summation nur mit log2(n).
  Kumulierte Summen (np.cumsum) sind per Definition sequentiell und damit ebenfalls
  layout-unabhaengig; Minimum/Maximum sind exakt.
- Keine RuntimeWarnings: Divisionen laufen ueber np.divide(where=...), moegliche
  Ueberlaeufe bei absurden Eingaben sind gezielt unterdrueckt (Ergebnis dann inf bzw.
  gedeckelt).
- Positionsreihen (count_trades, perf_stats): nur Werte aus {-1, 0, +1}; NaN oder andere
  Werte -> ValueError (Warm-up als 0 kodieren, nicht als NaN).

## Oeffentliche Namen

- `profit_factor`
- `sharpe`
- `total_log_return`
- `total_return`
- `max_drawdown`
- `mean_std`
- `metric_vector`
- `metric`
- `count_trades`
- `p_value`
- `perf_stats`
- `format_p`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
