---
title: Modul engine
tags: [strategy_desk, code]
---

# Modul engine

Datei: `strategy_desk/engine.py`

Deterministische Engine (SPEC §3): Per-Bar-Returns mit Fee, Slippage und Funding,
Parametergitter und Returns-Matrix R[param_kombi, bar].

Exakte Definitionen (n = Anzahl Bars, pos = Positionsreihe aus {-1, 0, +1}):

- Zeitkonvention / kein Lookahead: pos[t] wird am Close von Bar t entschieden (kennt nur
  Daten bis einschliesslich close[t]), am Close von t ausgefuehrt und von close[t] bis
  close[t+1] gehalten. r[t] haengt daher nur von close[t], close[t+1] und pos[t-1], pos[t] ab.
- Log-Return:  lr[t] = ln(close[t+1] / close[t]) fuer t = 0..n-2, lr[n-1] = 0 (kein Folgebar;
  die am Ende gehaltene Position verdient in der letzten Bar nichts mehr).
- Brutto:      gross[t] = pos[t] * lr[t]
- Umsatz:      turn[t] = |pos[t] - pos[t-1]| mit pos[-1] := 0 (Einstieg in Bar 0 = 1 Seite,
  Flip +1 -> -1 = 2 Seiten).
- Kosten:      cost[t] = turn[t] * cost_per_side (Fee + Slippage je Seite). Lineare Naeherung
  in Log-Einheiten: exakt waere ln(1 - c) je Seite, fuer c im bp-Bereich ist der Unterschied
  vernachlaessigbar (c = 6.5 bp: Abweichung ca. c^2/2 = 2e-7 je Seite). Eine am Ende offene
  Position wird NICHT kuenstlich geschlossen (keine Schlusskosten).
- Funding:     fund[t] = pos[t] * f * hold[t], f = engine_cfg.funding_per_bar(tf) (skaliert
  mit der Bar-Laenge), hold[t] = 1 fuer t < n-1, hold[n-1] = 0. Signierte Drift: Long zahlt
  (r sinkt), Short erhaelt (r steigt), flat 0.
- Netto:       r[t] = gross[t] - cost[t] - fund[t]  (in genau dieser Reihenfolge gerechnet).
  -0.0 wird zu +0.0 normalisiert (rein kosmetisch, z. B. fuer Ausgaben).
- Buchhaltung: konstante Long-Position ohne Kosten/Funding -> sum(r) = ln(close[-1]/close[0]).

Alles ist elementweise vektorisiert; pos darf 1D (n,) oder 2D (K, n) sein. Eine Zeile der
2D-Rechnung ist bitgleich zur 1D-Rechnung derselben Positionen (nur elementweise
IEEE-Operationen, keine Reduktionen). Metriken: siehe metrics.py (hier re-exportiert).

## Oeffentliche Namen

- `validate_positions`
- `log_returns`
- `turnover`
- `unit_returns`
- `unit_returns_bars`
- `param_grid`
- `returns_matrix`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
