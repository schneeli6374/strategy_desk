---
title: Modul strategies base
tags: [strategy_desk, code]
---

# Modul strategies base

Datei: `strategy_desk/strategies/base.py`

Basis der Strategie-Templates (SPEC §4).

Ein Template beschreibt eine Strategie-Familie: Name, Parameter-Achsen
(Name -> aufsteigende Werteliste), Standardparameter, die rohe Positionsfunktion
und zwei kurze Texte (Edge: warum soll das funktionieren? Wer verliert: wer steht
auf der Gegenseite?).

Konventionen:

* Achsen: dict Name -> Tupel aufsteigender, endlicher Zahlen (int oder float, kein
  bool). Die Liste ist zugleich das Sweep-Gitter (``grid()``, immer rechteckig, C-Order
  wie ``engine.param_grid``) und der erlaubte Bereich [min, max] fuer einzelne
  Backtests. Eine Achse, deren Werte alle ganzzahlig (int) sind, ist eine int-Achse:
  dort sind nur ganzzahlige Werte erlaubt (20 und 20.0 gleichwertig, Ergebnis int).
  Sonst float-Achse (Ergebnis float, 3 -> 3.0).
* ``positions(bars, params)`` ist roh: bekommt bereits gepruefte, vollstaendige
  Parameter und liefert ein float64-Array der Laenge len(bars) mit Werten {-1, 0, +1}.
  Kausal: pos[t] haengt nur von Daten bis einschliesslich close[t] ab; Warm-up
  (Indikator NaN) -> 0.
* ``position_fn(bars, params)`` ist die oeffentliche, gepruefte Variante (Params
  pruefen und vervollstaendigen, Positionen berechnen, Positionen pruefen). Diese
  Funktion nutzen lab, engine.returns_matrix und sweep.

## Oeffentliche Namen

- `latch`
- `Template`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
