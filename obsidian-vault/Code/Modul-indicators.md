---
title: Modul indicators
tags: [strategy_desk, code]
---

# Modul indicators

Datei: `strategy_desk/indicators.py`

Kausale Indikatoren mit Cache je Bars-Objekt (SPEC §3).

Regeln (SPEC §3 "Alle Indikatoren kausal ... Indikator-Cache je Bars-Objekt"):

* Kausal: der Wert an Index t nutzt nur Daten bis einschliesslich Index t. Daraus folgt
  fuer jede Funktion f und jedes k: ``f(x[:k]) == f(x)[:k]`` (gleiche Werte, gleiche
  NaN-Positionen). Kein Lookahead, kein zentriertes Fenster, kein Rueckwaerts-Fuellen.
* Warm-up = NaN. Solange nicht genug Daten vorliegen, steht dort NaN - nie ein
  aufgefuellter oder erfundener Wert. Warm-up-Laengen (Anzahl fuehrender NaN bei
  endlicher Eingabe):

    ema_arr(x, span)           span - 1   (pandas ewm, adjust=False, min_periods=span)
    sma_arr(x, n)              n - 1      (rolling(n, min_periods=n).mean())
    rolling_std_arr(x, n, d)   n - 1      (Definition wie rolling(n, min_periods=n).std(ddof=d),
                                          numerisch stabil selbst gerechnet, siehe dort)
    rsi_arr(x, n)              n          (Wilder, erster Wert an Index n)
    donchian_high_arr(h, n)    n          (rolling max der letzten n Bars, shift(1))
    donchian_low_arr(l, n)     n          (rolling min der letzten n Bars, shift(1))

* Eingaben werden als np.float64 gelesen (1D). Ausgaben sind neue, beschreibbare
  np.float64-Arrays gleicher Laenge; die Eingabe wird nie veraendert.
* NaN-Politik: inf -> ValueError. NaN ist nur als fuehrender Block erlaubt (z. B. das
  Warm-up eines vorgelagerten Indikators, damit sich Indikatoren verketten lassen); der
  Indikator wird dann auf dem endlichen Rest berechnet und der fuehrende Block bleibt
  NaN. NaN nach dem ersten endlichen Wert -> ValueError (pandas wuerde sonst still
  fortschreiben, also Werte erfinden).
* Parameter (span, n) muessen ganzzahlig und >= 1 sein; 20 und 20.0 sind gleichwertig,
  2.5, 0, True, "20" usw. -> ValueError. ddof ganzzahlig >= 0 und kleiner als n.

Cache (je Bars-Objekt, in ``bars.cache``):

* Key = Tupel ``(name, *params)`` mit normalisierten int-Parametern:
  ``("ema", span)``, ``("sma", n)``, ``("rolling_std", n, ddof)``, ``("rsi", n)`` - alle
  auf close -, ``("donchian_high", n)`` auf high, ``("donchian_low", n)`` auf low.
  Diese Namen sind fuer dieses Modul reserviert; eigene Eintraege (Phase 3) ueber
  ``cached`` brauchen eigene Namen.
* Zurueckgegebene Arrays sind read-only (``flags.writeable = False``); der zweite Aufruf
  mit gleichen Parametern liefert dasselbe Objekt ohne Neuberechnung.
* Der Cache setzt voraus, dass ``bars.df`` nach dem Erzeugen nicht mehr veraendert
  wird (Bars gilt als unveraenderlich; neue Daten = neues Bars-Objekt).

## Oeffentliche Namen

- `ema_arr`
- `sma_arr`
- `rolling_std_arr`
- `rsi_arr`
- `donchian_high_arr`
- `donchian_low_arr`
- `cached`
- `ema`
- `sma`
- `rolling_std`
- `rsi`
- `donchian_high`
- `donchian_low`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
