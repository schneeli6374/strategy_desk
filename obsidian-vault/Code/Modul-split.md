---
title: Modul split
tags: [strategy_desk, code]
---

# Modul split

Datei: `strategy_desk/split.py`

Datenaufteilung Entwicklungsfenster / Walk-forward-Bereich (SPEC §6).

Regel: Das erste Trainingsfenster (train_days, Standard 1460 Tage = 4 Jahre) ist das
Entwicklungsfenster fuer Gate 1 und Gate 2. Alles danach ist Walk-forward-Bereich
(Gate 3 + 4, Phase 4b) und muss mindestens wf_min_days Tage (Standard 365) umfassen,
sonst insufficient_data. Gate 1 + 2 laufen NIE auf dem Walk-forward-Bereich, und Ideen
werden nie anhand von Out-of-sample-Daten gegeneinander ausgewaehlt.

Exakte Definition (n = Anzahl Bars, times = Bar-Oeffnungszeiten, aufsteigend):

- t0 = times[0]; D = erster Index mit times[D] >= t0 + train_days Tage
  (np.searchsorted, side="left"). Entwicklungsfenster = Bars [0, D), Walk-forward = [D, n).
- Abbruch mit InsufficientData (Unterklasse von net.DataError, Meldung beginnt mit
  "insufficient_data:"), wenn
    * keine Bars vorhanden sind,
    * die Daten kuerzer als train_days sind (kein Index mit times >= t0 + train_days,
      also D == n: kein einziger Walk-forward-Bar),
    * das Entwicklungsfenster weniger als 2 Bars hat (kein Return berechenbar),
    * die Walk-forward-Spanne (wf_end_time - wf_start_time + 1 Bar) kuerzer als
      wf_min_days Tage ist.
- Tage-Angaben (dev_days, wf_days) = (letzte Bar-Zeit - erste Bar-Zeit + 1 Bar-Laenge)
  in Tagen, also die von den Bars ueberdeckte Zeit (Luecken im Index zaehlen mit).

dev_bars() baut aus dem Split ein NEUES Bars-Objekt nur aus df.iloc[:D] (tiefe Kopie,
eigener leerer Indikator-Cache). Gate 1 + 2 bekommen ausschliesslich dieses Objekt: der
Walk-forward-Bereich ist damit technisch unsichtbar (auch close[D] wird nicht gelesen;
der letzte Per-Bar-Return im Entwicklungsfenster ist nach Engine-Konvention lr[n-1] = 0).
Die Walk-forward-Bars selbst (wf_bars) kommen erst in Phase 4b.

## Oeffentliche Namen

- `InsufficientData`
- `Split`
- `split_dev_wf`
- `dev_bars`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
