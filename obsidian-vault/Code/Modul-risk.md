---
title: Modul risk
tags: [strategy_desk, code]
---

# Modul risk

Datei: `strategy_desk/risk.py`

Risikoschicht der Paper-Engine (SPEC 9 "Risiko-Regeln", Phase 7a).

Reine Funktionen ohne Seiteneffekte - einzige Ausnahme ist ``kill_active``,
das nur prueft, ob die Datei state/KILL existiert. Echtgeld-Handel ist nicht
Teil dieses Projekts (SPEC 0/9); alle Regeln gelten fuer Paper-Positionen.

Regeln (Standardwerte aus ``config.PaperConfig``):

* Positionsgroesse = min(Anteil Kapital je Trade, Max. Risiko je Trade /
  Worst-Case-Bewegung) der aktuellen Portfolio-Equity, also standardmaessig
  min(10 %, 1 % / 5 % = 20 %) = 10 %. Equity <= 0 -> Groesse 0.
* Max. Tagesverlust: faellt die Portfolio-Equity auf oder unter
  start_equity * (1 - max_daily_loss), wird der Tag gesperrt (Grenzfall
  "genau gleich" sperrt, Vergleich mit <=). Die Sperre gilt bis zum ersten
  Bar-Close mit einem neuen UTC-Datum, also bis 00:00 UTC des Folgetags.
* Max. offene Positionen ueber alle Strategien: Einstieg nur, wenn
  offene Positionen < max_open_positions.
* Kill-Switch: existiert state/KILL, wird nichts gebucht.

Zeitzonen-Entscheidung: alle Tagesgrenzen sind strikt UTC. Zeitpunkte mit
Zeitzone werden nach UTC umgerechnet; Zeitpunkte OHNE Zeitzone (naive
datetime) gelten als UTC - wie im restlichen Projekt (data.py: "ohne
Zeitzone gilt UTC"). Es wird nie die lokale Zeitzone des Rechners benutzt.

## Oeffentliche Namen

- `position_notional`
- `can_open`
- `check_limits_text`
- `kill_path`
- `kill_active`
- `utc_date`
- `DayState`
- `day_step`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
