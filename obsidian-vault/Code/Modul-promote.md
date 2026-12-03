---
title: Modul promote
tags: [strategy_desk, code]
---

# Modul promote

Datei: `strategy_desk/promote.py`

Promotion-Pfad und Kill-Switch (SPEC §9, Phase 7b).

Stufen: lab -> paper -> match -> live_small -> full, dazu "retired" (endgueltig).
``promote`` befoerdert genau EINE Stufe und nur auf ausdruecklichen Aufruf; nie wird
eine Stufe uebersprungen. live_small und full sind reine Buchhaltung: Echtgeld-Handel
ist nicht Teil dieses Projekts, gebucht wird weiterhin nur Paper.

Regeln (Vertrag Phase 7b):

* lab -> paper: nur wenn last_confirmed_utc (nightly: alle 4 Gates erneut bestanden)
  NEUER ist als die letzte Herabstufung nach lab (history). Reaktivierung ohne
  Rueckwaertshandel: der alte Ledger wird nach state/paper/archive/ verschoben und
  paper_stopped entfernt (Historie behaelt den Grund) - der naechste paper-tick legt
  einen frischen Ledger an der letzten geschlossenen Bar an.
* paper -> match: Ledger aktiv, kein Drift-Stop, Paper-Dauer >= paper_min_days,
  Trades (+ offene Position) >= paper_min_trades, n(unit_returns) >= drift_min_bars,
  Drift-z >= match_min_drift_z, Paper-Drawdown <= drift_dd_factor * wf.max_drawdown.
* match -> live_small und live_small -> full: NUR mit --approve, zusaetzlich dieselben
  Konsistenz-Bedingungen (live_small -> full ausserdem >= live_small_min_days in live_small).
* full: hoechste Stufe; retired: endgueltig; unbekannte Stufe in desk.json: Fehler.
* KILL aktiv (state/KILL): jede Befoerderung wird abgelehnt (--retire bleibt erlaubt,
  es ist eine Herabstufung).
* Alle nicht erfuellten Bedingungen werden auf einmal gemeldet (ASCII, mit Zahlen).

Vor jedem Lesen/Schreiben wird paper.load_state(cfg) aufgerufen (wendet ein offenes
Journal eines abgebrochenen paper-ticks an); desk.json wird nur ueber nightly.save_desk
(atomar) geschrieben.

kill/unkill: state/KILL atomar anlegen bzw. entfernen, idempotent, jede Aenderung als
Zeile in state/kill_history.jsonl.

## Oeffentliche Namen

- `PromoteResult`
- `format_promote`
- `promote`
- `KillResult`
- `kill_history_path`
- `kill`
- `unkill`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
