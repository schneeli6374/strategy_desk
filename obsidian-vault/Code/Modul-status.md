---
title: Modul status
tags: [strategy_desk, code]
---

# Modul status

Datei: `strategy_desk/status.py`

status (SPEC 9): Tabelle aller Strategien mit Stufe, Tagen in der Stufe, Paper-PF/-Return, Drift-z.

Nur lesend - mit einer Ausnahme: zuerst wird paper.load_state(cfg) aufgerufen. Liegt noch ein
offenes Commit-Journal eines abgebrochenen paper-tick vor (state/paper/journal.json), wendet
load_state es vollstaendig an und loescht es (sonst wuerde status einen halben Stand zeigen).
Darueber hinaus schreibt status nichts.

Kennzahlen je Strategie (Vertrag Phase 7b):
- Tage in Stufe: ganze Tage seit stage_since_utc (fehlt/ungueltig -> n/a).
- Paper-PF: metrics.profit_factor auf den Paper-Einheits-Returns (unit_returns) des Ledgers
  (gedeckelt bei 20); n/a ohne Ledger oder ohne Returns.
- Paper-Return: (realized_pnl + unrealisierte PnL zum last_price) / Kapital in %; n/a ohne
  Ledger. Kapital = capital aus portfolio.json (dasselbe, mit dem paper-tick bucht), sonst
  cfg.paper.capital.
- Drift-z: drift.drift_z(unit_returns, wf.mean, wf.std); n/a wenn nicht berechenbar; bei
  n < cfg.paper.drift_min_bars wird der Wert mit "(n<MIN)" markiert (nur Information).
- Letzter Recheck: Datum + bestanden/durchgefallen/Fehler oder "nie"; "*" = faellig (aktive
  Stufe und letzter Recheck aelter als cfg.promo.recheck_days oder nie).
- Status: aktiv / gestoppt (Drift-Kill: Grund) / lab / retired.
Es werden nie Zahlen erfunden: fehlt eine Grundlage, steht n/a da. Alle Texte ASCII.

## Oeffentliche Namen

- `StatusRow`
- `StatusResult`
- `collect_status`
- `format_status`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
