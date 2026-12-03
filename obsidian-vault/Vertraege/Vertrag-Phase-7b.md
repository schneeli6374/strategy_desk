---
title: Vertrag Phase 7b
tags: [strategy_desk, vertrag]
---

# Phase 7b - Schnittstellen-Vertrag (verbindlich fuer alle Sub-Agents)

Repo: /home/user/strategy_desk, Branch phase-7b (NICHT committen/pushen, das macht der Koordinator). Token-sparsam arbeiten (Nutzungslimit).
SPEC: /tmp/claude-0/-home-user-strategy-desk/69b3f055-0672-5d40-a484-90a10bbacf65/scratchpad/spec.txt -> §0, §6 (Gate 3/4), §9 (Promotion-Pfad, Risiko, Re-Check, status), §12, §13. SPEC hat Vorrang.
Scope NUR Phase 7b: promote, recheck, status, kill/unkill (+ Wrapper/Scheduler fuer recheck). Echtgeld-Handel wird NIE implementiert; live_small/full sind reine Buchhaltung.

## Regeln §0
Nur numpy/pandas/requests (+pytest). ASCII-Konsole, UTF-8, pathlib, deterministisch, nie Zahlen erfinden. Py3.13/pandas 3.0 UND Py3.10/pandas 1.5 (Gegentest /tmp/claude-0/-home-user/69b3f055-0672-5d40-a484-90a10bbacf65/scratchpad/review/venv310/bin/python, danach `find /home/user/strategy_desk -name "*cpython-310*" -delete`). Tests mit -W error, KEIN Netz, klein und schnell.

## Vorhanden
- config.PromoConfig (cfg.promo): paper_min_days=14, paper_min_trades=1, match_min_drift_z=-2.0, live_small_min_days=28, recheck_days=7. cfg.paper (PaperConfig: drift_min_bars=20, drift_dd_factor=1.5, ...), cfg.gates, cfg.perm4, cfg.train_days, cfg.workers.
- nightly: load_desk(cfg), save_desk(cfg, desk) (atomar), desk_path, strategy_id, base_template. desk.json Schema 1: strategies[ID] = {"id","symbol","template","params","tf","source","idea":{"id","edge","who_loses","axes","source"},"stage","stage_since_utc","history":[{"utc","from","to","reason"}],"created_utc","last_confirmed_utc","run_id","wf":{"mean","std","max_drawdown","n_bars","oos_days","pf","sharpe","total_return"},"gates":{...},"spec_warnings":[...], optional "paper_stopped":{"utc","reason"}}.
- paper: load_state(cfg) -> {"desk","ledgers","portfolio","journal_applied","journal_tick_utc","journal_notes"} (wendet ein offenes Journal an - IMMER zuerst aufrufen, bevor desk.json/Ledger gelesen oder geaendert werden), ledger_path(cfg, sid), load_ledger, paper_dir, journal_path, portfolio_equity(...), unrealized_pnl. Ledger-Felder: status ("active"|"stopped"), stop, params, started_close_utc, last_close_utc, position, realized_pnl, fees_paid, funding_paid, trades[...], events[...], unit_returns[{"close_utc","r"}], last_price.
- drift: drift_z(returns, wf_mean, wf_std), paper_drawdown(returns), check(...), returns_values.
- risk: kill_path(cfg), kill_active(cfg), KILL_ALARM. metrics: profit_factor, total_return.
- split.split_dev_wf, walkforward.gate3(full, split, template, cfg), gates.gate4(full, split, template, cfg, real_value=None, progress=None), ideas.idea_template / dataclasses.replace(strategies.get(base), axes=...) fuer Teil-Gitter aus idea.axes; data.load_bars.
- cli: Platzhalter promote/recheck/status/kill/unkill (PLACEHOLDERS "7b"); Parser: promote --strategy --approve; recheck --strategy (ACHTUNG: config_from_args schreibt fuer command "recheck" --strategy nach cfg.research.templates - recheck muss args.strategy selbst als Strategie-ID lesen und cfg.research.templates ignorieren); status; kill --reason; unkill. Alle mit --root.
- scheduler.py (Muster fuer nightly/paper), run_nightly.* / run_paper_tick.* als Wrapper-Vorlage.

## Stufen und Uebergaenge (exakt, gelten fuer ALLE)
STAGES = ("lab", "paper", "match", "live_small", "full"); dazu "retired" (endgueltig). AKTIV (paper-tick + recheck) = paper, match, live_small, full.
Jede Aenderung: history-Eintrag {"utc", "from", "to", "reason", "by": "promote"|"promote --approve"|"recheck"|"retire"} und stage_since_utc = utc; desk.json atomar ueber nightly.save_desk, VORHER paper.load_state(cfg) (Journal anwenden). Keine Stufe wird uebersprungen; nie automatisch nach oben ausser durch ausdruecklichen promote-Aufruf.
- `promote --strategy ID` befoerdert genau eine Stufe:
  * lab -> paper: nur wenn last_confirmed_utc (nightly: alle 4 Gates erneut bestanden) NEUER ist als der Zeitpunkt der letzten Herabstufung nach lab (history); sonst ablehnen "erst neue Bestaetigung durch nightly noetig". Kein --approve noetig. Reaktivierung ohne Rueckwaertshandel: vorhandenen Ledger nach state/paper/archive/<Dateiname>.<utc-kompakt>.json verschieben (atomar: os.replace), paper_stopped aus dem desk-Eintrag entfernen (Historie behaelt den alten Grund) - der naechste paper-tick legt einen frischen Ledger an (kein Nachholen alter Bars).
  * paper -> match: Ledger vorhanden und status "active", kein paper_stopped; Paper-Dauer >= paper_min_days (ab started_close_utc bis jetzt); Anzahl geschlossener Trades + offene Position (zaehlt als 1, wenn offen) >= paper_min_trades; n(unit_returns) >= cfg.paper.drift_min_bars und Drift-z >= match_min_drift_z (z = drift.drift_z mit wf.mean/wf.std; z None -> ablehnen "Drift-z nicht berechenbar"); Paper-Drawdown <= cfg.paper.drift_dd_factor * wf.max_drawdown (fehlt wf.max_drawdown -> ablehnen). Kein --approve noetig. Jede nicht erfuellte Bedingung als eigener Grund (ASCII mit Zahlen), alle auf einmal melden.
  * match -> live_small: NUR mit --approve; zusaetzlich dieselben Konsistenz-Bedingungen wie paper->match (aktiv, kein Stop, Drift-z >= -2, DD im Rahmen). Ohne --approve: Ablehnung "Echtgeld-Stufe live_small nur mit --approve (ausdrueckliche Freigabe). Echtgeld-Handel ist nicht Teil dieses Projekts - die Stufe ist reine Buchhaltung." Exit 1.
  * live_small -> full: NUR mit --approve; zusaetzlich Dauer in live_small >= live_small_min_days und Konsistenz-Bedingungen. Ohne --approve wie oben.
  * full -> (nichts): Ablehnung "hoechste Stufe". retired: Ablehnung "retired ist endgueltig".
  * --approve bei paper->match oder lab->paper ist erlaubt, aendert aber nichts an den Pruefungen (Hinweis "--approve nicht noetig").
  * Unbekannte ID -> Fehler mit Liste der IDs (ggf. Teil-Match per Praefix NICHT erlauben - exakte ID; Tipp: IDs per `status` anzeigen).
  * KILL aktiv -> jede Befoerderung ablehnen ("KILL aktiv - erst unkill").
- `promote --strategy ID --retire`: jede Stufe ausser retired -> retired (manuell, Grund "manuell (promote --retire)" + optional --reason). (Neues Flag --retire und --reason am promote-Parser.)
- recheck (woechentlich): fuer jede AKTIVE Strategie (oder nur --strategy ID): Gate 3 + Gate 4 auf den neuesten Daten (data.load_bars mit source/tf des Eintrags und cache_hours=0; split.split_dev_wf(cfg.train_days, cfg.gates.wf_min_days); Template = Basis-Template mit idea.axes als Teil-Gitter falls vorhanden, sonst volles Gitter; walkforward.gate3, bei bestanden gates.gate4 mit real_value=g3.wf.value). Ergebnis in desk-Eintrag "last_recheck": {"utc","passed","reason","g3": {pf, sharpe, total_return, profitable_folds_frac}, "g4": {"p_value","alpha","n_perm"}|null, "spec_warnings": [...]}.
  * Durchfall (Gate 3 oder 4) -> Stufe "lab" (history by "recheck", Grund mit Zahlen) - laut SPEC "zurueck ins Labor".
  * Eintrag mit paper_stopped (Drift-Kill) -> Stufe "lab" (Grund "Drift-Kill: zurueck ins Labor"), auch wenn die Gates bestehen wuerden (Ergebnis trotzdem in last_recheck).
  * insufficient_data oder Datenfehler -> KEINE Stufenaenderung, last_recheck mit Fehler/Grund, Exit 1 am Ende (nie Zahlen erfinden).
  * Bestanden -> Stufe bleibt; last_recheck aktualisiert.
  * Nicht SPEC-konforme Einstellungen (config.spec_warnings/spec_warnings_g4 nicht leer): Herabstufungen trotzdem durchfuehren (konservativ), Warnung im Ergebnis.
  * Recheck zaehlt NICHT im OOS-Nutzungszaehler (keine neue Idee, nur konservative Herabstufung) - im Docstring begruenden.
  * KILL aktiv -> recheck laeuft trotzdem (aendert nur Stufen nach unten), Hinweis.
  * Fortschritt/Laufzeit ASCII; Exit 0 wenn alles gerechnet wurde (auch bei Herabstufungen), 1 bei Daten-/Schreibfehlern.
- kill / unkill:
  * `kill [--reason TEXT]`: legt state/KILL atomar an mit JSON {"utc","reason"} (ASCII-Ausgabe "KILL gesetzt - paper-tick bucht nichts mehr, promote gesperrt"); existiert schon -> Hinweis, Datei unveraendert, Exit 0. Haengt eine Zeile an state/kill_history.jsonl an ({"utc","action":"kill","reason"}).
  * `unkill`: entfernt state/KILL (existiert nicht -> Hinweis, Exit 0); Zeile in kill_history.jsonl ({"action":"unkill","since": utc aus der KILL-Datei falls lesbar}); Hinweis: "naechster paper-tick holt verpasste Bars nach".
- status: ASCII-Tabelle aller Strategien (nach Stufe, dann ID): ID | Stufe | Tage in Stufe | Paper-PF | Paper-Return | Drift-z | Letzter Recheck | Status. Paper-PF = metrics.profit_factor auf unit_returns (n/a ohne Ledger/Returns); Paper-Return = (realized_pnl + unrealisierte PnL zum last_price) / cfg.paper.capital in % (n/a ohne Ledger); Drift-z = drift.drift_z (n/a wenn n < drift_min_bars oder nicht berechenbar - Wert trotzdem anzeigen mit Markierung "(n<20)" ist ok); Letzter Recheck = Datum + bestanden/durchgefallen oder "nie"; faellig-Markierung, wenn aelter als recheck_days; Status = aktiv / gestoppt (Drift-Kill: Grund kurz) / lab / retired. Kopf: Portfolio-Equity, KILL ja/nein, Tagesverlust-Sperre ja/nein, offene Positionen x/max. Leere desk.json -> "keine Strategien". Liest NUR (ausser paper.load_state, das ein offenes Journal anwendet - im Docstring nennen).

## Module und Zustaendigkeiten
- Sub-Agent "Promotion + Kill": strategy_desk/promote.py (promote(cfg, sid, approve=False, retire=False, reason=None, now=None) -> PromoteResult(ok, from_stage, to_stage, reasons, notes, exit_code); kill(cfg, reason=None, now=None), unkill(cfg, now=None) -> Ergebnis mit Text), cli.py nur promote/kill/unkill-Teil (Parser-Flags --retire/--reason ergaenzen, Platzhalter entfernen, Hilfe mit Beispielen: `promote --strategy "BTC|ema_cross|fast=10,mult=1.5"`, `promote --strategy ... --approve`, `promote --strategy ... --retire --reason "..."`, `kill --reason "Wartung"`, `unkill`), tests/test_promote.py.
- Sub-Agent "Recheck": strategy_desk/recheck.py (run_recheck(cfg, strategy=None, *, bars_provider=None, now=None, log=None, progress=None) -> RecheckResult; format_recheck), cli.py nur recheck-Teil (+ --scheduler), run_recheck.bat/.sh (Log logs/recheck_<datum>.log, Exit-Code), scheduler.py nur NEUE Funktionen recheck_windows_commands/recheck_cron_line/format_recheck_scheduler_help (schtasks /SC WEEKLY /D SUN /ST 20:00 /F, cron "0 20 * * 0"), tests/test_recheck.py.
- Sub-Agent "Status": strategy_desk/status.py (collect_status(cfg, now=None) -> StatusResult; format_status(res) -> str), cli.py nur status-Teil, tests/test_status.py.
- cli.py wird von drei Agents an verschiedenen Stellen bearbeitet: jeweils NUR den eigenen Befehl aendern, kleine, lokale Edits; vor dem Edit die Datei frisch lesen.


Related: [Phasen-Uebersicht](../Phasen-Uebersicht.md), [SPEC-Text](../Spec/SPEC-Text.md)
