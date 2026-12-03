---
title: Modul recheck
tags: [strategy_desk, code]
---

# Modul recheck

Datei: `strategy_desk/recheck.py`

Woechentlicher Re-Check aktiver Strategien (Befehl recheck, SPEC §9, Phase 7b).

Fuer jede AKTIVE Strategie aus state/desk.json (Stufe paper, match, live_small, full) oder
nur fuer eine per ID gewaehlte:
  1. Bars auf dem neuesten Stand laden (bars_provider; Standard wie paper-tick:
     data.load_bars mit Quelle/tf des Eintrags und cache_hours=0).
  2. Datenaufteilung split.split_dev_wf(cfg.train_days, cfg.gates.wf_min_days) - dieselbe
     wie in research/nightly.
  3. Gate 3 (walkforward.gate3) und - nur wenn Gate 3 besteht - Gate 4 (gates.gate4 mit
     real_value = Gate-3-WF-Wert), dieselben Funktionen und dieselbe Config wie in
     gates.run_gates. Template = Basis-Template mit idea.axes als Teil-Gitter (wie
     ideas.idea_template / paper-tick), sonst volles Gitter. Gate 1+2 laufen nicht.
  4. Ergebnis in desk-Eintrag "last_recheck" = {"utc", "passed", "status", "reason",
     "g3": {pf, sharpe, total_return, profitable_folds_frac} | None,
     "g4": {p_value, alpha, n_perm, n_perm_done} | None, "spec_warnings": [...]}.
     status: "bestanden" | "durchgefallen" | "insufficient_data" | "fehler"; passed ist
     True/False, bei insufficient_data/fehler None (kein Urteil, nie Zahlen erfinden).

Stufenregeln (nur nach UNTEN, nie nach oben):
  * Gate 3 oder 4 durchgefallen -> Stufe "lab" ("zurueck ins Labor", Grund mit Zahlen).
  * Eintrag mit paper_stopped (Drift-Kill) -> Stufe "lab" ("Drift-Kill: zurueck ins
    Labor"), auch wenn die Gates bestehen; das Gate-Ergebnis steht trotzdem in
    last_recheck. Diese Herabstufung braucht keine neuen Zahlen und gilt daher auch,
    wenn die Daten fehlen (konservativ).
  * insufficient_data / Daten- oder Rechenfehler -> keine Stufenaenderung aus den Gates,
    last_recheck mit Grund, Exit-Code 1.
  * Bestanden -> Stufe bleibt.
  * Nicht SPEC-konforme Gate-3/4-Einstellungen (config.spec_warnings_g4) -> Herabstufungen
    trotzdem (konservativ), Warnung im Ergebnis und in last_recheck. (config.spec_warnings
    betrifft nur Gate 2, das hier nicht laeuft.)
  * KILL aktiv -> recheck laeuft trotzdem (aendert Stufen nur nach unten), Hinweis.
Jede Aenderung: history-Eintrag {"utc", "from", "to", "reason", "by": "recheck"} und
stage_since_utc = utc.

OOS-Nutzungszaehler (SPEC §13): recheck zaehlt NICHT. Der Zaehler schuetzt vor dem
Auswaehlen vieler neuer Ideen anhand desselben "ungesehenen" Jahres (Multiple Testing).
recheck erzeugt keine Idee und waehlt nichts aus - er bewertet nur bereits bestaetigte
Strategien erneut und kann sie ausschliesslich herabstufen. Eine Herabstufung ist
konservativ und kann keinen ueberangepassten Gewinner erzeugen; befoerdert wird nur durch
promote, und lab -> paper verlangt eine neue Bestaetigung durch nightly (die zaehlt).

Schreiben: nach JEDER Strategie wird der Stand frisch gelesen (paper.load_state, wendet
ein offenes paper-tick-Journal an) und desk.json atomar ueber nightly.save_desk
geschrieben. So gehen lange Gate-4-Rechnungen bei Abbruch nicht verloren, und
Aenderungen eines zwischenzeitlichen paper-tick (z. B. Drift-Kill) werden nicht
ueberschrieben.

## Oeffentliche Namen

- `RecheckItem`
- `RecheckResult`
- `run_recheck`
- `format_recheck`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
