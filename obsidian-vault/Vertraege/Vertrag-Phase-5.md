---
title: Vertrag Phase 5
tags: [strategy_desk, vertrag]
---

# Phase 5 - Schnittstellen-Vertrag (verbindlich fuer alle Sub-Agents)

Repo: /home/user/strategy_desk, Branch phase-5 (NICHT committen/pushen, das macht der Koordinator).
SPEC: /tmp/claude-0/-home-user-strategy-desk/69b3f055-0672-5d40-a484-90a10bbacf65/scratchpad/spec.txt -> §0, §7 (Report, Dashboard, Log), §12 (Ehrlicher Vertrag, Footer), §13. SPEC hat Vorrang.
Scope NUR Phase 5: results.jsonl, dashboard.html, brief.md, automatisches Schreiben durch research, Neu-Erzeugen aus vorhandener results.jsonl. KEIN Nachtlauf/desk.json (Phase 6), kein Ideen-Modul.

## Regeln §0
Nur numpy/pandas/requests (+pytest). Dateien UTF-8 (explizit encoding="utf-8", newline="\n"), Konsole ASCII, pathlib. Nie Zahlen erfinden (fehlende Werte als null/"n/a", nie 0 einsetzen). Deterministisch: gleiche results.jsonl -> byte-identische dashboard.html und brief.md (keine aktuelle Uhrzeit im Inhalt ausser dem im Log gespeicherten Laufzeitpunkt). Py3.13/pandas 3.0 UND Py3.10/pandas 1.5 (Gegentest: /tmp/claude-0/-home-user/69b3f055-0672-5d40-a484-90a10bbacf65/scratchpad/review/venv310/bin/python, danach `find /home/user/strategy_desk -name "*cpython-310*" -delete`). Tests mit `-W error`, klein und schnell.

## Vorhandene Datenobjekte (lesen, nicht aendern)
- research.ResearchResult: symbol, template, objective, split (split.Split|None), gates (List[GateResult]), passed_all, verdict, reason, edge, who_loses, started_utc, seconds, tf, source, n_bars, data_start, data_end, notes, settings (dict), oos_used, oos_usage (oos_usage.UsageState|None); research.run_research(symbol, cfg, bars=None, progress=None, *, log=None, record_usage=True).
- gates.GateResult: gate, name, passed, reason, metrics (dict), p_value, perm_values (np.ndarray|None, Laenge n_perm_done), n_perm, n_perm_done, early_stopped, chosen_params, sweep (sweep.SweepResult|None), seconds, wf (walkforward.WFResult|None).
- sweep.SweepResult: template, objective, grid (Liste Dicts), shape, metric, metric_grid, pf_grid, smoothed, chosen_idx, chosen_params, value_at, smoothed_at, peak, ratio, frac_pf_gt_1, plateau_ok, reasons, n_bars, start, end (+ Properties chosen_cell, peak_idx, at_border, base).
- walkforward.WFResult: template, objective, D, folds (List[Fold]), dropped_last, oos_returns, oos_positions, oos_times, stats (dict), value, oos_days, seconds. Fold: k, a, b, e, train_start_time, train_end_time, oos_start_time, oos_end_time, n_train_returns, n_oos, params, chosen_idx, plateau_ok, value_train, oos_return, oos_log_return, oos_pf, oos_sharpe, n_trades, profitable.
- split.Split: n_total, dev_end, dev_start_time, dev_end_time, wf_start_time, wf_end_time, dev_days, wf_days, n_dev, n_wf, train_days, wf_min_days.
- oos_usage.UsageState (Zaehlerstand je OOS-Fenster), config.spec_warnings(cfg), config.spec_warnings_g4(cfg).

## results.jsonl - Schema v1 (Modul report.py, Sub-Agent "Log")
Ort: `<root>/results/<YYYY-MM-DD>/results.jsonl` (Datum = UTC-Datum des Laufstarts). Mehrere Laeufe am selben Tag werden ANGEHAENGT (append, nie ueberschreiben). Jede Zeile ein JSON-Objekt (json.dumps(..., ensure_ascii=False, sort_keys=True, allow_nan=False); NaN/inf -> null). Felder mit "type":
1. `{"type": "run", "schema": 1, "run_id": "<YYYYmmddTHHMMSSZ>-<6 hex>", "started_utc": ISO, "finished_utc": ISO|null, "command": "research", "symbols": [...], "templates": [...], "tf", "source", "settings": {...alle relevanten Config-Werte: train_days, perm2, perm4, workers, objective, gates.*, sweep.*, engine.*}, "spec_warnings": [...], "n_ideas": int, "n_ideas_oos": int, "multiple_testing": {"<oos-key>": count, ...}, "version": strategy_desk.__version__}` - am Laufende geschrieben (eine Zeile je Lauf, NACH den idea-Zeilen dieses Laufs; run_id verbindet).
2. `{"type": "idea", "run_id", "symbol", "template", "edge", "who_loses", "objective", "tf", "source", "started_utc", "seconds", "verdict", "reason", "passed_all", "oos_used", "n_bars", "data_start", "data_end", "notes": [...], "split": {...alle Split-Felder, Zeiten ISO}|null, "oos_usage": {"count", "overlap_count", ...}|null, "gates": [GATE...]}`
   GATE = `{"gate": n, "name", "passed", "reason", "seconds", "chosen_params": {...}|null, "metrics": {...nur JSON-faehige Skalare/Listen; numpy -> Python}, "p_value": float|null, "alpha": float|null, "n_perm", "n_perm_done", "early_stopped", "perm_values": [float...]|null (vollstaendig, Laenge n_perm_done; bei early_stopped TEILverteilung -> "perm_partial": true), "perm_partial": bool, "sweep": SWEEP|null, "wf": WF|null}`
   SWEEP = `{"axes": {name: [werte...]}, "shape": [...], "metric_grid": [...flach C-Order], "pf_grid": [...], "smoothed": [...], "chosen_idx", "chosen_params", "peak_idx", "value_at", "smoothed_at", "peak", "ratio", "frac_pf_gt_1", "plateau_ok", "reasons", "at_border", "base", "objective"}`
   WF = `{"D", "dropped_last", "oos_days", "value", "stats": {...}, "folds": [{k, oos_start_time, oos_end_time, train_start_time, train_end_time, n_oos, params, oos_return, oos_pf, oos_sharpe, n_trades, profitable, plateau_ok}], "equity": {"times": [ISO...], "values": [...]}}` - equity = exp(cumsum(oos_returns)) (Start 1.0 vor der ersten OOS-Bar), auf hoechstens 600 Punkte gleichmaessig ausgeduennt (erster und letzter Punkt immer drin; Ausduennung deterministisch per Index).
- API: `serialize_result(res: ResearchResult, run_id) -> dict`, `results_dir(cfg, started_utc) -> Path`, `new_run_id(now=None) -> str` (Hex aus os.urandom ist ok, da nur ID), `append_jsonl(path, records)` (Datei im Append-Modus, jede Zeile vollstaendig geschrieben + flush + os.fsync; nie bestehende Zeilen veraendern), `write_run(cfg, results, run_meta) -> Path`, `load_jsonl(path) -> (runs: List[dict], ideas: List[dict])` (ungueltige Zeile -> klare DataError mit Zeilennummer; unbekanntes schema -> DataError), `select_run(runs, ideas, run_id=None) -> (run, ideas)` (Standard: letzter vollstaendiger Lauf = letzte run-Zeile), `validate_idea(d)` (Pflichtfelder pruefen).
- Pflichtfelder fuer Tests: run: type, schema, run_id, started_utc, n_ideas, n_ideas_oos, settings; idea: type, run_id, symbol, template, verdict, reason, gates.

## dashboard.html (Modul dashboard.py, Sub-Agent "Dashboard")
- `render_dashboard(run: dict, ideas: List[dict]) -> str` arbeitet NUR auf den JSON-Dicts (Schema v1), nicht auf Python-Objekten -> Neu-Erzeugen aus results.jsonl ist trivial. `write_dashboard(path, run, ideas)`.
- Reines HTML + inline SVG + inline CSS. KEIN <script>, keine externen Ressourcen (keine Fonts/CDN/Bilder), kein Matplotlib. Responsiv (iPad-Breite 768-1024 px und Handy ~390 px lesbar; keine horizontale Seiten-Scrollleiste; breite Tabellen in eigenem overflow-x-Container). Helles und dunkles Farbschema per `@media (prefers-color-scheme: dark)`. Text deutsch, verstaendlich, ASCII-Umlaute (ae/oe/ue) in Inhalten erlaubt ODER echte Umlaute (Datei ist UTF-8 mit <meta charset="utf-8">) - Entscheidung: echte Umlaute sind ok im HTML.
- Aufbau: Kopf (Lauf-ID, Zeit, Symbole, Templates, Einstellungen kurz, SPEC-Warnungen deutlich), Uebersicht-Tabelle (Symbol | Template | Urteil | Grund, Ampelfarben), Multiple-Testing-Hinweis (n_ideas, n_ideas_oos, Zaehlerstaende), dann je Idee ein Abschnitt:
  * Idee + Edge + Wer verliert (in Worten), Datenzeitraum, Aufteilung Dev/WF.
  * Parameter-Sweep (Gate 1, sweep der echten Dev-Daten): Heatmap-Tabelle (1D: eine Zeile; 2D: Matrix; >2D: Liste), Farbe nach Metrik, Wahl (Plateau-Mitte) und rohe Spitze markiert und in einer Legende erklaert; Plateau-Quote, Anteil PF>1, Randhinweis.
  * Jedes Gate 1-4: bestanden / durchgefallen / nicht erreicht (graue Karte), Kennzahlen, p-Wert (mit alpha), Grund.
  * Histogramm der permutierten Ergebnisse (Gate 2 und Gate 4, je eins, falls vorhanden) als inline SVG mit markiertem echtem Wert (senkrechte Linie + Beschriftung) und Achsenbeschriftung; Hinweis "Teilverteilung (frueh abgebrochen)" falls perm_partial.
  * Walk-forward-Equity-Kurve (Gate 3/4, falls vorhanden) als inline SVG-Linie mit Achsen (Datum, Equity), Fold-Grenzen dezent, Tabelle der Folds (gekuerzt bei vielen).
  * Endurteil gross.
- Footer = Ehrlicher Vertrag aus SPEC §12 woertlich als zwei Listen ("Das System KANN" / "Das System KANN NICHT") + "Kein Finanzrat".
- Alle Texte HTML-escaped (html.escape). SVG mit viewBox, skaliert per CSS (width:100%).
- Auch bei 0 Ueberlebenden, bei insufficient_data und bei fehler-Ideen ohne Gates ein gueltiges Dashboard.
- Tests: kein "<script" (case-insensitive), keine "http://"/"https://"-Ressourcen ausser evtl. Text, UTF-8, alle 4 Gates je Idee sichtbar (Text "Gate 1".."Gate 4"), Histogramm-SVG mit markiertem Realwert vorhanden wenn perm_values da, Equity-SVG vorhanden wenn wf da, Footer mit beiden Listen, Escaping (Template-Name mit <>&), deterministisch (2x gleich), leere/abgelehnte Faelle, gueltige Struktur (z. B. html.parser ohne Fehler, ausgeglichene Tags fuer svg/table/section).

## brief.md (Modul brief.py, Sub-Agent "Brief + Anbindung")
- `render_brief(run, ideas) -> str` (nur JSON-Dicts), `write_brief(path, run, ideas)`. Markdown, UTF-8, kurz (Morgen-Brief): Kopf (Datum, Lauf-ID, Symbole/Templates, SPEC-Warnungen), "Ueberlebende" (Idee, Symbol, Parameter, Gate-p-Werte, WF-Kennzahlen), "Abgelehnt" (je Idee eine Zeile: Symbol, Template, Gate, Grund), "Hinweise" (Multiple Testing, insufficient_data, Fehler), und am Ende GENAU EINE Entscheidung fuer den Nutzer als eigener Abschnitt "## Deine Entscheidung" mit genau einem Satz/Spiegelstrich, regelbasiert und deterministisch:
  * >= 1 Ueberlebende und keine SPEC-Warnung: "Pruefe <Template> auf <Symbol> und entscheide, ob es in Paper-Trading geht (promote kommt in Phase 7)." (bei mehreren: die erste in Lauf-Reihenfolge nennen + "(weitere: ...)" - NICHT nach OOS-Ergebnis sortieren/waehlen)
  * Ueberlebende, aber SPEC-Warnung: "Lauf war nicht SPEC-konform (...): mit vollen Einstellungen wiederholen, bevor du etwas entscheidest."
  * 0 Ueberlebende: "Nichts zu tun - keine Idee hat alle 4 Gates bestanden. Neue Ideen testen oder abwarten." (bei Fehlern/insufficient_data stattdessen: "Daten/Fehler pruefen: ...").
- Tests: genau eine Entscheidung (genau ein Abschnitt "## Deine Entscheidung" mit genau einer nicht-leeren Inhaltszeile), alle drei Regelzweige, 0 Ueberlebende, deterministisch, UTF-8.

## Anbindung research/CLI (Sub-Agent "Brief + Anbindung")
- research (CLI cmd_research) schreibt nach dem Lauf automatisch: results.jsonl (append: idea-Zeilen + run-Zeile), dashboard.html und brief.md in `results/<datum>/` (Dashboard/Brief zeigen den LETZTEN Lauf dieser Datei; bei mehreren Laeufen am Tag wird ueberschrieben, results.jsonl behaelt alle). Pfade am Ende ausgeben (ASCII). Auch bei 0 Ueberlebenden. Schreibfehler -> klare Meldung, Exit 1.
- Neu-Erzeugen ohne Rechnen: Flag `research --rebuild PFAD` (PFAD = results.jsonl oder Ordner) [optional `--run-id ID`] -> laedt, waehlt Lauf, schreibt dashboard.html + brief.md neben die Datei, rechnet nichts, laedt keine Daten. Hilfe mit Beispiel: `python -m strategy_desk research --rebuild results/2026-12-02/results.jsonl`.
- Tests: Synthetic-Lauf (kleine Config, perm2/perm4 klein) erzeugt alle drei Dateien (jsonl-Zeilen gueltiges JSON mit Pflichtfeldern), Dashboard ohne <script>, Brief mit genau einer Entscheidung; zweiter Lauf haengt an (run-Zeilen = 2); --rebuild erzeugt byte-identische Dateien wie der Lauf selbst; --rebuild ohne Netz/Daten; 0 Ueberlebende -> alle Dateien entstehen.


Related: [Phasen-Uebersicht](../Phasen-Uebersicht.md), [SPEC-Text](../Spec/SPEC-Text.md)
