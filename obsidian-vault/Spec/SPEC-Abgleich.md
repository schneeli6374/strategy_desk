---
title: SPEC-Abgleich Phase 8
tags: [strategy_desk, spec, pruefung]
---

# SPEC-Abgleich strategy_desk (Branch phase-8, Stand 2026-12-03)

Nur gelesen, keine Repo-Datei geändert. Geprüft gegen `strategy_desk/` und `tests/` (Arbeitsbaum: README.md wird parallel umgeschrieben, `strategy_desk/selftest.py` ist neu und noch nicht eingetragen).

Real ausgeführt (Root jeweils im Scratchpad, `specroot*`):
- `python -m pytest -q`: **1582 passed in 74 s**
- `python -m strategy_desk -h` und `<befehl> -h` für alle 12 Befehle (Ausgabe in `scratchpad/helps.txt`)
- `fetch` / `backtest` / `research` / `nightly` (`--source synthetic`), `nightly --allow-nonspec`, `status`, `paper-tick` (zweimal), `promote` (mit und ohne `--approve`), `kill`, `paper-tick` unter KILL, `unkill`, `recheck`, `nightly --scheduler`, `registry` (offline: sauberer Fehler mit URL und Status), `fetch --source hyperliquid` (offline: sauberer Fehler), `research --workers 2` (gleiche p-Werte wie mit `--workers 1`)
- Python-3.10-Grammatik: `ast.parse(feature_version=(3,10))` über alle Quelldateien ergibt keine Fehler

Zählung: **erledigt 78 · Abweichung 6 (davon 3 bewusst/dokumentiert, 3 echte Mängel) · fehlt 0 · in Arbeit 3**

## §0 Arbeitsregeln

| Punkt | Status | Beleg |
|---|---|---|
| Python 3.10+, nur numpy/pandas/requests | erledigt | requirements.txt (dazu pytest); Imports nur aus der Stdlib plus diese drei; Python-3.10-Grammatik geprüft |
| kein scipy/numba/matplotlib | erledigt | grep über strategy_desk/: keine Treffer |
| `--workers 1` funktioniert, Multiprocessing spawn-sicher | erledigt | `__main__.py:10` `if __name__`; gates.py:527 `get_context("spawn")`; Lauf mit `--workers 2` liefert dieselben p-Werte |
| Konsole nur ASCII, Dateien UTF-8, pathlib | erledigt | cli.py:128-141 `to_ascii`; kein `os.path` in strategy_desk/; report/dashboard schreiben UTF-8 |
| keine Keys im Code, Secrets nur per Umgebungsvariable | erledigt | ideas.py:253 `ANTHROPIC_API_KEY`, ideas.py:257 `_scrub`; grep nach Key-Mustern: einziger Treffer ist der Fake-Key in tests/test_ideas.py:19 |
| keine echte Order-Ausführung, Live = leerer Adapter mit Fehlermeldung | erledigt | live.py:18-30 `LiveTradingNotSupported`, `LiveAdapter` |
| nie Zahlen erfinden, mit klarer Meldung abbrechen | erledigt | z. B. `--csv /nonexistent.csv` ergibt `FEHLER BTC: CSV-Datei nicht gefunden`; lab.py:409 |
| alle Einstellungen in Dataclasses, per CLI überschreibbar | erledigt | config.py:51-224; `--set FELD=WERT` (config.py:354) |
| nach jeder Phase testen und committen | erledigt (Ablauf) | git log: Phase-Commits bis 7b |

## §1 Kernprinzip / Ideen-Modul

| Punkt | Status | Beleg |
|---|---|---|
| Engine deterministisch, das Modell rechnet nie selbst | erledigt | ideas.py:282 `_has_metric_key` verwirft Ideen mit Kennzahlen; gleiche Seeds ergeben gleiche Ergebnisse |
| Messages-API per requests, DESK_MODEL, ANTHROPIC_API_KEY | erledigt | ideas.py:67 API_URL, :254, :266; kein SDK-Import |
| 10 Ideen als striktes JSON (template, edge, who_loses, axes, symbols) | erledigt | ideas.py:93 ALLOWED_KEYS, :412 schema; nightly `--ideas` Standard 10 |
| ohne who_loses oder mit unbekanntem Template verwerfen und loggen | erledigt | ideas.py:292-305, :372; run-Zeile `ideas_rejected` |
| ohne Key: eingebaute Liste mit denselben Feldern | erledigt | ideas.py:157 FALLBACK_IDEAS (10 Einträge); Lauf: „kein ANTHROPIC_API_KEY - eingebaute Ideenliste" |
| Effort-Hinweis (High/Xhigh, nie Max) | erledigt (Doku) | ideas.py:70 Standardmodell `claude-sonnet-5-5` (kein teures Modell für Routine) |

## §2 Daten

| Punkt | Status | Beleg |
|---|---|---|
| binance_perp Standard, fapi, 1500 | erledigt | data.py:47; config.py:86, :97 |
| binance_spot, beide Hosts, 1000 | erledigt | data.py:49-50, :331; config.py:98 |
| hyperliquid candleSnapshot, ca. 5000 Kerzen | erledigt | data.py:380-394; config.py:99 |
| csv (t,o,h,l,c) / synthetic mit Edge | erledigt | data.py:463 `load_csv`; `--synthetic EDGE` |
| Paginieren, Rate-Limit-Pause, Retries, Fehler mit URL und Status | erledigt | net.py:63; config.py:78-81; tests/test_data.py:158; Offline-Lauf zeigt URL und Status |
| CSV-Cache 12 h, inkrementell, `--refresh` | erledigt | config.py:89; data.py:731; tests/test_data.py:205, :240 |
| unfertige Kerze entfernen, Duplikate weg, sortiert | erledigt | data.py:227 `drop_unfinished`; tests/test_data.py:251 |
| Timeframes 15m bis 1d, Standard 4h, Bars/Jahr = 365·24/h | erledigt | config.py:13-23, :42 |
| Registry: HL meta (ohne delisted) ∩ Binance PERPETUAL/TRADING/USDT | erledigt | registry.py:52-69, :91 |
| Mapping kPEPE → 1000PEPEUSDT | erledigt | registry.py:4, :234; tests/test_data.py:267 |
| vor jedem Backtest Ticker+Börse prüfen, sonst überspringen und loggen | **Abweichung (Mangel)** | nur nightly prüft (nightly.py:8, :432-440 → registry.exists). `research`, `backtest` und `fetch` auf echten Quellen prüfen nicht (research.py/lab.py ohne Registry-Bezug; data.py:640 nimmt die Registry nur fürs Mapping, sonst eine Heuristik). Widerspricht auch §12 „Ticker außerhalb der Registry testen: kann nicht" |
| nachts neu aufbauen (Registry-Pfleger) | erledigt | nightly Schritt 1/7 |

## §3 Engine

| Punkt | Status | Beleg |
|---|---|---|
| r_t = pos_t · ln(c_t+1/c_t), Messung pro Bar | erledigt | engine.py:107, :160 |
| kein Lookahead, Ausführung zum Close | erledigt | tests/test_engine.py:272, :288 |
| Fee 4,5 bp + Slippage 2 bp je Seite auf \|ΔPos\|, Flip = 2 Seiten | erledigt | config.py:116-117, :123; Backtest-Ausgabe „6.50 bp je Seite" |
| Funding 1 bp je 8 h, signiert, skaliert mit der Bar-Länge | erledigt | config.py:118, :127 |
| PF gedeckelt bei 20, keine Division durch 0 | erledigt | config.py:119; metrics.py:189-199, :248 |
| Sharpe annualisiert, Return, MaxDD, Mittel/Std, Trades (Flip = 1) | erledigt | metrics.py:350 count_trades, :393 perf_stats |
| Ziel pf (Standard) oder sharpe, in allen Gates identisch | erledigt | config.py:120; research `--objective`; nightly über `--set engine.objective=sharpe` |
| Indikatoren kausal (EMA adjust=False, Donchian shift(1)), Cache je Bars | erledigt | indicators.py:150, :190; tests/test_indicators.py:67, :556 |
| Returns-Matrix, WF = Slicing + argmax | erledigt | engine.py:218 |
| Permutationen per ProcessPoolExecutor, Initializer, Seed = Basis + Index | erledigt | gates.py:502-528; config.py:159 |
| Lab-Backtest: alle Ausgabefelder, Equity klemmt bei 0 (dokumentiert) | erledigt | lab.py:401-409, :449; Lauf zeigt Return, DD, Win-Rate, Sharpe, PF, Trades und Fees |
| Artikelbeispiel EMA 20/50 | erledigt | Gitter enthält fast=20, mult=2.5; das Hilfe-Beispiel nutzt `mult=3` (siehe Hinweise) |

## §4 Templates

| Punkt | Status | Beleg |
|---|---|---|
| Name, Achsen, positions, Edge, Wer-verliert; Gitter rechteckig; leicht erweiterbar | erledigt | strategies/base.py, strategies/__init__.py REGISTRY |
| ema_cross (fast, mult), donchian (n, ffill), rsi_revert (n, thr), zscore_revert (n, z), tsmom (n) | erledigt | strategies/*.py; die Achsen stimmen mit der SPEC überein; tests/test_templates_spec.py |

## §5 Sweep und Plateau

| Punkt | Status | Beleg |
|---|---|---|
| 3-Nachbarn-Glättung je Achse, Edge-Padding, argmax geglättet | erledigt | sweep.py:48 smooth_grid, :106 plateau_choice; tests/test_sweep_spec.py |
| ≥ 50 % Zellen PF > 1 und Quote ≥ 0,6, sonst „einzelne glückliche Spitze" | erledigt | config.py:145-146; Ausgabe „einzelne glueckliche Spitze (Plateau-Quote …)" |

## §6 Gates

| Punkt | Status | Beleg |
|---|---|---|
| feste Reihenfolge, Abbruch beim ersten Durchfall mit Grund | erledigt | Ausgabe „Gate 2-4: nicht ausgefuehrt (Gate 1 abgelehnt …)" |
| train_days 1460, WF ≥ 365 Tage, sonst insufficient_data | erledigt | config.py:222, :152; split.py:6; tests/test_split.py:169 |
| Gate 1+2 nie auf dem WF-Bereich, keine Auswahl nach OOS | erledigt | split.py:6; brief.py:154 (Lauf-Reihenfolge) |
| Gate 1: PF ≥ 1,15, Sharpe ≥ 0,8, ≥ 30 Trades, Plateau, PF ≤ 3, Sharpe ≤ 4 | erledigt | config.py:153-157 (Werte stimmen genau) |
| Gate 2: 1000 Permutationen, neu optimieren, p < 1 % | erledigt | config.py:223, :158 |
| Gate 3: WF 30 Tage, PF ≥ 1,10, Sharpe ≥ 0,5, Return > 0, ≥ 50 % profitable Folds | erledigt | config.py:162-166; walkforward.py:43-44, :426 |
| Gate 4: ≥ 200 Permutationen, p < 5 % (OOS < 2 J.) bzw. < 1 % | erledigt | config.py:224, :168-170 |
| p = (1 + #{perm ≥ real}) / (1 + n) | erledigt | metrics.py:366 |
| letzte Fold nur bei ≥ ⅓ Schrittlänge | erledigt | config.py:163; tests/test_walkforward.py:182 |
| Gate 4: Fortschritt und Restzeit | erledigt | gates.py:41, :63, :407 |
| Permutationsverfahren (Gaps, Tripel, zweite Permutation), Start parametrisierbar | erledigt | permute.py:3-28 |
| Invarianten per Test | erledigt | tests/test_gates_spec.py:280; tests/test_permute.py:189, :209 |

## §7 Report, Dashboard, Log

| Punkt | Status | Beleg |
|---|---|---|
| results/<datum>/results.jsonl: Zeitstempel, Parameter, p-Werte, Verteilungen, Ablehnungsgrund | erledigt | idea-Felder: started_utc, gates[].chosen_params, p_value, perm_values, reason, verdict, edge, who_loses; report.py:491 (append) |
| Gesamtzahl getesteter Ideen (Multiple Testing) | erledigt | run-Zeile: n_ideas, n_ideas_oos, multiple_testing; state/oos_usage.json |
| dashboard.html: nur HTML und SVG, kein JS | erledigt | Lauf: 0× `<script`, 12× `<svg`, 0× `<img` |
| Idee, Edge, Wer-verliert, Sweep-Heatmap, Gates mit p, Histogramm mit echtem Wert, WF-Equity, Endurteil, Footer §12 | erledigt | dashboard.py:408-531, :659, :994; im Lauf vorhanden |
| brief.md: Überlebende, Ablehnungen mit Grund, eine Entscheidung | erledigt | Lauf: Abschnitte „Ueberlebende", „Abgelehnt", „Deine Entscheidung" |
| Entscheidungssatz aktuell | **Abweichung (Mangel)** | brief.py:168 gibt an Nutzer weiterhin aus „(promote kommt in Phase 7)." Promote gibt es aber; tests/test_brief.py:85 prüft genau diesen Text |
| ein Dashboard je Datum | Abweichung (bewusst) | ein zweiter Lauf am selben Tag überschreibt dashboard.html und brief.md; results.jsonl hängt an. Ältere Läufe lassen sich mit `research --rebuild PFAD --run-id ID` neu erzeugen. Die SPEC nennt eine Datei je Datum |

## §8 Nachtlauf

| Punkt | Status | Beleg |
|---|---|---|
| Reihenfolge Registry → Daten → Ideen → Gates → Dashboard/Brief → desk.json (paper) | erledigt | Lauf: Schritte 1/7 bis 7/7; Überlebender landet in desk.json mit Stufe paper |
| mehrere Coins (`--symbols`) | erledigt | Flag vorhanden |
| schtasks und cron (21:00) plus Wrapper mit Log | erledigt | `nightly --scheduler`; run_nightly.bat/.sh (dazu paper_tick, recheck); Logs nach logs/<name>_<datum>.log, Exit-Code wird durchgereicht |
| a-Shell (iPad) | erledigt | .sh in POSIX-sh; scheduler.py:88-92 (Kurzbefehl-Hinweis) |
| nicht SPEC-konforme Läufe schreiben nichts in desk.json | erledigt (zusätzlich) | Lauf mit perm2 50 zeigt „ACHTUNG nicht SPEC-konform"; `--allow-nonspec` nur für die Demo |

## §9 Promotion und Risiko

| Punkt | Status | Beleg |
|---|---|---|
| PAPER ≥ 2 Wochen, Trades geloggt → MATCH (Drift-z ≥ −2, DD nicht weit über WF) | erledigt | config.py:200-202; promote.py:17, :231-257 |
| LIVE KLEIN / VOLLE GRÖSSE nur mit `--approve`, keine Stufe überspringen | erledigt | promote.py:18, :55; tests/test_promote.py:206, :244 |
| LIVE KLEIN = Bruchteil der Größe | Abweichung (bewusst) | keine Größenreduktion; promote.py:5 „live_small und full sind reine Buchhaltung", es gibt kein Echtgeld |
| paper-tick: Bar-Close, idempotent, Fills zum Close mit Kosten, Ledger als JSON, Re-Opt alle 30 Tage auf 4 J. | erledigt | config.py:189-190; tests/test_paper.py:233; zweiter Tick: „0 neue Bar(s), keine Datei geaendert" |
| 10 % je Trade, 1 % Risiko bei 5 % Bewegung, min(beides) | erledigt | config.py:184-186 |
| Tagesverlust 3 %, flat bis zum nächsten UTC-Tag | erledigt | config.py:187; tests/test_paper.py:432 |
| max. 5 offene Positionen | erledigt | config.py:188; Ausgabe „Offene Positionen 0/5" |
| Kill-Switch state/KILL, kill/unkill | erledigt | Lauf: KILL stoppt paper-tick und sperrt promote; unkill hebt auf |
| Drift-Kill z < −3 oder DD > 1,5 × WF | erledigt | config.py:192-193; drift.py:164; tests/test_paper.py:558 |
| recheck: Gate 3+4, bei Durchfall lab | erledigt | recheck.py:20-21; Lauf ok |
| status: Stufe, Tage, Paper-PF/-Return, Drift-z | erledigt | Lauf: Tabelle mit allen Spalten |

## §10 CLI

| Punkt | Status | Beleg |
|---|---|---|
| alle 12 Befehle vorhanden | erledigt | `python -m strategy_desk -h` |
| Flags --symbols --tf --source --train-days --perm2 --perm4 --workers --synthetic EDGE --refresh | erledigt | research und nightly haben alle; fetch und backtest die Daten-Flags; recheck train-days/perm/workers |
| jede Hilfe mit Beispielaufruf | erledigt | jede `<befehl> -h` enthält „Beispiele:" (unkill 1, sonst 2–6); Übersicht im Haupt-`-h` |
| keine Platzhalter außer selftest | erledigt / **in Arbeit** | cli.py:103 PLACEHOLDERS enthält nur `selftest` (Phase 8, wird parallel gebaut) |
| veraltete Phasen-Texte | Abweichung (kosmetisch, Mangel) | cli.py:3-5 (Docstring), config.py:151 („Gate 3/4 folgen in Phase 4b"), config.py:220 („Platzhalter fuer spaetere Phasen") |

## §11 Tests

| Punkt | Status | Beleg |
|---|---|---|
| Kausalität je Template | erledigt | tests/test_templates_spec.py:543; tests/test_strategies.py:292 |
| Permutations-Invarianten | erledigt | tests/test_gates_spec.py:280 |
| Buchhaltung ln(Ende/Start) | erledigt | tests/test_engine.py:117 |
| Null-Test (mehrere Seeds) | erledigt | tests/test_gates_spec.py:739 |
| Plant-Test | erledigt | tests/test_gates_spec.py:785; tests/test_gates.py:493 |
| Folds überlappen nicht, OOS nicht zur Parameterwahl | erledigt | tests/test_walkforward.py:136, :263 |
| Netzwerk mit Fake-Antworten offline | erledigt | tests/test_data.py:158; tests/test_cli.py:526, :647 |
| selftest-Befehl | **in Arbeit** | strategy_desk/selftest.py (neu, noch nicht eingetragen), CLI noch Platzhalter |
| pytest grün | erledigt | 1582 passed |

## §12 Ehrlicher Vertrag

| Punkt | Status | Beleg |
|---|---|---|
| Dashboard-Footer KANN / KANN NICHT | erledigt | dashboard.py:25-40, :994 (Wortlaut der SPEC) |
| README | **in Arbeit** | README.md:489 (wird parallel umgeschrieben) |

## §13 Typische Fehler

| Punkt | Status | Beleg |
|---|---|---|
| kein teures Modell für Routinejobs | erledigt | ideas.py:70 Sonnet als Standard |
| Modell rechnet nicht selbst | erledigt | ideas.py:282 |
| Permutationstest nicht überspringbar | erledigt | perm2 ≥ 1 Pflicht; nicht konform heißt nichts in desk.json; Hinweis „Gate 2 nicht bestehbar" |
| viele Ideen auf demselben OOS-Jahr | erledigt | oos_usage.py; Warnung „ACHTUNG Multiple Testing" |
| nicht direkt auf volle Größe | erledigt | promote nur eine Stufe; tests/test_promote.py:244 |

## Anhang A – Fertig-Kriterien

| Phase | Kriterium | Status | Beleg |
|---|---|---|---|
| 1 | fetch/registry laufen, offline-Tests grün | erledigt | tests/test_data.py, tests/test_registry.py |
| 2 | Buchhaltungstest grün, backtest läuft | erledigt | Lauf ok |
| 3 | Kausalität je Template grün | erledigt | tests/test_templates_spec.py |
| 4a | Null- und Plant-Test grün | erledigt | tests/test_gates_spec.py |
| 4b | Folds überlappungsfrei, Gate 4 läuft | erledigt | Lauf: Gate 4 p = 0.0196 |
| 5 | Dashboard öffnet, alle Gates sichtbar | erledigt | Gates 1–4 mit p-Werten im HTML |
| 6 | nightly auf Synthetic läuft durch | erledigt | Exit-Code 0 |
| 7a | Tick idempotent, Limits greifen | erledigt | Lauf und Tests |
| 7b | Stufen nur per `--approve` | erledigt | Lauf und tests/test_promote.py |
| 8 | alle Tests grün, Befehle dokumentiert | **in Arbeit** | pytest grün; selftest und README laufen parallel |

## Hinweise (keine Mängel)
- Hilfe-Beispiel `backtest … --params fast=20 mult=3` (EMA 20/60). Das Artikelbeispiel EMA 20/50 wäre `mult=2.5`.
- Unter KILL meldet `promote` die Sperre; die Exit-Codes wurden nicht im Einzelnen geprüft.


Related: [SPEC-Text](SPEC-Text.md)
