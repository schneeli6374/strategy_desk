---
title: Vertrag Phase 8
tags: [strategy_desk, vertrag]
---

# Phase 8 - Vertrag (verbindlich fuer alle Sub-Agents)

Repo: /home/user/strategy_desk, Branch phase-8 (NICHT committen/pushen, das macht der Koordinator). Token-sparsam arbeiten (Nutzungslimit).
SPEC: /tmp/claude-0/-home-user-strategy-desk/69b3f055-0672-5d40-a484-90a10bbacf65/scratchpad/spec.txt -> §0-§13 und "Anhang A/B". Phasenplan-Anforderungen Phase 8 (zusaetzlich): 6 Pflichttests gruen per pytest UND per Befehl selftest (selftest muss ohne pytest laufen, z. B. a-Shell); Null-/Plant-Test standardmaessig mit reduzierten Permutationen (selftest in wenigen Minuten), `selftest --full` volle Version; Gesamtcheck §0-§13 (erledigt/fehlt); README.md (Installation pip install -r requirements.txt, je Befehl ein Beispiel, Ordnerstruktur, bekannte Grenzen: Hyperliquid nur ~5000 Kerzen, Funding/Slippage als Naeherung, vereinfachte Liquidation; Ehrlicher Vertrag aus SPEC §12; Hinweise Windows und a-Shell); Abgabe: Liste aller Dateien, Testergebnis, Befehle (a) Selbsttest, (b) Demo auf Synthetic mit reduzierten Permutationen, (c) echter Nachtlauf mit 3 Coins.

## Regeln §0
Nur numpy/pandas/requests (pytest nur fuer die pytest-Suite; selftest darf pytest NICHT importieren). ASCII-Konsole, UTF-8, pathlib, deterministisch (feste Seeds), kein Netz im selftest. Py3.13/pandas 3.0 UND Py3.10/pandas 1.5 (Gegentest /tmp/claude-0/-home-user/69b3f055-0672-5d40-a484-90a10bbacf65/scratchpad/review/venv310/bin/python, danach `find /home/user/strategy_desk -name "*cpython-310*" -delete`).

## Die 6 Pflichttests (SPEC §11) - Zuordnung zu bestehendem Code
1. Kausalitaet: Positionen auf bars[:k] == erste k Positionen der vollen Serie, fuer JEDES Template (strategies.names()), mehrere k inkl. Warm-up-Grenze, Standard- und Rand-Parameter. (Vorbild: tests/test_strategies.py, tests/test_templates_spec.py)
2. Permutations-Invarianten (SPEC §6): gleicher Start-/Endpreis, Bars vor start unveraendert, high>=max(o,c), low<=min(o,c), Multimengen der Komponenten (gleicher Mittelwert/Std der Komponenten-Returns), Mittelwert der Close-Returns gleich. (Vorbild: tests/test_permute.py)
3. Buchhaltung: konstante Long-Position ohne Kosten = exakt ln(End/Start) (rel 1e-12, mehrere Serien), Short = -ln. (Vorbild: tests/test_engine.py)
4. Null-Test: reiner Zufallsmarkt (make_synthetic edge=None), mehrere Seeds, Gate 2 liefert keine systematisch kleinen p-Werte (Falsch-Positiv-Rate nahe alpha). Reduziert: z. B. 12 Seeds x 49 Permutationen, schnelles Template (tsmom), alpha fuer den Test 0.05, Kriterium wie tests/test_gates_spec.py::test_null_gate2_no_systematic_small_p_values (statistisch begruendet, Grenze so, dass eine korrekte Implementierung nur mit ~1-2 % Wahrscheinlichkeit scheitert); --full: z. B. 40 Seeds x 199 Permutationen.
5. Plant-Test: make_synthetic mit eingepflanztem Trend (edge ~0.75), passende Strategie (tsmom/donchian) besteht Gate 2 (p <= 0.02) in der grossen Mehrheit der Seeds. Reduziert z. B. 6 Seeds x 99 Permutationen; --full z. B. 12 Seeds x 199.
6. Walk-forward-Folds ueberlappen nicht; OOS-Daten werden nie zur Parameterwahl derselben Fold benutzt (Bars >= b_k veraendern -> Wahl der Fold k unveraendert). (Vorbild: tests/test_walkforward.py, tests/test_wf_spec.py)

## Modul selftest.py (Sub-Agent "Selftest")
- `run_selftest(full=False, log=print, seed=...) -> SelftestResult` mit je Test: name, passed, seconds, detail (ASCII, Zahlen), plus gesamt passed/exit_code. Jeder der 6 Tests als eigene Funktion `check_causality(full)`, `check_permutation(full)`, `check_accounting(full)`, `check_null(full)`, `check_plant(full)`, `check_walkforward(full)`; Fehler in einem Test (Exception) -> Test "FEHLER: ..." und weiter mit den anderen.
- Laeuft komplett im Speicher (keine Dateien schreiben ausser optional nichts), kein Netz, nur Phase-1..7-Module + numpy/pandas. Laufzeit Standard <= ~3 Minuten auf 1 Kern (messen und berichten), --full darf deutlich laenger dauern (Hinweis mit grober Zeit vorab ausgeben).
- Ausgabe ASCII: je Test eine Zeile "[OK] 1 Kausalitaet (5 Templates, 312 Pruefungen) 2.1 s" bzw. "[FEHLT]"; am Ende Zusammenfassung "6/6 bestanden" und Exit 0, sonst 1.
- cli.py: selftest aus PLACEHOLDERS entfernen (danach ist PLACEHOLDERS leer - Code, der PLACEHOLDERS nutzt, muss damit klarkommen), cmd_selftest, Flag --full (gibt es schon), Hilfe mit Beispielen `python -m strategy_desk selftest` und `python -m strategy_desk selftest --full`, Hinweis "laeuft ohne pytest (auch iPad/a-Shell)".
- pytest-Seite: tests/test_selftest.py ruft jede check_*-Funktion (reduziert) auf und prueft passed; zusaetzlich ein Test, dass strategy_desk.selftest pytest nicht importiert (Subprozess mit `-c "import sys; import strategy_desk.selftest, strategy_desk.cli; assert 'pytest' not in sys.modules"`), und ein Subprozess-Lauf `python -m strategy_desk selftest` mit Exit 0 (darf etwas dauern; ggf. als eigener Test).
- Bestehende Tests, die selftest als Platzhalter erwarten (tests/test_cli.py: test_placeholder_phases, test_subprocess_placeholder_exit_code, test_placeholder_flags_exist o. ae.), sinnvoll anpassen.

## SPEC-Abgleich (Sub-Agent "SPEC-Abgleich", nur lesen)
- Jede Zeile/Aussage von SPEC §0-§13 + Anhang A Fertig-Kriterien als Checkliste: erledigt (Datei:Zeile oder Befehl als Beleg) / fehlt / Abweichung (mit Begruendung, ob bewusst dokumentiert). Auch pruefen: alle Befehle aus §10 vorhanden und ohne Platzhalter (selftest wird parallel gebaut - als "in Arbeit" markieren), jede Hilfe mit Beispielaufruf, alle Flags aus §10.
- Ergebnis als Markdown-Datei /tmp/claude-0/-home-user-strategy-desk/69b3f055-0672-5d40-a484-90a10bbacf65/scratchpad/spec_check.md + kurzer Bericht. KEINE Repo-Dateien aendern.

## README.md (Sub-Agent "README")
- Ersetzt das bisherige README.md im Repo-Root komplett (Deutsch, Markdown, UTF-8; Umlaute erlaubt). Inhalt laut Phasenplan oben; ausserdem: Kurzbeschreibung (Zweck: zufaellig gute Strategien toeten), Schnellstart (Installation, selftest, Demo), Tagesablauf (nightly 21:00, paper-tick stuendlich, recheck woechentlich, status, promote), alle 12 Befehle mit je einem Beispiel und kurzer Erklaerung (aus `python -m strategy_desk <befehl> -h` abgeleitet - die Beispiele muessen mit dem echten Parser funktionieren), wichtigste Einstellungen und `--set`, Umgebungsvariablen (ANTHROPIC_API_KEY, DESK_MODEL, STRATEGY_DESK_PYTHON), Ordnerstruktur (Repo + data/ results/ state/ logs/ mit den wichtigsten Dateien: desk.json, paper/, KILL, oos_usage.json, ideas_latest.json, registry.json), die 4 Gates in einfachen Worten, Promotion-Pfad, Scheduler (Windows schtasks, cron, iPad Kurzbefehle), bekannte Grenzen (inkl. Hyperliquid ~5000 Kerzen, Naeherungen, vereinfachte Liquidation nur am Close, kein Echtgeld, keine Gewaehr), Ehrlicher Vertrag aus SPEC §12 woertlich, "Kein Finanzrat".
- Pruefe jedes Befehlsbeispiel mit dem echten Parser (z. B. kleines Skript, das jede Beispielzeile mit cli.build_parser().parse_args(shlex.split(...)) parst) und die Synthetic-Demo-Befehle einmal echt mit `--root <tmp>`. Den selftest-Befehl beschreiben, auch wenn er parallel gebaut wird (Flags: --full).
- Besitzt NUR README.md (und ggf. ein Hilfsskript im Scratchpad).


Related: [Phasen-Uebersicht](../Phasen-Uebersicht.md), [SPEC-Text](../Spec/SPEC-Text.md)
