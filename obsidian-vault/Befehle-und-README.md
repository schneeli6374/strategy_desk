---
title: Befehle und README
tags: [strategy_desk, doku]
---

# strategy_desk

24/7 Strategy Research Desk mit 4-Gate-Validierung für Krypto-Perpetuals (Hyperliquid).

Der Desk erforscht nachts automatisch Handelsideen und schickt jede Idee durch 4 Gates, bevor sie
Paper-Trading erreicht. Ziel ist **nicht**, Strategien zu finden, sondern zufällig gute (overfittete)
Strategien zu **töten**. Eine deterministische Engine rechnet jeden Backtest (gleicher Input = gleiches
Ergebnis); ein Sprachmodell darf höchstens Ideen vorschlagen, rechnet aber nie selbst Sharpe, Return
oder Slippage.

Nur Paper-Trading – es gibt keine echte Order-Ausführung. **Kein Finanzrat.**

Verbindliche Spezifikation: `SPEC.pdf` (§0–§13, Phasenplan in Anhang A). Bei Widerspruch gilt die SPEC.

---

## Inhalt

1. [Schnellstart](#schnellstart)
2. [Tagesablauf](#tagesablauf)
3. [Alle Befehle](#alle-befehle)
4. [Einstellungen und `--set`](#einstellungen-und---set)
5. [Umgebungsvariablen](#umgebungsvariablen)
6. [Ordnerstruktur](#ordnerstruktur)
7. [Die 4 Gates in einfachen Worten](#die-4-gates-in-einfachen-worten)
8. [Promotion-Pfad und Risikoschicht](#promotion-pfad-und-risikoschicht)
9. [Scheduler (Windows, cron, iPad)](#scheduler-windows-cron-ipad)
10. [Hinweise für Windows und a-Shell (iPad)](#hinweise-für-windows-und-a-shell-ipad)
11. [Tests](#tests)
12. [Bekannte Grenzen](#bekannte-grenzen)
13. [Ehrlicher Vertrag](#ehrlicher-vertrag)

---

## Schnellstart

Voraussetzung: Python 3.10 oder neuer. Abhängigkeiten sind nur `numpy`, `pandas`, `requests`
(`pytest` steht zusätzlich in `requirements.txt`, wird aber nur für die pytest-Suite gebraucht).

```
pip install -r requirements.txt
```

**(a) Selbsttest** – prüft die 6 Pflichttests aus SPEC §11 (Kausalität, Permutations-Invarianten,
Buchhaltung, Null-Test, Plant-Test, Walk-forward ohne Überlappung). Läuft ohne pytest und ohne Netz;
die Standardversion (reduzierte Permutationen) dauert am PC etwa 15 s (auf dem iPad länger), `--full`
ist die volle, langsamere Version (am PC unter 1 Minute):

```
python -m strategy_desk selftest
python -m strategy_desk selftest --full
```

**(b) Demo auf synthetischen Daten** (kein Netz nötig, reduzierte Permutationen, je wenige Sekunden):

```
python -m strategy_desk research --source synthetic --synthetic 0.5 --train-days 365 --set gates.wf_min_days=90 --perm2 100 --perm4 100
python -m strategy_desk nightly --source synthetic --synthetic 0.5 --perm2 100 --perm4 50 --ideas 3 --allow-nonspec
python -m strategy_desk paper-tick
python -m strategy_desk status
```

`--synthetic 0.5` erzeugt einen Zufallsmarkt mit eingepflanztem Trend-Edge 0.5 (`--synthetic 0` =
reiner Zufall). Die Ergebnisse landen in `results/<UTC-Datum>/` (`dashboard.html` im Browser öffnen,
`brief.md` ist der Morgen-Brief). Weil weniger Permutationen als in der SPEC laufen, markiert der Desk
solche Läufe als „nicht SPEC-konform“; `nightly` trägt Überlebende nur wegen `--allow-nonspec` in
`state/desk.json` ein (nur für Tests/Demo). Wer die Demo nicht im Projektordner haben will, hängt an
jeden Befehl `--root <ordner>` an.

**(c) Echter Nachtlauf mit 3 Coins** (braucht Netz zu Binance und Hyperliquid; SPEC-Einstellungen:
1000 Permutationen in Gate 2, 200 in Gate 4 – Gate 4 ist langsam, vor dem Schlafen starten):

```
python -m strategy_desk registry
python -m strategy_desk nightly --symbols BTC ETH SOL --tf 4h
```

Mit `--workers N` laufen die Permutationen in N Prozessen (gleiche Zahlen wie mit `--workers 1`).

---

## Tagesablauf

| Wann | Befehl | Was passiert |
|---|---|---|
| täglich 21:00 | `nightly` | Registry → Daten → Ideen → Gates 1–4 → Dashboard/Brief → Überlebende als `paper` in `state/desk.json` |
| stündlich | `paper-tick` | bucht alle neuen geschlossenen Bars aller aktiven Strategien (nur Paper), prüft Risiko-Regeln und Drift-Kill |
| wöchentlich (So 20:00) | `recheck` | Gate 3 + 4 auf den neuesten Daten für jede aktive Strategie; Durchfall → zurück ins Labor |
| bei Bedarf | `status` | Tabelle aller Strategien (nur lesend) |
| von Hand | `promote` | genau eine Stufe höher, nie automatisch; Echtgeld-Stufen nur mit `--approve` (reine Buchhaltung) |
| Notfall | `kill` / `unkill` | Kill-Switch `state/KILL` setzen bzw. entfernen |

Die Zeiten sind die Vorschläge der eingebauten Scheduler-Hilfe (`--scheduler`, siehe unten).

---

## Alle Befehle

Aufbau: `python -m strategy_desk <befehl> [optionen]`. Jeder Befehl hat eine Hilfe mit Beispielen:
`python -m strategy_desk <befehl> -h`. Alle Befehle kennen `--root ORDNER` (Projektordner für
`data/ state/ results/ logs/`, Standard: der Ordner, der das Paket `strategy_desk/` enthält) und
`--set FELD=WERT` (beliebige Einstellung überschreiben, mehrfach möglich).

Gemeinsame Datenoptionen (`fetch`, `backtest`, `research`, `nightly`):
`--symbols` (Standard BTC), `--tf` (15m 30m 1h 2h 4h 8h 12h 1d, Standard 4h),
`--source` (binance_perp [Standard], binance_spot, hyperliquid, csv, synthetic), `--synthetic EDGE`,
`--seed` (für synthetic, Standard 42), `--csv DATEI` (Spalten t,o,h,l,c), `--refresh` (Cache ignorieren).

Forschungsoptionen (`research`, `nightly`, `recheck`): `--train-days` (Standard 1460),
`--perm2` (Standard 1000), `--perm4` (Standard 200), `--workers` (Standard 1).

### registry – Ticker-Registry

Baut die Schnittmenge Hyperliquid-Universe (ohne delistete) × Binance-USDT-Perpetuals auf und speichert
sie in `state/registry.json`. Mapping beachtet Kilo-Ticker (z. B. HL `kPEPE` → Binance `1000PEPEUSDT`).
`--show` zeigt die gespeicherte Registry offline, `--check SYMBOL` prüft offline (Exit 0 = auf beiden
Börsen, 1 = nein).

`backtest`, `research` und `nightly` prüfen bei echten Quellen (binance_perp, binance_spot, hyperliquid)
vor jedem Lauf, ob das Symbol in der Registry steht (SPEC §2); sonst wird es übersprungen und als
`FEHLER` gemeldet. Ohne gespeicherte Registry heißt es „zuerst: python -m strategy_desk registry“. Nur für
Experimente abschaltbar mit `--set registry.check=false`. Synthetic- und CSV-Daten werden nicht geprüft.
`fetch` gibt in diesem Fall nur eine `WARNUNG` aus und lädt trotzdem.

```
python -m strategy_desk registry
python -m strategy_desk registry --check kPEPE
```

### fetch – Kerzen laden

Lädt Kerzen in den CSV-Cache unter `data/` (12 h gültig, inkrementelles Nachladen, unfertige letzte
Kerze wird entfernt).

```
python -m strategy_desk fetch --symbols BTC ETH --tf 4h --source binance_perp
```

### backtest – Lab-Backtest

Equity-Backtest einer Strategie mit Fees, Slippage und Funding. Ausgabe: Gesamtreturn, Max-Drawdown,
Win-Rate, Sharpe, Profit Factor, geschlossene Trades, gezahlte Fees. Optionen: `--strategy`
(`hold` [Standard, immer long] oder ein Template), `--params K=V ...` (fehlende = Standardwert),
`--capital` (1000), `--leverage` (2), `--size` (0.95 des freien Kapitals), `--months` (letzte 12 Monate).

```
python -m strategy_desk backtest --symbols BTC --tf 4h --strategy ema_cross --params fast=20 mult=2.5
```

Templates und Parameter-Gitter (aus `backtest -h`):

| Template | Logik | Achsen (Standard) |
|---|---|---|
| `ema_cross` | Long/Short-Flip bei Kreuzung EMA(fast)/EMA(slow), slow = fast·mult | fast 5…50 (20), mult 1.5…5.0 (2.5) |
| `donchian` | Breakout über Hoch/unter Tief der letzten n Bars, Zustand halten | n 10…150 (55) |
| `rsi_revert` | Long bei RSI < thr, Short bei RSI > 100−thr, Ausstieg bei 50 | n 7…28 (14), thr 15…35 (30) |
| `zscore_revert` | Long bei z < −z, Short bei z > z, Ausstieg bei 0 | n 10…120 (20), z 1.0…3.0 (2.0) |
| `tsmom` | Vorzeichen des n-Bar-Returns | n 5…250 (50) |

### research – eine Idee durch die 4 Gates

Schickt jedes gewählte Template (`--strategy tsmom` oder Komma-Liste, Standard: alle 5) je Symbol durch
Gate 1–4, Abbruch beim ersten Durchfall. `--objective pf|sharpe` (Standard pf). Schreibt
`results/<UTC-Datum>/results.jsonl` (wird nur angehängt), `dashboard.html` und `brief.md`.
`--rebuild PFAD` erzeugt Dashboard und Brief aus einer vorhandenen `results.jsonl` neu, ohne zu rechnen
(`--run-id ID` wählt einen früheren Lauf). Dashboard und Brief zeigen immer den letzten Lauf des Tages,
auch wenn er fehlschlug (z. B. Registry fehlt); frühere Läufe bleiben in `results.jsonl` und lassen sich
mit `--rebuild … --run-id ID` wiederherstellen.

```
python -m strategy_desk research --symbols BTC --tf 4h --perm2 1000 --perm4 200 --workers 4
python -m strategy_desk research --rebuild results/2026-12-02/results.jsonl
```

### nightly – Nachtlauf

Feste Reihenfolge: Registry auffrischen → Symbole prüfen → Daten nachladen → Ideen erzeugen
(`--ideas N`, Standard 10) → je Idee × Symbol Gate 1–4 → `results.jsonl` + Dashboard + Brief →
Überlebende in `state/desk.json` mit Stufe `paper`. Nicht SPEC-konforme Läufe (z. B. `--perm2 < 1000`,
`--perm4 < 200`, `--train-days ≠ 1460`) tragen nichts in `desk.json` ein, außer mit `--allow-nonspec`.
`--no-registry` benutzt die gespeicherte Registry, `--show-ideas` zeigt nur die Ideenliste (speichert
`state/ideas_latest.json`, keine Gates), `--scheduler` zeigt die Scheduler-Befehle.

```
python -m strategy_desk nightly --symbols BTC ETH SOL --tf 4h
python -m strategy_desk nightly --show-ideas
```

### paper-tick – Paper-Engine

Bucht für jede aktive Strategie (Stufe paper/match/live_small/full – alle nur als Paper) alle neuen
geschlossenen Bars: Fills zum Close inkl. Fee/Slippage, Funding, Risiko-Regeln, Re-Optimierung alle 30
Tage, Drift-Kill. Idempotent (jede Bar genau einmal), deshalb beliebig oft aufrufbar. Eine neue
Strategie bekommt beim ersten Tick einen Ledger, ohne Rückwärts-Handel. Bei `state/KILL` wird nichts
gebucht (Exit 0); der nächste Tick nach `unkill` holt die verpassten Bars nach.

```
python -m strategy_desk paper-tick
python -m strategy_desk paper-tick --scheduler
```

### promote – eine Stufe höher (oder retire)

Setzt eine Strategie genau eine Stufe höher (lab → paper → match → live_small → full); die ID steht in
der `status`-Ausgabe. `--approve` ist Pflicht für match → live_small und live_small → full,
`--retire --reason "..."` setzt endgültig auf `retired`. Exit 0 = geändert, 1 = abgelehnt (mit Gründen).

```
python -m strategy_desk promote --strategy "BTC|ema_cross|fast=10,mult=1.5"
python -m strategy_desk promote --strategy "BTC|ema_cross|fast=10,mult=1.5" --retire --reason "Edge-verfallen"
```

### recheck – wöchentlicher Re-Check

Rechnet Gate 3 + Gate 4 auf den neuesten Daten für jede aktive Strategie (oder nur `--strategy ID`).
Durchfall oder Drift-Kill → Stufe `lab`, nie nach oben. Ergebnis unter `last_recheck` in `desk.json`;
zählt nicht im OOS-Nutzungszähler.

```
python -m strategy_desk recheck
python -m strategy_desk recheck --scheduler
```

### status – Übersicht

Kopf mit Portfolio-Equity, KILL ja/nein, Tagesverlust-Sperre und offenen Positionen; darunter je
Strategie Stufe, Tage in der Stufe, Paper-PF/-Return, Drift-z und letzter Recheck (`*` = fällig). Darunter
stehen die vollen IDs für `promote --strategy`.

```
python -m strategy_desk status
```

### kill / unkill – Kill-Switch

`kill` legt `state/KILL` an (stoppt `paper-tick`, sperrt `promote`), `unkill` entfernt die Datei. Beide
schreiben eine Zeile nach `state/kill_history.jsonl`.

```
python -m strategy_desk kill --reason "Wartung"
python -m strategy_desk unkill
```

### selftest – Selbsttest

Die 6 Pflichttests aus SPEC §11 ohne pytest und ohne Netz (auch auf dem iPad in a-Shell): Kausalität,
Permutations-Invarianten, Buchhaltung, Null-Test, Plant-Test, Walk-forward-Folds. Läuft nur im Speicher
mit festen Seeds. Standard reduziert (Null-Test 40 Läufe × 99 Permutationen, Plant-Test 6 × 99; am PC
etwa 15 s), `--full` mit 60 × 199 bzw. 12 × 199 (am PC unter 1 Minute, auf dem iPad mehrere Minuten).
Ausgabe je Test `[OK]` oder `[FEHLT]`, am Ende `6/6 bestanden`; Exit-Code 0 = alle bestanden, sonst 1.

```
python -m strategy_desk selftest
python -m strategy_desk selftest --full
```

---

## Einstellungen und `--set`

Alle Einstellungen stehen als Dataclasses in `strategy_desk/config.py` und lassen sich mit
`--set BEREICH.FELD=WERT` überschreiben (mehrfach möglich). Der Wert wird in den Typ des Standardwerts
umgewandelt; Listen als Komma-Liste, Wahrheitswerte als `true`/`false`, Zuordnungen als
`NAME:WERT,NAME:WERT` (z. B. `--set registry.overrides=kPEPE:1000PEPEUSDT`).

| Feld | Standard | Bedeutung |
|---|---|---|
| `data.cache_hours` | 12 | Gültigkeit des CSV-Caches in Stunden |
| `data.history_start` | 2019-01-01 | frühester Abrufzeitpunkt (UTC) |
| `data.synthetic_bars` | 12000 | Länge des synthetischen Markts (12000 × 4h ≈ 5,5 Jahre) |
| `net.timeout` / `net.retries` | 20 s / 4 | Netz-Timeout und Wiederholungen |
| `engine.fee_bp` / `engine.slippage_bp` | 4.5 / 2.0 | Fee und Slippage je Seite in Basispunkten |
| `engine.funding_bp_8h` | 1.0 | Funding je 8 h in bp (Long zahlt, Short erhält), skaliert mit der Bar-Länge |
| `engine.objective` | pf | Optimierungsziel (`pf` oder `sharpe`, auch per `--objective`) |
| `sweep.min_frac_pf_gt_1` / `sweep.min_plateau_ratio` | 0.5 / 0.6 | Plateau-Check |
| `gates.g1_min_pf` / `g1_min_sharpe` / `g1_min_trades` | 1.15 / 0.8 / 30 | Gate 1 Untergrenzen |
| `gates.g1_max_pf` / `g1_max_sharpe` | 3.0 / 4.0 | Gate 1 „verdächtig perfekt“ |
| `gates.g2_alpha` | 0.01 | Gate 2: p < 1 % |
| `gates.wf_min_days` | 365 | Walk-forward-Bereich mindestens 1 Jahr |
| `gates.wf_step_days` | 30 | OOS-Schritt je Fold in Tagen |
| `gates.g3_min_pf` / `g3_min_sharpe` / `g3_min_profitable_folds` | 1.10 / 0.5 / 0.5 | Gate 3 |
| `gates.g4_alpha_short` / `g4_alpha_long` / `g4_long_oos_days` | 0.05 / 0.01 / 730 | Gate 4 |
| `gates.seed` / `gates.seed4` | 12345 / 54321 | Basis-Seeds der Permutationen (Seed = Basis + Index) |
| `paper.capital` | 10000 | gemeinsames Paper-Kapital |
| `paper.risk_frac_capital` | 0.10 | Anteil Kapital je Trade |
| `paper.max_risk_per_trade` / `paper.worst_case_move` | 0.01 / 0.05 | max. 1 % Risiko bei 5 % Worst-Case-Bewegung |
| `paper.max_daily_loss` | 0.03 | Tagesverlust-Grenze |
| `paper.max_open_positions` | 5 | über alle Strategien |
| `paper.reopt_days` / `paper.reopt_lookback_days` | 30 / 1460 | Re-Optimierung alle 30 Tage auf 4 Jahren |
| `paper.drift_z_kill` / `paper.drift_dd_factor` | −3.0 / 1.5 | Drift-Kill |
| `promo.paper_min_days` / `promo.match_min_drift_z` | 14 / −2.0 | paper → match |
| `promo.live_small_min_days` | 28 | live_small → full |
| `promo.recheck_days` | 7 | Recheck gilt danach als fällig |
| `workers`, `train_days`, `perm2`, `perm4` | 1, 1460, 1000, 200 | auch per `--workers` usw. |

Beispiel:

```
python -m strategy_desk backtest --symbols BTC --strategy donchian --params n=55 --set engine.fee_bp=5 --set engine.slippage_bp=3
```

---

## Umgebungsvariablen

| Variable | Wirkung |
|---|---|
| `ANTHROPIC_API_KEY` | Schlüssel für die Anthropic-Messages-API (Ideen-Modul, per `requests`, kein SDK). Ohne Key: eingebaute Ideenliste (10 Ideen mit denselben Feldern), kein Netzaufruf. |
| `DESK_MODEL` | Modell für die Ideen (ohne Angabe: `claude-sonnet-5-5`). |
| `STRATEGY_DESK_PYTHON` | Python-Befehl für die Wrapper-Skripte `run_*.bat` / `run_*.sh` (Standard `python` bzw. `python3`). |

Keys gehören nie in den Code oder in Dateien im Repo, nur in Umgebungsvariablen.

---

## Ordnerstruktur

```
strategy_desk/               Repo-Root (= Standard für --root)
  README.md                  diese Datei
  SPEC.pdf                   verbindliche Spezifikation
  PROMPT_strategy_desk.md    Gesamt-Prompt (Textfassung der SPEC)
  requirements.txt           numpy, pandas, requests (+ pytest für die Testsuite)
  run_nightly.bat / .sh      Wrapper Nachtlauf (Log nach logs/)
  run_paper_tick.bat / .sh   Wrapper Paper-Tick
  run_recheck.bat / .sh      Wrapper Re-Check
  strategy_desk/             Python-Paket
    cli.py                   Befehle und Hilfetexte
    config.py                alle Einstellungen (Dataclasses)
    data.py net.py           Datenquellen, Cache, Netz (Retries, Rate-Limit)
    registry.py symbols.py   Ticker-Registry Hyperliquid x Binance
    engine.py metrics.py     Per-Bar-Returns, Kosten, Funding, Kennzahlen
    indicators.py            kausale Indikatoren
    strategies/              Templates (ema_cross, donchian, rsi_revert, zscore_revert, tsmom)
    lab.py                   Lab-Backtest (Equity-Schleife)
    sweep.py                 Parameter-Sweep und Plateau
    permute.py               Bar-Permutation
    split.py walkforward.py  Datenaufteilung, Walk-forward
    gates.py                 die 4 Gates
    research.py nightly.py   Befehle research und nightly
    ideas.py                 Ideen-Modul (API oder eingebaute Liste)
    oos_usage.py             OOS-Nutzungszähler (Multiple Testing)
    report.py dashboard.py brief.py   results.jsonl, dashboard.html, brief.md
    paper.py risk.py drift.py         Paper-Engine, Risiko-Regeln, Drift-Kill
    promote.py recheck.py status.py   Promotion, Re-Check, Status
    live.py                  leere Live-Schnittstelle (wirft immer einen Fehler)
    scheduler.py             Text für schtasks / cron / a-Shell
    selftest.py              Selbsttest (6 Pflichttests ohne pytest)
  tests/                     pytest-Suite

data/                        CSV-Cache: <quelle>_<SYMBOL>_<tf>.csv
results/<UTC-Datum>/         results.jsonl (nur angehängt), dashboard.html, brief.md
state/
  desk.json                  alle Strategien mit Stufe, Historie, last_recheck
  registry.json              Ticker-Registry
  oos_usage.json             OOS-Nutzungszähler je Walk-forward-Fenster
  ideas_latest.json          letzte Ideenliste (nightly --show-ideas)
  KILL                       Kill-Switch (existiert = alles gestoppt)
  kill_history.jsonl         Protokoll von kill/unkill
  paper/                     Ledger je Strategie (<id>-<hash>.json), portfolio.json,
                             archive/ (archivierte Ledger), journal.json (nur während eines Ticks)
logs/                        nightly_<YYYY-MM-DD>.log, paper_tick_<...>.log, recheck_<...>.log
```

`data/`, `results/`, `state/` und `logs/` werden automatisch angelegt und sind per `.gitignore` vom Repo
ausgeschlossen.

---

## Die 4 Gates in einfachen Worten

Die Daten werden aufgeteilt: die ersten `--train-days` (1460 Tage = 4 Jahre) sind das
Entwicklungsfenster für Gate 1 + 2, alles danach ist der Walk-forward-Bereich für Gate 3 + 4 (mindestens
1 Jahr, sonst `insufficient_data`). Gate 1 + 2 sehen den Walk-forward-Bereich nie. Die Reihenfolge ist
fest; beim ersten Durchfall ist Schluss und der Grund wird geloggt.

1. **In-sample-Exzellenz** – Parameter-Sweep auf dem Entwicklungsfenster; gewählt wird die Mitte des
   Plateaus, nicht die Spitze. Bestanden bei PF ≥ 1,15, Sharpe ≥ 0,8, ≥ 30 Trades und Plateau ok – aber
   nicht „verdächtig perfekt“ (PF ≤ 3,0, Sharpe ≤ 4,0).
2. **Permutationstest** – die Bars des Entwicklungsfensters werden 1000-mal zufällig neu gemischt und auf
   jeder Version wird komplett neu optimiert. Wenn das Rauschen genauso gut abschneidet, war nie ein
   Edge da. Bestanden bei p < 1 %, mit p = (1 + #{perm ≥ real}) / (1 + n_perm).
3. **Walk-forward** – auf den letzten 4 Jahren optimieren, die nächsten 30 Tage handeln, weiterrollen;
   die Out-of-sample-Stücke werden aneinandergehängt. Bestanden bei PF ≥ 1,10, Sharpe ≥ 0,5,
   Gesamtreturn > 0 und ≥ 50 % profitablen Folds.
4. **Walk-forward-Permutation** – nur die Daten nach dem ersten Fenster werden permutiert (≥ 200
   Versionen) und auf jeder läuft der komplette Walk-forward. Bestanden bei p < 5 % (OOS < 2 Jahre)
   bzw. p < 1 % (OOS ≥ 2 Jahre). Gate 4 ist langsam und zeigt Fortschritt und Restzeit.

Jede Idee, die Gate 3 erreicht, zählt im OOS-Nutzungszähler `state/oos_usage.json`; ab 2 Ideen auf
demselben Out-of-sample-Fenster gibt es eine Warnung (Multiple Testing).

---

## Promotion-Pfad und Risikoschicht

```
lab -> paper -> match -> live_small -> full        (+ retired, endgültig)
```

- **paper**: `nightly` trägt Überlebende aller 4 Gates mit Stufe `paper` ein. Jeder Trade wird im Ledger
  geloggt.
- **paper → match**: ≥ 14 Tage Paper, ≥ 1 Trade, ≥ 20 Paper-Returns, Drift-z ≥ −2 und Paper-Drawdown
  höchstens 1,5 × Walk-forward-Drawdown.
- **match → live_small** und **live_small → full**: nur mit `--approve`; full frühestens nach 28 Tagen
  live_small. Das ist reine Buchhaltung – Echtgeld-Handel ist nicht Teil dieses Projekts, auch diese
  Stufen werden nur als Paper gebucht.
- **lab → paper**: nur nach einer neuen Bestätigung durch `nightly`.
- Es geht nie automatisch nach oben; `recheck` und Drift-Kill stufen nur nach unten. Bei aktivem KILL
  wird jede Beförderung abgelehnt.

Risiko-Regeln (bei jedem `paper-tick` geprüft): 10 % des Kapitals je Trade, aber höchstens 1 % Risiko
bei angenommener 5 %-Worst-Case-Bewegung (es gilt das Kleinere); max. Tagesverlust 3 % (Positionen
schließen, bis zum nächsten UTC-Tag flat); max. 5 offene Positionen über alle Strategien; Kill-Switch
`state/KILL`. Drift-Kill: z = (Mittel Paper-Bar-Returns − WF-Mittel) / (WF-Std/√n); bei z < −3 oder
Paper-Drawdown > 1,5 × WF-Drawdown wird die Strategie gestoppt.

---

## Scheduler (Windows, cron, iPad)

Der Desk richtet nichts selbst ein, sondern zeigt die Befehle zum Kopieren an (Pfade mit Leerzeichen
werden richtig gequotet):

```
python -m strategy_desk nightly --scheduler
python -m strategy_desk paper-tick --scheduler
python -m strategy_desk recheck --scheduler
```

| Job | Windows (schtasks) | cron | Wrapper |
|---|---|---|---|
| Nachtlauf | täglich 21:00 (`/SC DAILY /ST 21:00`) | `0 21 * * *` | `run_nightly.bat` / `run_nightly.sh` |
| Paper-Tick | stündlich (`/SC HOURLY`) | `5 * * * *` (hh:05) | `run_paper_tick.bat` / `run_paper_tick.sh` |
| Re-Check | sonntags 20:00 (`/SC WEEKLY /D SUN /ST 20:00`) | `0 20 * * 0` | `run_recheck.bat` / `run_recheck.sh` |

Die Wrapper wechseln in den Projektordner, hängen stdout+stderr an `logs/<job>_<YYYY-MM-DD>.log` an
(Kopf/Fuß mit Zeitstempel und Exit-Code) und reichen den Exit-Code durch. Die Logs liegen immer im
`logs/`-Ordner des Repos, auch wenn `--root` übergeben wird. Optionen werden an den Befehl
weitergegeben, z. B. `sh run_nightly.sh --symbols BTC ETH SOL --tf 4h`.

- **Windows**: Befehle in `cmd.exe` ausführen; der PC muss an sein und darf nicht im Ruhezustand sein
  (Standard: Aufgabe läuft nur bei Anmeldung).
- **Linux/macOS**: Zeile mit `crontab -e` eintragen; cron hat einen kurzen PATH, ggf.
  `STRATEGY_DESK_PYTHON=/pfad/zu/python3` setzen.
- **iPad (a-Shell)**: a-Shell hat kein cron. In der iOS-App „Kurzbefehle“ eine Automation (z. B.
  „Tageszeit“) anlegen und als Aktion den a-Shell-Kurzbefehl „Execute Command“ mit
  `cd '<projektordner>' && sh run_nightly.sh` nutzen (analog `run_paper_tick.sh`, `run_recheck.sh`).
  Das iPad muss entsperrt bzw. a-Shell aktiv sein; lange Gate-4-Läufe besser am PC.

---

## Hinweise für Windows und a-Shell (iPad)

- Konsolenausgaben sind reines ASCII, Dateien UTF-8; alle Pfade laufen über `pathlib`.
- `--workers 1` (Standard) funktioniert überall. Mehrere Prozesse nutzen die Startmethode „spawn“ und
  sind damit Windows-sicher.
- Windows: `run_*.bat` nutzt `python`, ein anderer Interpreter wird per `STRATEGY_DESK_PYTHON` gesetzt
  (Pfad zu `python.exe`, Leerzeichen erlaubt).
- a-Shell: die `.sh`-Wrapper sind reines POSIX-sh (Standard-Interpreter `python3`). pytest wird nicht
  gebraucht – `python -m strategy_desk selftest` prüft die Pflichttests direkt. Lange Läufe (Gate 4,
  `nightly` mit SPEC-Permutationen) besser auf dem PC.

---

## Tests

```
python -m strategy_desk selftest
python -m pytest -q
```

`selftest` enthält die 6 Pflichttests aus SPEC §11 und braucht weder pytest noch Netz. Die pytest-Suite
unter `tests/` testet zusätzlich alle Module; Netzwerk-Funktionen werden dort mit Fake-Antworten offline
geprüft. Ein echter Abruf (`fetch`, `registry`) ist ein separater manueller Test.

---

## Bekannte Grenzen

- **Hyperliquid liefert nur die letzten ca. 5000 Kerzen je Intervall.** 4 Jahre Entwicklungsfenster plus
  Walk-forward sind damit nicht möglich; Standardquelle ist deshalb `binance_perp` (Historie ab ca.
  2019/2020).
- **Funding und Slippage sind Näherungen**: Funding als konstante signierte Drift (Standard 1 bp je 8 h),
  Slippage als fester Satz je Seite (Standard 2 bp) – keine echten Funding-Raten, kein Orderbuch.
- **Vereinfachte Liquidation**: kein Maintenance-Margin-Modell; fällt die Equity auf ≤ 0, wird sie auf 0
  geklemmt und die Position geschlossen. Geprüft wird nur am Close, nicht intrabar über High/Low.
- Ausführung immer zum Close der Signal-Bar; Positionen nur +1/0/−1.
- **Kein Echtgeld**: es gibt keine Order-Ausführung, `live.py` ist eine leere Schnittstelle mit klarer
  Fehlermeldung. Die Stufen live_small/full sind nur Buchhaltung.
- Synthetische Daten sind ein Zufallsmarkt zum Testen, kein echter Markt.
- Läufe mit weniger Permutationen als in der SPEC (z. B. die Demo) sind nur Probeläufe.
- **Keine Gewähr**: Ergebnisse aus Backtests und Paper-Trading sagen nichts Sicheres über die Zukunft.

---

## Ehrlicher Vertrag

(SPEC §12, wörtlich)

| Das System KANN | Das System KANN NICHT |
|---|---|
| nächtlich Ideen testen; realistische Backtests mit Kosten; Parameter-Sweeps planen; Zufallstreffer per Permutation entlarven; jedes Urteil erklären; Strategien bis ins Paper-Trading führen | Profit garantieren; aus einer schwachen Idee einen Edge machen; benutzte Out-of-sample-Daten wieder „frisch“ machen; Ticker außerhalb der Registry testen; Entscheidungen über Echtgeld und Risikohöhe ersetzen. Funding/Slippage sind Näherungen. Kein Finanzrat. |

---

## Kein Finanzrat

strategy_desk ist ein Forschungs- und Lernwerkzeug. Nichts in diesem Projekt – weder Backtests noch
Gates, Dashboard, Brief oder Paper-Ergebnisse – ist eine Anlage- oder Finanzberatung. Entscheidungen über
echtes Geld und Risikohöhe triffst du selbst.


Related: [Modul-Uebersicht](Code/INDEX.md), [Phasen-Uebersicht](Phasen-Uebersicht.md)
