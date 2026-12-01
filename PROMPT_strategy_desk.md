# Prompt: Baue eine „24/7 Strategy Research Desk“ (4-Gate-Validierung)

Kopiere alles unterhalb der Linie in eine neue Claude-Code-Session (Modell: das stärkste verfügbare, Effort „Xhigh“; für Routinearbeit „High“, nie „Max“).

---

Du bist mein Senior Quant-Engineer. Baue ein vollständiges Python-Projekt `strategy_desk`, das nachts automatisch Trading-Ideen für Krypto-Perpetuals (Hyperliquid) erforscht und jede Idee durch 4 Validierungs-Gates schickt, bevor sie Paper-Trading erreicht. Ziel ist nicht, Strategien zu finden, sondern zufällig gute (overfittete) Strategien zu töten.

## 0. Arbeitsweise (verbindlich)
- Arbeite in Phasen (1 Daten, 2 Engine, 3 Strategien, 4 Gates, 5 Report/Dashboard, 6 Nachtlauf, 7 Paper/Risiko/Promotion, 8 Tests). Nach jeder Phase: Tests laufen lassen, mir kurz sagen was fertig ist und den **Befehl zum Ausführen** nennen.
- Nur Python 3.10+, Abhängigkeiten minimal: `numpy`, `pandas`, `requests`. Kein scipy/numba/matplotlib als Pflicht (muss auch auf Windows-PC und iPad/a-Shell laufen; Multiprocessing optional, `--workers 1` muss funktionieren; Windows-spawn-sicher mit `if __name__ == "__main__"`). Konsolenausgaben nur ASCII, Dateien UTF-8, `pathlib` statt Pfad-Strings.
- Keine API-Keys/Wallet-Keys im Code; Secrets nur über Umgebungsvariablen. **Keine echte Order-Ausführung implementieren** (nur Paper). Live-Ausführung bleibt eine leere Adapter-Schnittstelle mit klarer Fehlermeldung.
- Erfinde nie Zahlen: fehlen Daten, brich mit klarer Meldung ab.
- Alle Einstellungen in einer Config (Dataclasses), per CLI überschreibbar.

## 1. Kernprinzip: Aufgabenteilung
- **Deterministische Engine („Lab“)** rechnet jeden Backtest (gleicher Input = gleiches Ergebnis, das Modell kann Zahlen nicht „schönreden“).
- **Das Sprachmodell** plant Ideen, wählt Parameterbereiche, urteilt über Ergebnisse und erklärt sie. Es berechnet nie selbst Sharpe/Return/Slippage.
- Optionales Modul `ideas.py`: ruft die Anthropic-Messages-API per `requests` (kein SDK; Modellname über Env-Var `DESK_MODEL`, Key über `ANTHROPIC_API_KEY`) und lässt 10 Ideen als **striktes JSON** erzeugen: `template`, `edge` (1 Satz), `who_loses` (wer verliert auf der Gegenseite?), `axes` (nur Werte innerhalb erlaubter Bereiche), `symbols`. Ideen ohne konkretes `who_loses` oder mit unbekanntem Template werden verworfen und geloggt („kein nennbarer Verlierer = kein Edge“). Ohne API-Key: Fallback auf eingebaute Ideenliste mit denselben Feldern.

## 2. Daten
- Quellen: `binance_perp` (Standard, lange Historie ab ~2019/2020; Fallback `binance_spot` über `api.binance.com` und `data-api.binance.vision`), `hyperliquid` (Endpoint `POST https://api.hyperliquid.xyz/info`, `candleSnapshot`; liefert nur die letzten ~5000 Kerzen pro Intervall → Hinweis, dass 4 Jahre Historie damit nicht gehen), `csv`, `synthetic` (Zufallsmarkt, optional mit eingepflanztem Trend-Edge zum Testen).
- Binance paginieren (Limit 1000 Spot / 1500 Perp), Rate-Limit-Pausen, Retries, Fehlermeldung mit URL+HTTP-Status.
- CSV-Cache in `data/`, 12 h gültig, inkrementelles Nachladen, `--refresh`. **Unfertige letzte Kerze immer entfernen.** Duplikate droppen, sortieren.
- Timeframes: 15m, 30m, 1h, 2h, 4h, 8h, 12h, 1d. Standard 4h. Bars pro Jahr = 365·24/Stunden (Krypto 24/7).
- **Ticker-Registry** (`registry`-Befehl): Hyperliquid `{"type":"meta"}` (Universe, delisted ausschließen) ∩ Binance `fapi/v1/exchangeInfo` (PERPETUAL, TRADING, USDT). Mapping beachten (z. B. HL `kPEPE` → Binance `1000PEPEUSDT`). Vor **jedem** Backtest prüfen, ob Ticker+Börse existieren; sonst Idee überspringen und loggen. Nachts neu aufbauen.

## 3. Engine (exakte Definitionen)
- Messung **pro Bar, nicht pro Trade**: `r_t = position_t × ln(close_{t+1} / close_t)`, Position ∈ {+1 long, −1 short, 0 flat}. Die Position zum Zeitpunkt t darf nur Daten bis einschließlich close_t kennen (kein Lookahead; Ausführung zum Close von t). Mehr Datenpunkte, stabilere Statistik.
- Kosten: Fee + Slippage je Seite auf den Umsatz `|Δposition|` (Standard 4,5 bp + 2 bp; Flip = 2 Seiten), plus Funding als signierte Drift (Longs zahlen, Shorts erhalten; Standard 1 bp je 8 h, skaliert mit Bar-Länge). Alles konfigurierbar.
- Metriken auf Per-Bar-Returns: Profit Factor (Summe Gewinne / Summe Verluste, gedeckelt bei 20, keine Division durch 0), annualisierte Sharpe, Gesamtreturn, Max-Drawdown, Mittelwert/Std, Trade-Anzahl (neue Positionen; Flip zählt als 1 neuer Trade).
- Optimierungsziel wählbar: `pf` (Standard) oder `sharpe`. Dasselbe Ziel in **allen** Gates (echte Daten und Permutationen identisch behandeln).
- Alle Indikatoren kausal (EMA mit `adjust=False`, Rolling-Fenster nur auf Vergangenheit; Donchian-Kanäle mit `shift(1)`). Pro Bars-Objekt Indikator-Cache (z. B. EMA je Span einmal).
- Effizienz: pro Datensatz eine Returns-Matrix `R[param_kombi, bar]`; Walk-forward ist dann nur Slicing + argmax (kein Neuberechnen). Permutationen optional über `ProcessPoolExecutor` parallelisieren (Daten per Initializer, Seeds = Basis-Seed + Index → reproduzierbar).
- „Lab“-Backtest-Befehl (Beispiel aus der Praxis): Strategie + Kapital (1000), Hebel (2), Positionsgröße (95 % des freien Kapitals), kein SL/TP, Fenster „letzte 12 Monate“. Ausgabe: Gesamtreturn, Max-Drawdown, Win-Rate (pro geschlossenem Trade), Sharpe, Profit Factor, Anzahl geschlossener Trades, gezahlte Fees. Equity-Schleife mit Fees/Funding; Equity klemmt bei 0 (vereinfachte Liquidation, im Code dokumentieren).

## 4. Strategie-Templates (Plug-in-Registry)
Jedes Template: Name, Parameter-Achsen (Dict Name → Werteliste), `positions(bars, params)`, Edge-Text, Wer-verliert-Text. Gitter immer rechteckig (z. B. EMA: `fast` und `mult`, mit `slow = fast × mult`, damit nie fast ≥ slow).
1. `ema_cross` – Long/Short-Flip bei EMA-Kreuzung (Warm-up: Position 0 bis `slow`).
2. `donchian` – Breakout über Hoch/Tief der letzten n Bars (state-halten via ffill).
3. `rsi_revert` – Wilder-RSI, Long bei < thr, Short bei > 100−thr, Exit bei 50 (zwei getrennte Zustände Long/Short, ffill, Position = long − short).
4. `zscore_revert` – (close − SMA)/Std; Einstieg bei ±z, Exit bei 0.
5. `tsmom` – Vorzeichen des n-Bar-Returns.
Neue Templates müssen mit wenigen Zeilen ergänzbar sein.

## 5. Parameter-Sweep und Plateau (vor allen Gates)
- Sweep über weite Bereiche. Parameterwahl = **Mitte des Plateaus**, nicht die Spitze: Metrik-Gitter mit 3-Nachbarn-Mittelwert je Achse glätten (Rand per Edge-Padding), argmax des geglätteten Gitters.
- Plateau-Check: ≥ 50 % der Zellen mit PF > 1 **und** (geglättet−1)/(Spitze−1) ≥ 0,6. Sonst „einzelne glückliche Spitze“ → ablehnen. Grundsatz: Ein echter Edge überlebt einen weiten Parameterbereich; ein Zufallstreffer zerfällt, wenn man den Wert um einen Schritt verschiebt.

## 6. Die 4 Gates (in dieser Reihenfolge, früh abbrechen, jeden Abbruch mit Grund loggen)
Datenaufteilung: erstes Trainingsfenster = **4 Jahre** (Config `train_days=1460`) = Entwicklungsfenster für Gate 1+2. Alles danach ist Walk-forward-Bereich (Gate 3+4), mindestens **1 Jahr** (sonst „insufficient_data“). Daten, auf denen viele Ideen getestet wurden, gelten nicht mehr als „unseen“: Gate 1+2 dürfen nie auf dem Walk-forward-Bereich laufen; Ideen niemals anhand von OOS-Daten gegeneinander auswählen.

**Gate 1 – In-sample excellence:** Optimierung auf dem Entwicklungsfenster. Bestehen, wenn exzellent **aber nicht verdächtig perfekt**: PF ≥ 1,15, Sharpe ≥ 0,8, ≥ 30 Trades, Plateau-Check ok, und PF ≤ 3,0 / Sharpe ≤ 4,0 (darüber: Verdacht auf Future-Data-Leak oder auswendig gelerntes Rauschen). Mittelmäßig in-sample = überall schlechter.

**Gate 2 – In-sample-Permutationstest:** 1000 Bar-Permutationen des Entwicklungsfensters, auf **jeder** komplett neu optimieren (gleiches Gitter, gleiches Ziel), jeweils den besten Wert speichern. `p = (1 + #{perm ≥ real}) / (1 + n)`. Bestanden bei p < 1 %. Wenn die Strategie auf Rauschen genauso gut ist, hatte sie nie einen Edge.

**Gate 3 – Walk-forward:** auf den letzten 4 Jahren optimieren, die nächsten 30 Tage handeln, neu optimieren, weiterrollen; OOS-Returns aneinanderhängen. Bestanden bei PF ≥ 1,10, Sharpe ≥ 0,5, Gesamtreturn > 0 und ≥ 50 % profitable Folds. Ergebnisse sind schlechter als in-sample – das ist normal. Letzten Fold nur nehmen, wenn er ≥ ⅓ Schrittlänge hat.

**Gate 4 – Walk-forward-Permutation („Endgegner“):** Nur die Daten **nach dem ersten Trainingsfenster** permutieren (erstes Fenster bleibt echt), den kompletten Walk-forward auf jeder Version laufen lassen, **≥ 200** Permutationen, p-Wert wie oben. Bestanden bei p < 5 % (OOS < 2 Jahre) bzw. p < 1 % (OOS ≥ 2 Jahre). p ≈ 20 % heißt: 1 von 5 Mal reiner Zufall. Lang laufend → Fortschrittsanzeige und Abschätzung der Restzeit; Befehl so, dass man ihn vor dem Schlafen startet.

### Permutationsverfahren (exakt)
In Log-Preisen: pro Bar `rel_open = log(open_i) − log(close_{i−1})` (Gap), `rel_high`, `rel_low`, `rel_close` jeweils relativ zum Open. **Gaps untereinander mischen; das Tripel (high, low, close) gemeinsam mit einer zweiten, unabhängigen Permutation mischen.** Neu aufbauen: `close_i = close_{i−1} + gap_i + rel_close_i`. Invarianten (per Test belegen): gleicher Startpreis, gleicher Endpreis, gleicher Mittelwert/Std der Returns, `high ≥ max(open, close)`, `low ≤ min(open, close)`, Bars vor `start` unverändert. Permutations-Start parametrisierbar (Gate 2: ab Bar 1; Gate 4: ab Ende des ersten Fensters).

## 7. Report / Dashboard / Log
- Jede Idee, jedes Ergebnis, jede Ablehnung samt Grund in `results/<datum>/results.jsonl` (inkl. Zeitstempel, Parameter, p-Werte, Permutationsverteilungen).
- `dashboard.html` (reines HTML+inline-SVG, kein JS/Matplotlib nötig), in **verständlicher Sprache**: Idee + Edge + Wer-verliert, Parameter-Sweep als Tabelle/Heatmap (Plateau vs. Spitze), jedes Gate bestanden/durchgefallen mit p-Wert, Histogramm der permutierten Ergebnisse mit markiertem echtem Wert, Walk-forward-Equity-Kurve, Endurteil.
- `brief.md` („Morgen-Brief“): Überlebende, Ablehnungen mit Grund, **eine** Entscheidung für mich.
- Zusätzlich im Log: wie viele Ideen insgesamt getestet wurden (Multiple-Testing-Hinweis).

## 8. Nachtlauf (`nightly`)
Reihenfolge: Registry auffrischen → Daten nachladen → Ideen erzeugen → je Idee×Symbol Gates 1–4 → Dashboard + Brief → Überlebende in den Desk-State (`state/desk.json`) als Stufe `paper`. Mehrere Coins gleichzeitig (`--symbols BTC ETH SOL …`). Gib mir Scheduler-Befehle für **Windows Task Scheduler (`schtasks`)** und für cron (21:00 Uhr), plus ein Wrapper-Skript, das Fehler in eine Logdatei schreibt.

## 9. Promotion-Pfad und Risikoschicht
Pfad: **PAPER (≥ 2 Wochen, jeder Trade geloggt) → MATCH (Paper-Ergebnis konsistent mit Walk-forward) → LIVE KLEIN (Bruchteil der geplanten Größe) → VOLLE GRÖSSE (erst nach Wochen sauberer, passender Ergebnisse)**. Kein Auto-Aufstieg in Echtgeld-Stufen: nur per ausdrücklichem `--approve`; Echtgeld-Handel selbst ist nicht Teil dieses Projekts.
- Paper-Engine (`paper-tick`, bar-close-getrieben, mehrfach pro Tag aufrufbar, idempotent): verarbeitet alle neuen geschlossenen Bars, Fills zum Close inkl. Fee/Slippage, Ledger je Strategie als JSON, Parameter alle 30 Tage mit demselben Verfahren (Plateau-Mitte auf den letzten 4 Jahren) neu optimieren.
- Risiko-Regeln, vor Aktivierung in Config festgelegt und bei jedem Tick geprüft:
  - Anteil des Kapitals je Trade (Standard 10 %, einstellbar) und **max. Risiko je Trade** (z. B. 1 % Kapital bei angenommener 5 %-Worst-Case-Bewegung → effektive Größe = min(beides)).
  - **Max. Tagesverlust** (z. B. 3 %): Position schließen und bis zum nächsten UTC-Tag flat bleiben.
  - **Max. gleichzeitig offene Positionen** über alle Strategien.
  - **Kill-Switch**: Datei `state/KILL` stoppt alles; Befehle `kill` / `unkill`.
  - **Drift-Kill**: z-Score = (Mittel der Paper-Bar-Returns − WF-Mittel) / (WF-Std/√n); bei z < −3 oder Drawdown weit über dem Walk-forward-Drawdown → Strategie stoppen und Alarm ausgeben.
- **Wöchentlicher Re-Check** (`recheck`): Gate 3+4 auf den neuesten Daten für jede aktive Strategie; fällt sie durch → zurück ins Labor (Stufe `retired`/`lab`). Märkte ändern sich, Edges verfallen.
- `status`-Befehl: Tabelle aller Strategien, Stufe, Tage in der Stufe, Paper-PF/-Return, Drift-z.

## 10. CLI (alles über `python -m strategy_desk <befehl>`)
`registry`, `fetch`, `backtest`, `research`, `nightly`, `paper-tick`, `promote`, `recheck`, `status`, `kill`, `unkill`, `selftest`. Häufige Flags: `--symbols`, `--tf`, `--source`, `--train-days`, `--perm2`, `--perm4`, `--workers`, `--synthetic EDGE`. Jede Hilfe (`-h`) mit Beispielaufruf.

## 11. Tests (`selftest` und pytest) – müssen grün sein, bevor du fertig meldest
1. **Kausalität:** Positionen auf der gekürzten Serie `[:k]` sind identisch mit den ersten k Positionen der vollen Serie (für jedes Template).
2. **Permutations-Invarianten** (siehe oben).
3. **Buchhaltung:** konstante Long-Position ohne Kosten ergibt exakt ln(Endpreis/Startpreis).
4. **Null-Test:** auf reinem Zufallsmarkt liefert Gate 2 nicht systematisch kleine p-Werte (mehrere Seeds; Falsch-Positiv-Rate nahe α).
5. **Plant-Test:** auf Synthetic mit eingepflanztem Trend besteht eine passende Strategie Gate 2 (kleines p).
6. Walk-forward-Folds überlappen nicht, OOS-Daten werden nie zur Parameterwahl derselben Fold benutzt.

## 12. Ehrlicher Vertrag (in README und im Dashboard-Footer)
Das System **kann**: nachts Ideen testen, realistische Backtests mit Kosten fahren, Parameter-Sweeps planen, Zufallstreffer per Permutation entlarven, jedes Urteil erklären, Strategien bis in Paper führen.
Es **kann nicht**: Profit garantieren, aus einer schwachen Idee einen Edge machen, bereits benutzte Out-of-sample-Daten wieder „frisch“ machen, Ticker außerhalb der Registry testen, Entscheidungen über Echtgeld und Risikohöhe ersetzen. Funding und Slippage sind Annäherungen. Kein Finanzrat.

## 13. Typische Fehler, die der Code aktiv verhindern soll
Max-Effort/teure Modelle für Routinejobs · Modell rechnet Backtests selbst · Permutationstest überspringen · viele Ideen auf demselben „ungesehenen“ Jahr testen · direkt vom Backtest auf volle Größe.

## Abgabe
README mit Installation (`pip install -r requirements.txt`), je Befehl ein Beispiel, Ordnerstruktur, bekannte Grenzen. Am Ende: Liste der erzeugten Dateien, Testergebnis und die Befehle für (a) Selbsttest, (b) Demo auf Synthetic-Daten mit reduzierten Permutationen, (c) echten Nachtlauf mit 3 Coins.
