---
title: SPEC-Text
tags: [strategy_desk, spec]
---

# SPEC-Text (aus SPEC.pdf)

 SPEC.pdf – strategy_desk
 24/7 Strategy Research Desk mit 4-Gate-Validierung für Krypto-Perpetuals (Hyperliquid). Version
 1.0 · Stand 01.12.2026
 Rang dieses Dokuments: Bei Widerspruch zwischen einem Phasen-Prompt und dieser SPEC gilt die
 SPEC. Abschnitte heißen §1–§13; jeder Phasen-Prompt (Anhang A) nennt die § die er umsetzt.
 Zweck: Nachts automatisch Handelsideen erforschen und jede Idee durch 4 Gates schicken, bevor sie
 Paper-Trading erreicht. Ziel ist nicht, Strategien zu finden, sondern zufällig gute (overfittete) Strategien zu
 töten.


 §0 Arbeitsregeln (verbindlich für jede Phase)
  • Python 3.10+. Abhängigkeiten nur numpy, pandas, requests. Kein scipy/numba/matplotlib als
    Pflicht. Muss auf Windows-PC und iPad (a-Shell) laufen; --workers 1 muss funktionieren,
    Multiprocessing Windows-spawn-sicher (if __name__ == "__main__").
  • Konsolenausgaben nur ASCII, Dateien UTF-8, pathlib statt Pfad-Strings.
  • Keine API-/Wallet-Keys im Code; Secrets nur per Umgebungsvariable. Keine echte
    Order-Ausführung (nur Paper); Live bleibt eine leere Adapter-Schnittstelle mit klarer Fehlermeldung.
  • Nie Zahlen erfinden: fehlen Daten, mit klarer Meldung abbrechen.
  • Alle Einstellungen in Dataclass-Configs, per CLI überschreibbar.
  • Nach jeder Phase: Tests ausführen, kurz berichten was fertig ist, Befehl zum Ausführen nennen,
    committen.


 §1 Kernprinzip: Aufgabenteilung
   Deterministische Engine („Lab“)                              Sprachmodell

   führt jeden Backtest aus, modelliert Fees, Slippage,         plant Ideen und Parameterbereiche, entscheidet was
   Funding; gleicher Input = gleiches Ergebnis                  getestet wird, führt Robustheitsprüfung durch, verwirft
                                                                Glücksergebnisse, erklärt das Ergebnis

   speichert Strategien als lesbaren Code, führt Paper aus      rechnet nie selbst Sharpe/Return/Slippage


 Ideen-Modul (optional, ideas.py)
  • Anthropic-Messages-API per requests (kein SDK). Modell über Env-Var DESK_MODEL, Key über
    ANTHROPIC_API_KEY.
  • 10 Ideen als striktes JSON: template, edge (1 Satz), who_loses (wer verliert auf der Gegenseite?),
    axes (nur Werte in erlaubten Bereichen), symbols.
  • Ideen ohne konkretes who_loses oder mit unbekanntem Template werden verworfen und geloggt (kein
    nennbarer Verlierer = kein Edge).
  • Ohne API-Key: Fallback auf eingebaute Ideenliste mit denselben Feldern.

 Modell-Einstellung (Hinweis für die Nutzung in Claude Code)
   Effort            Einsatz

   High              Routine, einzelne Backtests, schnelle Ideenchecks, Phasen ohne heikle Mathematik

   Xhigh             Nächtliche Forschungsschleifen, Validierung, rechenheikle Phasen (2, 4a, 4b, 7a)

   Max               nie (außer zum Benchmarken des Modells); laut Artikel ~3x Kosten bei schlechterem Ergebnis



 §2 Daten
   Quelle                           Hinweis

   binance_perp (Standard)          lange Historie (ab ca. 2019/2020), Limit 1500 Kerzen/Abruf, Host fapi.binance.com

   binance_spot                     Fallback; Hosts api.binance.com und data-api.binance.vision, Limit 1000

   hyperliquid                      POST https://api.hyperliquid.xyz/info, type=candleSnapshot; liefert nur die letzten
                                    ca. 5000 Kerzen je Intervall → 4 Jahre Historie damit nicht möglich



strategy_desk SPEC v1.0 - kein Finanzrat                                                                              Seite 1
   Quelle                           Hinweis

   csv / synthetic                  csv: eigene Datei (t,o,h,l,c); synthetic: Zufallsmarkt, optional mit eingepflanztem
                                    Trend-Edge zum Testen

  • Paginieren, Rate-Limit-Pausen, Retries; Fehlermeldung mit URL und HTTP-Status.
  • CSV-Cache in data/, 12 h gültig, inkrementelles Nachladen, --refresh.
  • Unfertige letzte Kerze immer entfernen. Duplikate droppen, sortieren.
  • Timeframes 15m, 30m, 1h, 2h, 4h, 8h, 12h, 1d; Standard 4h. Bars pro Jahr = 365·24/Stunden (Krypto
    24/7).

 Ticker-Registry (Befehl registry)
 • Hyperliquid {"type":"meta"} (Universe, delisted ausschließen) ∩ Binance fapi/v1/exchangeInfo
    (PERPETUAL, TRADING, USDT).
  • Mapping beachten, z. B. HL kPEPE → Binance 1000PEPEUSDT.
  • Vor jedem Backtest prüfen, ob Ticker+Börse existieren; sonst Idee überspringen und loggen. Nachts
    neu aufbauen (Sub-Agent/Funktion „Registry-Pfleger“).


 §3 Engine (exakte Definitionen)
  • Messung pro Bar, nicht pro Trade: rt = positiont · ln(closet+1 / closet); Position ∈ {+1 long, −1
    short, 0 flat}. Mehr Datenpunkte, stabilere Statistik.
  • Kein Lookahead: Position zum Zeitpunkt t kennt nur Daten bis einschließlich closet; Ausführung zum
    Close von t.
  • Kosten: Fee + Slippage je Seite auf Umsatz |ΔPosition| (Standard 4,5 bp + 2 bp; Flip = 2 Seiten).
    Funding als signierte Drift (Long zahlt, Short erhält; Standard 1 bp je 8 h, skaliert mit Bar-Länge). Alles
    konfigurierbar.
  • Metriken auf Per-Bar-Returns: Profit Factor (Summe Gewinne / Summe Verluste, bei 20 gedeckelt,
    keine Division durch 0), annualisierte Sharpe, Gesamtreturn, Max-Drawdown, Mittel/Std, Trade-Anzahl
    (neue Positionen; Flip = 1 Trade).
  • Optimierungsziel pf (Standard) oder sharpe; in allen Gates identisch für echte Daten und
    Permutationen.
  • Alle Indikatoren kausal (EMA adjust=False, Rolling nur Vergangenheit, Donchian mit shift(1)).
    Indikator-Cache je Bars-Objekt.
  • Returns-Matrix R[param_kombi, bar] je Datensatz; Walk-forward ist dann Slicing + argmax.
    Permutationen optional per ProcessPoolExecutor (Daten via Initializer, Seed = Basis-Seed + Index →
    reproduzierbar).

 Lab-Backtest (Befehl backtest)
 Beispiel aus dem Artikel: Strategie EMA 20/50-Crossover, BTC-Perp, 4h, Long/Short-Flip, Hebel 2x,
 Positionsgröße 95 % des freien Kapitals, kein SL/TP, Kapital 1000, Fenster letzte 12 Monate. Ausgabe:
 Gesamtreturn, Max-Drawdown, Win-Rate (pro geschlossenem Trade), Sharpe, Profit Factor, Anzahl
 geschlossener Trades, gezahlte Fees. Equity-Schleife mit Fees/Funding; Equity klemmt bei 0 (vereinfachte
 Liquidation, im Code dokumentieren).


 §4 Strategie-Templates
 Jedes Template: Name, Parameter-Achsen (Dict Name → Werteliste), positions(bars, params),
 Edge-Text, Wer-verliert-Text. Gitter immer rechteckig. Neue Templates müssen mit wenigen Zeilen
 ergänzbar sein.
   Template              Logik                                                                       Achsen

   ema_cross             Long/Short-Flip bei EMA-Kreuzung; Warm-up: Position 0 bis slow              fast, mult (slow =
                                                                                                     fast·mult)

   donchian              Breakout über Hoch/Tief der letzten n Bars; Zustand halten per ffill        n

   rsi_revert            Wilder-RSI; Long < thr, Short > 100−thr, Exit bei 50; zwei getrennte        n, thr
                         Zustände, Position = long − short




strategy_desk SPEC v1.0 - kein Finanzrat                                                                                  Seite 2
   Template              Logik                                                                  Achsen

   zscore_revert         (close − SMA)/Std; Einstieg bei ±z, Exit bei 0                         n, z

   tsmom                 Vorzeichen des n-Bar-Returns                                           n



 §5 Parameter-Sweep und Plateau
  • Sweep über weite Bereiche. Parameterwahl = Mitte des Plateaus, nicht die Spitze: Metrik-Gitter mit
    3-Nachbarn-Mittelwert je Achse glätten (Rand: Edge-Padding), argmax des geglätteten Gitters.
  • Plateau-Check: ≥ 50 % der Zellen mit PF > 1 und (geglättet−1)/(Spitze−1) ≥ 0,6. Sonst „einzelne
    glückliche Spitze“ → ablehnen.
  • Grundsatz: Ein echter Edge überlebt einen weiten Parameterbereich; ein Zufallstreffer zerfällt, wenn
    man den Wert um einen Schritt verschiebt.


 §6 Die 4 Gates
 Reihenfolge fest; beim ersten Durchfall abbrechen und den Grund loggen. Datenaufteilung: erstes
 Trainingsfenster = 4 Jahre (train_days=1460) = Entwicklungsfenster für Gate 1+2. Alles danach ist
 Walk-forward-Bereich (Gate 3+4), mindestens 1 Jahr (sonst insufficient_data). Gate 1+2 laufen nie auf
 dem Walk-forward-Bereich; Ideen werden nie anhand von OOS-Daten gegeneinander ausgewählt.

   Gate                   Was passiert                                         Bestanden wenn

   1 In-sample            Optimierung auf dem Entwicklungsfenster              PF ≥ 1,15, Sharpe ≥ 0,8, ≥ 30 Trades,
   excellence                                                                  Plateau ok; und nicht verdächtig
                                                                               perfekt: PF ≤ 3,0, Sharpe ≤ 4,0 (sonst
                                                                               Verdacht auf Leak/auswendig
                                                                               gelerntes Rauschen)

   2 Permutationstest     1000 Bar-Permutationen des Entwicklungsfensters,     p<1%
                          auf jeder komplett neu optimieren, besten Wert
                          speichern

   3 Walk-forward         auf den letzten 4 Jahren optimieren, nächste 30      PF ≥ 1,10, Sharpe ≥ 0,5, Gesamtreturn
                          Tage handeln, neu optimieren, weiterrollen;          > 0, ≥ 50 % profitable Folds
                          OOS-Returns aneinanderhängen

   4 Walk-forward-Per     nur Daten nach dem ersten Fenster permutieren,       p < 5 % (OOS < 2 Jahre) bzw. p < 1 %
   mutation               kompletten Walk-forward auf jeder Version laufen     (OOS ≥ 2 Jahre)
                          lassen, ≥ 200 Permutationen


 p-Wert
 p = (1 + #{perm >= real}) / (1 + n_perm)               # reale und permutierte Werte mit identischem Ziel/Gitter

  • Auf Rauschen genauso gut = nie ein Edge gehabt → aussortieren. p ≈ 20 % heißt: 1 von 5 Mal reiner
    Zufall.
  • Walk-forward: letzten Fold nur nehmen, wenn er ≥ ⅓ Schrittlänge hat. Gate 4 ist langsam:
    Fortschrittsanzeige und Restzeit-Schätzung, damit man es vor dem Schlafen starten kann.
  • Ergebnisse im Walk-forward sind schlechter als in-sample – das ist normal; die Frage ist, ob sie noch
    handelbar sind.

 Permutationsverfahren (exakt)
 In Log-Preisen: pro Bar rel_open = log(openi) − log(closei−1) (Gap), dazu rel_high, rel_low, rel_close jeweils
 relativ zum Open. Gaps untereinander mischen; das Tripel (high, low, close) gemeinsam mit
 einer zweiten, unabhängigen Permutation mischen. Neu aufbauen: closei = closei−1 + gapi +
 rel_closei.
  • Invarianten (per Test zu belegen): gleicher Startpreis, gleicher Endpreis, gleicher Mittelwert/Std der
    Returns, high ≥ max(open, close), low ≤ min(open, close), Bars vor start unverändert.
  • Permutations-Start parametrisierbar: Gate 2 ab Bar 1; Gate 4 ab Ende des ersten Fensters.

 §7 Report, Dashboard, Log


strategy_desk SPEC v1.0 - kein Finanzrat                                                                         Seite 3
  • Jede Idee, jedes Ergebnis, jede Ablehnung samt Grund in results/<datum>/results.jsonl
    (Zeitstempel, Parameter, p-Werte, Permutationsverteilungen). Zusätzlich: Gesamtzahl getesteter Ideen
    (Multiple-Testing-Hinweis).
  • dashboard.html (reines HTML + inline SVG, kein JS/Matplotlib), in verständlicher Sprache: Idee +
    Edge + Wer-verliert, Parameter-Sweep als Tabelle/Heatmap (Plateau vs. Spitze), jedes Gate
    bestanden/durchgefallen mit p-Wert, Histogramm der permutierten Ergebnisse mit markiertem echtem
    Wert, Walk-forward-Equity-Kurve, Endurteil, Footer mit dem ehrlichen Vertrag (§12).
  • brief.md (Morgen-Brief): Überlebende, Ablehnungen mit Grund, eine Entscheidung für den Nutzer.

 §8 Nachtlauf (Befehl nightly)
  • Reihenfolge: Registry auffrischen → Daten nachladen → Ideen erzeugen → je Idee×Symbol Gates 1–4 →
    Dashboard + Brief → Überlebende in state/desk.json mit Stufe paper.
  • Mehrere Coins gleichzeitig (--symbols BTC ETH SOL ...).
  • Scheduler-Befehle für Windows Task Scheduler (schtasks) und cron (z. B. 21:00 Uhr) plus
    Wrapper-Skript, das Fehler in eine Logdatei schreibt. Lange Gate-4-Läufe vor dem Schlafen starten.


 §9 Promotion-Pfad und Risikoschicht
   Stufe                  Bedingung

   PAPER                  ≥ 2 Wochen, jeder Trade geloggt

   MATCH                  Paper-Ergebnis konsistent mit Walk-forward (Drift-z ≥ −2, Drawdown nicht weit über WF)

   LIVE KLEIN             Bruchteil der geplanten Größe; nur per ausdrücklichem --approve; Echtgeld-Handel ist nicht
                          Teil dieses Projekts

   VOLLE GRÖSSE           erst nach Wochen sauberer, passender Ergebnisse; wieder nur per --approve

  • Paper-Engine (paper-tick): bar-close-getrieben, mehrfach täglich aufrufbar, idempotent; verarbeitet
    alle neuen geschlossenen Bars; Fills zum Close inkl. Fee/Slippage; Ledger je Strategie als JSON;
    Parameter alle 30 Tage mit demselben Verfahren neu optimieren (Plateau-Mitte auf den letzten 4
    Jahren).

 Risiko-Regeln (vor Aktivierung in Config, bei jedem Tick geprüft)
   Regel                            Standard / Wirkung

   Anteil Kapital je Trade          10 % (einstellbar)

   Max. Risiko je Trade             1 % des Kapitals bei angenommener 5 %-Worst-Case-Bewegung → effektive Größe =
                                    min(beides)

   Max. Tagesverlust                3 %: Position schließen, bis zum nächsten UTC-Tag flat

   Max. offene Positionen           5 über alle Strategien

   Kill-Switch                      Datei state/KILL stoppt alles; Befehle kill / unkill

   Drift-Kill                       z = (Mittel Paper-Bar-Returns − WF-Mittel) / (WF-Std/√n); z < −3 oder Drawdown
                                    weit über WF → Strategie stoppen, Alarm ausgeben

  • Wöchentlicher Re-Check (recheck): Gate 3+4 auf neuesten Daten für jede aktive Strategie;
    Durchfall → zurück ins Labor (Stufe retired/lab). Märkte ändern sich, Edges verfallen.
  • status: Tabelle aller Strategien mit Stufe, Tagen in der Stufe, Paper-PF/-Return, Drift-z.

 §10 CLI
 python -m strategy_desk <befehl>
 befehle: registry fetch backtest research nightly paper-tick promote recheck status kill unkill selftest
 flags:   --symbols --tf --source --train-days --perm2 --perm4 --workers --synthetic EDGE --refresh
 jede Hilfe (-h) mit Beispielaufruf


 §11 Tests (selftest + pytest) – müssen grün sein
  • Kausalität: Positionen auf der gekürzten Serie [:k] sind identisch mit den ersten k Positionen der
    vollen Serie (jedes Template).



strategy_desk SPEC v1.0 - kein Finanzrat                                                                             Seite 4
  • Permutations-Invarianten (§6).
  • Buchhaltung: konstante Long-Position ohne Kosten = exakt ln(Endpreis/Startpreis).
  • Null-Test: auf reinem Zufallsmarkt liefert Gate 2 nicht systematisch kleine p-Werte (mehrere Seeds;
    Falsch-Positiv-Rate nahe α).
  • Plant-Test: auf Synthetic mit eingepflanztem Trend besteht eine passende Strategie Gate 2 (kleines
    p).
  • Walk-forward-Folds überlappen nicht; OOS-Daten werden nie zur Parameterwahl derselben Fold
    benutzt.
  • Netzwerk-Funktionen mit Fake-Antworten (offline) testen; echter fetch ist ein separater manueller
    Test.


 §12 Ehrlicher Vertrag (README und Dashboard-Footer)
   Das System KANN                                            Das System KANN NICHT

   nächtlich Ideen testen; realistische Backtests mit         Profit garantieren; aus einer schwachen Idee einen Edge
   Kosten; Parameter-Sweeps planen; Zufallstreffer per        machen; benutzte Out-of-sample-Daten wieder „frisch“
   Permutation entlarven; jedes Urteil erklären; Strategien   machen; Ticker außerhalb der Registry testen;
   bis ins Paper-Trading führen                               Entscheidungen über Echtgeld und Risikohöhe ersetzen.
                                                              Funding/Slippage sind Näherungen. Kein Finanzrat.



 §13 Typische Fehler, die der Code verhindern soll
  • Max-Effort/teure Modelle für Routinejobs · Modell rechnet Backtests selbst · Permutationstest
    überspringen · viele Ideen auf demselben „ungesehenen“ Jahr testen · direkt vom Backtest auf volle
    Größe.




strategy_desk SPEC v1.0 - kein Finanzrat                                                                         Seite 5
 Anhang A – Phasenplan (10 Prompts)
 Pro Phase: eine neue Claude-Code-Session oder ein neuer Auftrag im selben Repo. Die SPEC liegt als
 SPEC.pdf im Repo-Root. Jeder Prompt beginnt mit dem Rahmen (siehe unten).

   Pha      Inhalt                         SPEC §       Effort   Sinnvolle               Fertig wenn
   se                                                            Sub-Agents

   1        Gerüst, Config, Datenlader,    0, 2, 10     High     Explore (Repo),         fetch/registry laufen
            Registry, CLI-Skelett                                Daten-Loader            (offline-Tests grün)

   2        Engine: Returns, Kosten,       3            Xhigh    Reviewer (Lookahead/B   Buchhaltungs-Test grün,
            Metriken, Returns-Matrix,                            uchhaltung)             backtest-Befehl läuft
            Lab-Backtest

   3        Templates, Sweep, Plateau      4, 5         High     Test-Autor              Kausalitätstest je
                                                                                         Template grün

   4a       Permutation, Gate 1 + 2        6 (Gate      Xhigh    Reviewer (p-Wert,       Null-/Plant-Test grün
                                           1–2,                  Invarianten)
                                           Verfahren)

   4b       Walk-forward, Gate 3 + 4       6 (Gate      Xhigh    Reviewer                Folds überlappungsfrei,
                                           3–4)                  (OOS-Trennung)          Gate 4 läuft

   5        Log, Dashboard (SVG), Brief    7            High     Review des HTML         Dashboard öffnet, alle
                                                                                         Gates sichtbar

   6        Ideen-Modul, Nachtlauf,        1, 8         High     Ideen-Validierung       nightly auf Synthetic läuft
            Scheduler                                                                    durch

   7a       Paper-Engine, Risikoschicht,   9            Xhigh    Reviewer                Tick idempotent, Limits
            Drift-Kill                                           (Risiko-Regeln)         greifen

   7b       Promotion, Recheck, status,    9            High     –                       Stufen nur per --approve
            kill/unkill

   8        Selftest, README, Abgabe       11–13        High     unabhängiger Prüfer     alle Tests grün, Befehle
                                                                                         dokumentiert


 Rahmen für jeden Phasen-Prompt (vorne einfügen)
 Du arbeitest am Projekt strategy_desk. Lies zuerst SPEC.pdf im Repo-Root und das bisherige
 Repo (README, Ordnerstruktur, vorhandene Tests). Bei Widerspruch zwischen diesem Prompt und
 SPEC.pdf gilt SPEC.pdf. Setze NUR die unten genannten Abschnitte um (Scope nicht erweitern).
 Beachte §0 (Arbeitsregeln). Schreibe Tests zuerst oder zugleich, fuehre sie aus und zeige das
 Ergebnis. Setze Sub-Agents nur wenn ich "Start" geschrieben habe, und zeige mir immer: wer macht
 was und was kommt zurueck. Am Ende: (1) was ist fertig, (2) Befehl zum Ausfuehren,
 (3) offene Punkte, (4) Commit mit klarer Nachricht.

 Beispiel: Phase 2
 [Rahmen oben]
 PHASE 2 - ENGINE. Setze SPEC §3 vollstaendig um in strategy_desk/engine.py (+ Tests):
 Bars-Klasse mit Indikator-Cache, unit_returns (Per-Bar-Return, Fee/Slippage/Funding),
 returns_matrix, metric_vector (pf, sharpe), perf_stats, count_trades, lab_backtest, p_value.
 Keine Strategien, keine Gates - nur die Engine. Teste: Buchhaltung (konstante Long-Position
 ohne Kosten = ln(Ende/Start)), Kosten bei Flip = 2 Seiten, Funding-Vorzeichen, PF ohne
 Verluste gedeckelt bei 20. Empfohlener Effort: Xhigh.

 Die weiteren Phasen-Prompts folgen demselben Muster: Rahmen + „PHASE x – TITEL. Setze SPEC §y
 um …“ + Tests + Effort-Empfehlung. Die Inhalte je Phase stehen in der Tabelle oben.


 Anhang B – Beschaffungs- und Vorgehens-Checkliste
  • Leeres GitHub-Repo strategy_desk anlegen, SPEC.pdf und PROMPT_strategy_desk.md in den Root
       legen, committen.
  • Pro Phase: Prompt einfügen → Effort-Stufe wählen → „Start“ → Ergebnis und Tests prüfen →
       Commit/Push → nächste Phase.
  • Nach Phase 8: Demo auf Synthetic-Daten (reduzierte Permutationen), dann echter Lauf mit 3 Coins auf
       dem Windows-PC (--workers = CPU-Kerne − 1), danach Paper-Trading mit dem Scheduler.
  • Vor jeder Echtgeld-Stufe: Paper ≥ 2 Wochen und Re-Check bestanden. Kein Finanzrat.



strategy_desk SPEC v1.0 - kein Finanzrat                                                                          Seite 6


Related: [SPEC-Abgleich](SPEC-Abgleich.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
