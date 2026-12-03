---
title: Modul paper
tags: [strategy_desk, code]
---

# Modul paper

Datei: `strategy_desk/paper.py`

Paper-Engine (Befehl paper-tick, SPEC 9): bar-close-getriebenes Paper-Trading.

NUR Paper: echte Order-Ausfuehrung ist nicht Teil dieses Projekts (SPEC 0/9); live.py wird
hier nie importiert. Auch Strategien der Stufen match/live_small/full werden nur als Paper
gebucht.

Ablauf eines Ticks (run_tick), mehrfach taeglich aufrufbar und idempotent:
  1. KILL: existiert state/KILL, bricht der Tick SOFORT ab - nichts wird geladen oder
     geschrieben, Exit-Code 0. Nach Entfernen der Datei holt der naechste Tick die
     verpassten Bars nach (wie nach einem ausgeschalteten PC).
  2. Liegt state/paper/journal.json (Commit eines frueheren Ticks, beim Anwenden
     abgebrochen) vor, wird es zuerst vollstaendig angewendet und geloescht (load_state).
     Kaputtes Journal -> DataError, nichts angewendet, nie still verworfen.
     desk.json laden. AKTIV = Stufe paper/match/live_small/full. Ledger mit Status
     "stopped" (Drift-Kill) werden nicht mehr gebucht. Ein Ledger mit offener Position,
     dessen Strategie nicht (mehr) aktiv ist (Stufe lab/retired oder Eintrag fehlt), wird
     nur noch glattgestellt (Ziel 0 an der naechsten Bar), damit keine Position haengt.
  3. Alle Ledger in state/paper/ laden (die Portfolio-Equity braucht ALLE). Kaputte Datei
     -> DataError, Exit 1, nichts geschrieben, nie still ueberschrieben.
  4. Bars je Strategie laden (bars_provider, Standard data.load_bars mit Quelle/tf des
     Eintrags); Fehler je Strategie isoliert (Fehlermeldung, die anderen laufen weiter).
     Nur Bars mit T_close = T_open + tf <= jetzt zaehlen.
  5. Neuer Ledger: KEIN Rueckwaertshandel. last_close_utc = letzte geschlossene Bar,
     sofort neu optimieren, gehandelt wird erst ab der naechsten Bar.
  6. Alle neuen Bars (T_close > last_close_utc des jeweiligen Ledgers) auf EINER Zeitachse
     nach T_close, gleiche Zeit in sortierter ID-Reihenfolge. Je Zeitpunkt T:
       a) Mark-to-Market: offene Position verdient qty*(close_T - close_prev) (bleibt
          unrealisiert, entry_price-basiert); Funding = side*|qty|*close_prev*f wird
          sofort realisiert (Long zahlt, Short erhaelt).
       b) Tagesverlust (risk.day_step, UTC-Tag nach T_close): Sperre -> alle offenen
          Positionen aller Strategien zum jeweils letzten bekannten Close schliessen (mit
          Kosten), flat bis zum ersten T mit neuem UTC-Datum.
       c) je Strategie: Re-Optimierung falls faellig, dann Signal: Zielposition = pos[t]
          des Templates (kausal, volle geladene Serie) bzw. 0 bei Sperre/Glattstellen.
          Wechsel: alte Position zum Close schliessen (cost_per_side*|qty|*close), neue
          eroeffnen, wenn weniger als max_open_positions offen sind (ueber ALLE
          Strategien); Groesse risk.position_notional(aktuelle Portfolio-Equity),
          qty = side*notional/close, Kosten cost_per_side*notional.
       d) Einheits-Return fuer den Drift-Kill: r[t-1] = drift.unit_return_step(...) mit
          der TATSAECHLICHEN Paper-Position (gleiche Formel wie engine.unit_returns).
       e) Drift-Kill JE BAR: wurde ein Einheits-Return angehaengt, sofort
          drift.check(unit_returns bisher, wf, cfg.paper). Kill -> Position zum Close
          DIESER Bar schliessen (mit Kosten), Ledger "stopped" (stop.utc = Bar-Close),
          Ereignis; desk.json paper_stopped + history (Stufe bleibt). Danach handelt die
          Strategie nicht mehr (auch nicht im selben Tick). So ergeben viele kleine Ticks
          und ein grosser Nachhol-Tick dieselben Ledger - auch mit Drift-Kill.
  7. Commit: KILL genau EINMAL vor der Schreibphase pruefen (KILL -> nichts schreiben,
     Exit 0). Dann alle geaenderten Paper-Dateien (Ledger, portfolio.json) plus einen
     desk.json-PATCH als EIN Objekt {"schema":1,"tick_utc":...,"files":{relpfad: inhalt},
     "desk_patch":[{"id","paper_stopped","history_append"}]} atomar nach
     state/paper/journal.json schreiben (temp-Datei + fsync + os.replace) - ab hier ist der
     Tick entschieden (erst jetzt erscheinen Drift-Kill-Alarme auf stderr). Danach jede
     Datei atomar anwenden (unabhaengig von KILL), den desk-Patch auf die AKTUELLE
     desk.json anwenden (frisch lesen, nur paper_stopped setzen und den history-Eintrag
     anhaengen, falls utc+reason noch nicht vorhanden; fehlende ID -> Hinweis, uebersprungen;
     desk.json wird also nie mit einem alten Vollinhalt ueberschrieben - ein zwischendurch
     laufender nightly verliert nichts) und das Journal loeschen. Ein Absturz
     beim Anwenden wird beim naechsten Tick (oder von load_state) vollendet - Ledger,
     Tageszustand und Positionslimit bleiben dadurch immer zueinander konsistent.
     Entscheidung: der Tageszustand steht nur in portfolio.json (nicht zusaetzlich in jedem
     Ledger) - das Journal macht den Commit aller Dateien atomar, eine Kopie waere redundant.
     Dateien werden nur geschrieben, wenn sich ihr Inhalt aendert (Tick ohne neue Bars
     schreibt nichts, auch kein Journal).

Spaetere Leser (z. B. status in Phase 7b) nutzen load_state(cfg): wendet ein offenes
Journal an und liefert desk, alle Ledger und das Portfolio in einem konsistenten Stand.

Re-Optimierung: beim Anlegen und sobald T_close >= last_reopt_close_utc + reopt_days Tage:
sweep.sweep (Plateau-Mitte, wie die Gates) auf einem NEUEN Bars-Objekt mit den Bars
T_open >= T_close - reopt_lookback_days und Index <= t (kausal, eigener Indikator-Cache).
Gitter: idea.axes aus desk.json (Teil-Gitter), sonst das volle Template-Gitter. Weniger als
reopt_min_days Historie -> Parameter bleiben (Ereignis); auch dann laeuft die 30-Tage-Frist
neu an (sonst gaebe es an jeder Bar einen neuen Versuch).

Buchhaltung (Invarianten, siehe Tests):
  Portfolio-Equity = capital + Summe(realized_pnl) + Summe(qty*(last_price - entry_price))
  ueber ALLE Ledger in state/paper/ PLUS realized_pnl der archivierten Ledger in
  state/paper/archive/ (promote lab -> paper verschiebt den alten, flachen Ledger dorthin -
  sein Geld bleibt im Portfolio). Wird nie gespeichert, immer aus den Ledgern berechnet;
  summiert mit math.fsum (exakt gerundet, unabhaengig von der Reihenfolge - Archivieren
  aendert die Equity daher bitgenau nicht).
  realized_pnl = Summe(Trade-pnl) - (fees + funding der offenen Position);
  Trade-pnl = qty*(exit - entry) - fees(Ein+Aus) - funding.
  fees_paid = Summe(Trade-fees) + fees der offenen Position (funding_paid analog, signiert:
  negativ = erhalten).

Ledger-Felder zusaetzlich zum Vertrag (noetig fuer Equity und Einheits-Returns ohne
erneutes Rechnen): last_price (Close der zuletzt verarbeiteten Bar), last_pos/prev_pos
(tatsaechliche Paper-Position der letzten/vorletzten Bar, -1/0/+1), entry_blocked
(null/"limit"/"equity": Einstieg blockiert - das Ereignis wird nur einmal geloggt),
position.reason_entry. unit_returns-Eintraege tragen die close_utc der Bar t, zu der r[t]
gehoert (Index wie engine.unit_returns); bekannt wird r[t] erst mit Bar t+1.
portfolio.json: {"schema", "capital", "last_tick_utc" (letzter Tick, der etwas gebucht hat),
"day"}. Der Hinweis "verpasste Bars werden nachgeholt" wird rein informativ aus dem Abstand
last_tick_utc -> jetzt abgeleitet, wenn ein Tick mehr als eine Bar je Strategie nachholt.

## Oeffentliche Namen

- `paper_dir`
- `ledger_filename`
- `ledger_path`
- `portfolio_path`
- `load_ledger`
- `save_ledger`
- `archive_dir`
- `load_portfolio`
- `save_portfolio`
- `journal_path`
- `load_state`
- `unrealized_pnl`
- `portfolio_equity`
- `TickResult`
- `run_tick`
- `format_tick`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
