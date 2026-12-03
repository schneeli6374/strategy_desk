---
title: Vertrag Phase 2
tags: [strategy_desk, vertrag]
---

# Phase 2 - Schnittstellen-Vertrag (verbindlich fuer alle Sub-Agents)

Repo: /home/user/strategy_desk, Branch phase-2 (NICHT committen/pushen, das macht der Koordinator).
SPEC-Text: /tmp/claude-0/-home-user-strategy-desk/69b3f055-0672-5d40-a484-90a10bbacf65/scratchpad/spec.txt -> §0 (Regeln) und §3 (Engine) genau lesen, Anhang A Phase 2.
Bei Widerspruch gilt SPEC. Scope NUR Phase 2: Engine, Kosten, Metriken, Returns-Matrix, Indikatoren, Lab-Backtest.
KEINE Strategie-Templates (Phase 3), KEIN Sweep/Plateau/Permutation/Gates (Phase 4). Einzige "Strategie": Platzhalter hold.

## Regeln §0 (Kurzfassung)
Python 3.10+, nur numpy/pandas/requests (+pytest). Kein scipy/numba/matplotlib. pathlib, UTF-8, Konsole NUR ASCII.
Deterministisch: gleicher Input = gleiches Ergebnis (keine Zufallszahlen ohne Seed, keine Abhaengigkeit von Dict-Reihenfolgen ausser Einfuegereihenfolge).
Nie Zahlen erfinden (fehlende/zu kurze Daten -> net.DataError mit klarer Meldung; ungueltige Eingaben -> ValueError).
Lauffaehig unter Python 3.10 + pandas 1.5 + numpy 1.26 UND Python 3.13 + pandas 3.0 (keine neuen API-Features verwenden; kein `np.trapz` etc.).
Tests: Venv fuer Gegentest existiert: /tmp/claude-0/-home-user/69b3f055-0672-5d40-a484-90a10bbacf65/scratchpad/review/venv310/bin/python (Py3.10, pandas 1.5.3). Danach `find /home/user/strategy_desk -name "*cpython-310*" -delete`.

## Vorhanden (nicht aendern ausser wo erlaubt)
- config.py: `EngineConfig(fee_bp=4.5, slippage_bp=2.0, funding_bp_8h=1.0, pf_cap=20.0, objective="pf")` mit
  `.cost_per_side` (= (fee+slip)/1e4 = 0.00065) und `.funding_per_bar(tf)` (= funding_bp_8h/1e4 * tf_hours/8);
  `LabConfig(strategy="hold", capital=1000.0, leverage=2.0, size_frac=0.95, months=12)`; `OBJECTIVES=("pf","sharpe")`;
  `Config.engine`, `Config.lab`; `bars_per_year(tf)`, `tf_hours(tf)`. config_from_args liest bereits --strategy --capital --leverage --size --months --objective und --set.
- data.py: `Bars(df, symbol, tf, source, meta=None)` mit `.close/.open/.high/.low/.volume` (np.float64-Arrays, jedes Mal neu erzeugt), `.times`, `.bars_per_year`, `len()`, `.cache` (dict, leer -> Indikator-Cache), `data.load_bars(sym, cfg)`, `data.make_synthetic(tf, n, seed, edge)`.
- net.py: `DataError`.

## Exakte Definitionen (SPEC §3) - gelten fuer ALLE Module
Positionsreihe `pos` (np.ndarray float64, Laenge n = Anzahl Bars), Werte nur aus {-1, 0, +1}; NaN/andere Werte -> ValueError.
`pos[t]` wird am Close von Bar t entschieden (kennt nur Daten bis einschliesslich close[t]) und am Close von t ausgefuehrt; gehalten von close[t] bis close[t+1].
- Log-Return je Bar: `lr[t] = ln(close[t+1] / close[t])` fuer t = 0..n-2, `lr[n-1] = 0` (kein Folgebar).
- Brutto: `gross[t] = pos[t] * lr[t]`.
- Umsatz: `turn[t] = |pos[t] - pos[t-1]|` mit `pos[-1] := 0` (Einstieg in Bar 0 kostet 1 Seite; Flip +1 -> -1 kostet 2 Seiten).
- Kosten: `cost[t] = turn[t] * cfg.cost_per_side` (lineare Naeherung in Log-Einheiten, dokumentieren). Am Ende offene Position wird NICHT kuenstlich geschlossen (keine Schlusskosten).
- Funding (signierte Drift; Long zahlt, Short erhaelt): `fund[t] = pos[t] * f * hold[t]` mit `f = cfg.funding_per_bar(tf)`, `hold[t] = 1` fuer t < n-1, `hold[n-1] = 0`.
- Netto-Per-Bar-Return: `r[t] = gross[t] - cost[t] - fund[t]`.
- Buchhaltungs-Invariante: konstante Long-Position, Kosten = Funding = 0 -> `sum(r) == ln(close[-1]/close[0])` (exakt bis Float-Rundung, Test mit rel. Toleranz 1e-12).
- Trade-Anzahl: Anzahl t mit `pos[t] != 0 and pos[t] != pos[t-1]` (pos[-1] := 0). Flip = 1 neuer Trade. Schliessen (-> 0) ist kein neuer Trade.

Metriken auf Per-Bar-Returns r (Log-Returns):
- Profit Factor: `G = sum(r[r>0])`, `L = -sum(r[r<0])`. Wenn L > 0: `pf = G / L`; wenn L == 0: `pf = pf_cap` falls G > 0, sonst `pf = 0.0` (keine Aktivitaet = kein Edge). Danach `pf = min(pf, pf_cap)`. Nie Division durch 0, keine Warnungen (np.errstate oder np.divide(where=...)).
- Sharpe (annualisiert): `mean(r) / std(r, ddof=1) * sqrt(bars_per_year)`; wenn n < 2 oder std == 0 -> 0.0.
- Gesamtreturn: `total_log_return = sum(r)`, `total_return = expm1(sum(r))`.
- Max-Drawdown: Equity `e = exp(cumsum(r))` mit Startwert 1.0 davor; `max_dd = max(1 - e / running_peak)` (positiver Anteil, 0.0 wenn nie unter Peak).
- Mittelwert/Std: `mean(r)`, `std(r, ddof=1)` (0.0 wenn n < 2).
- Optimierungsziel: `objective in ("pf", "sharpe")`, unbekannt -> ValueError. EINE zentrale Funktion `metric_vector`, die spaeter alle Gates identisch fuer echte Daten und Permutationen nutzen.
- p-Wert: `p = (1 + #{perm >= real}) / (1 + n_perm)`; NaN in real/perms -> ValueError; n_perm == 0 -> ValueError.

## Modul metrics.py (Sub-Agent "Engine + Metriken")
Reine numpy-Funktionen, 1D (n,) ODER 2D (K, n) - Metriken immer entlang der letzten Achse, Rueckgabe Skalar (float) bzw. (K,)-Array:
- `profit_factor(r, pf_cap=20.0)`, `sharpe(r, bars_per_year)`, `total_log_return(r)`, `total_return(r)`, `max_drawdown(r)`, `mean_std(r) -> (mean, std)`
- `metric_vector(R, objective, bars_per_year, pf_cap=20.0) -> np.ndarray (K,)` (R 2D; 1D wird als (1, n) behandelt und gibt (1,) zurueck)
- `metric(r, objective, bars_per_year, pf_cap=20.0) -> float` (1D)
- `count_trades(pos)` -> int (1D) bzw. (K,) int-Array (2D)
- `p_value(real, perms) -> float`
- `perf_stats(r, pos, bars_per_year, pf_cap=20.0) -> dict` mit Schluesseln: pf, sharpe, total_return, total_log_return, max_drawdown, mean, std, n_trades, n_bars

## Modul engine.py (Sub-Agent "Engine + Metriken")
- `validate_positions(pos, n=None) -> np.ndarray` (float64, Werte in {-1,0,1}, richtige Laenge, sonst ValueError)
- `log_returns(close) -> np.ndarray` (lr wie oben; close <= 0 oder nicht endlich -> DataError; n < 2 -> DataError)
- `turnover(pos) -> np.ndarray` (1D oder 2D, entlang letzter Achse)
- `unit_returns(close, pos, engine_cfg, tf) -> np.ndarray` (Netto r, Laenge n). `pos` 1D ODER 2D (K, n) -> gleiche Form.
- `unit_returns_bars(bars, pos, engine_cfg) -> np.ndarray` (Bequemlichkeit: close/tf aus Bars)
- `param_grid(axes: dict[str, list]) -> tuple[list[dict], tuple[int,...]]` - rechteckiges Gitter als kartesisches Produkt in Einfuegereihenfolge der Achsen, C-Order (letzte Achse laeuft am schnellsten); Rueckgabe (Liste der Param-Dicts, Gitterform). Leere Achse -> ValueError.
- `returns_matrix(bars, position_fn, grid, engine_cfg) -> np.ndarray (K, n)` mit `position_fn(bars, params) -> pos`; grid = Liste von Param-Dicts (aus param_grid). Positionen je Zeile validieren. Optional `return_positions=True` -> (R, P). Walk-forward spaeter = Slicing R[:, a:b] + metric_vector + argmax.
- Re-Exporte fuer SPEC-Namen (SPEC Anhang A nennt sie in engine.py): `from .metrics import metric_vector, metric, perf_stats, count_trades, p_value`.
- Tests tests/test_engine.py + tests/test_metrics.py, mindestens:
  * Buchhaltung exakt: konstante Long-Position ohne Kosten/Funding = ln(close[-1]/close[0]) (mehrere Serien, rel 1e-12), ebenso Short = -ln(...)
  * Flip kostet 2 Seiten (turn = 2, Kosten = 2*cost_per_side), Einstieg Bar 0 = 1 Seite, kein Schlusskosten-Effekt
  * Funding-Vorzeichen: Long zahlt (r kleiner), Short erhaelt (r groesser), flat 0; Skalierung 4h = halbe 8h; letzte Bar ohne Funding
  * PF-Deckel bei 20, keine Verluste -> 20, keine Aktivitaet -> 0, keine Division durch 0 / keine RuntimeWarning (pytest -W error)
  * Trade-Zaehlung: Flip = 1 Trade, Schliessen kein Trade, 2D-Version = Zeilen einzeln
  * Sharpe/Max-DD gegen Handrechnung an kleinem Beispiel; 2D-metric_vector == Zeilen einzeln (bitgleich)
  * p_value-Formel (Beispiel: real=5, perms=[1,5,7,2] -> (1+2)/5 = 0.6), Fehlerfaelle
  * Kausalitaet der Engine: r[:k-1] haengt nicht von close[k+1:] ab (Aenderung zukuenftiger Preise aendert fruehere r nicht)
  * Determinismus: zweimal gleiches Ergebnis (bitgleich)

## Modul indicators.py (Sub-Agent "Indikatoren")
Alle Indikatoren KAUSAL: Wert an Index t nutzt nur Daten bis einschliesslich t. Warm-up = NaN (nie erfundene Werte).
Array-Funktionen (Eingabe 1D float-Array, Ausgabe np.float64-Array gleicher Laenge):
- `ema_arr(x, span)`: pandas `ewm(span=span, adjust=False, min_periods=span).mean()` -> erste span-1 Werte NaN
- `sma_arr(x, n)`: `rolling(n, min_periods=n).mean()`
- `rolling_std_arr(x, n, ddof=1)`: `rolling(n, min_periods=n).std(ddof=ddof)`
- `rsi_arr(x, n)`: Wilder-RSI. Diffs d[t] = x[t]-x[t-1] (t>=1). Start: avg_gain/avg_loss = einfacher Mittelwert der ersten n Diffs (d[1..n]) -> erster RSI-Wert an Index n; danach rekursiv avg = (avg*(n-1) + neu)/n. RSI = 100 - 100/(1+avg_gain/avg_loss); avg_loss == 0 und avg_gain > 0 -> 100; beide 0 -> 50. Index 0..n-1 NaN. (Eigene numpy-Schleife ok, deterministisch.)
- `donchian_high_arr(high, n)` = `rolling(n, min_periods=n).max().shift(1)` (Hoch der letzten n Bars OHNE aktuelle Bar), `donchian_low_arr(low, n)` analog min.
- Parameter-Pruefung: span/n ganzzahlig >= 1 (RSI >= 2 sinnvoll: n >= 1 erlauben), sonst ValueError.
Cache-Funktionen auf Bars (Indikator-Cache je Bars-Objekt, SPEC §3 "z. B. EMA je Span nur einmal"):
- `ema(bars, span)`, `sma(bars, n)`, `rolling_std(bars, n, ddof=1)`, `rsi(bars, n)` (alle auf close), `donchian_high(bars, n)` (auf high), `donchian_low(bars, n)` (auf low).
- Cache-Key: Tupel (name, *params), gespeichert in `bars.cache`. Zurueckgegebene Arrays read-only (`arr.flags.writeable = False`), damit niemand den Cache veraendert.
- `cached(bars, key, fn)` Hilfsfunktion (generisch, fuer Phase 3 wiederverwendbar).
- Tests tests/test_indicators.py: Kausalitaet je Indikator (Wert auf Serie[:k] == erste k Werte der vollen Serie, fuer viele k inkl. Grenzen, NaN-Positionen gleich), Warm-up-Laenge, EMA adjust=False (Rekursion von Hand nachgerechnet), Wilder-RSI gegen Handrechnung kleines Beispiel + Grenzfaelle (nur Anstiege -> 100, konstant -> 50), Donchian enthaelt aktuelle Bar NICHT (Spitze an t ist erst ab t+1 sichtbar), Cache: zweiter Aufruf liefert dasselbe Objekt und rechnet nicht neu (z. B. per monkeypatch Zaehler), Cache read-only, verschiedene Parameter -> verschiedene Eintraege, ungueltige Parameter -> ValueError.

## Modul lab.py + Befehl backtest (Sub-Agent "Lab-Backtest")
Strategie-Platzhalter bis Phase 3:
- `PLACEHOLDER_STRATEGIES = {"hold": hold_positions}`; `hold_positions(bars, params) -> np.ones(len(bars))` (immer long).
- `get_position_fn(name)` -> Funktion; unbekannt -> ValueError("Strategie '<name>' unbekannt. Bis Phase 3 gibt es nur 'hold'; Templates (ema_cross, ...) kommen in Phase 3.").
- `parse_params(list_of_k_eq_v) -> dict` (int wenn ganzzahlig, sonst float, sonst str; Fehlformat -> ValueError).
Fenster:
- `window_slice(bars, months) -> (start_idx, end_idx_exclusive)`: Positionen werden auf der VOLLEN Serie berechnet (Warm-up), Backtest nur ueber das Fenster: erste Bar mit t >= letzte_Bar_Zeit - pd.DateOffset(months=months). Weniger als 2 Bars im Fenster -> DataError. Daten kuerzer als Fenster -> Fenster = alle Daten + Hinweis (nicht abbrechen, aber ausgeben).
Equity-Schleife `lab_backtest(bars, pos, lab_cfg, engine_cfg, start=0, end=None) -> LabResult` (deterministisch, reine Python/numpy-Schleife ok):
- Startequity = capital. Position wird am Close jeder Bar t in [start, end) auf pos[t] gesetzt; Positionen vor `start` zaehlen NICHT (am Fensteranfang ist man flat, Einstieg an Bar `start` falls pos[start] != 0).
- Bei Positionswechsel am Close t (Preis = close[t]): alte Position schliessen, neue eroeffnen. Neue Positionsgroesse: Notional = size_frac * equity * leverage (equity zum Zeitpunkt nach dem Schliessen), Menge qty = Notional / close[t] (fest bis zum naechsten Wechsel; kein Rebalancing).
- Kosten je Seite = cost_per_side * gehandeltes Notional (Schliessen: |qty_alt| * close[t]; Oeffnen: Notional neu). Flip = Schliessen + Oeffnen = 2 Seiten. Kosten werden von der Equity abgezogen und als fees_paid summiert (Fee + Slippage; zusaetzlich fee- und slippage-Anteil getrennt ausweisen).
- Zwischen close[t] und close[t+1]: PnL = qty * (close[t+1] - close[t]) (Short: qty negativ). Funding je Bar = sign * |qty| * close[t] * funding_per_bar (Long zahlt, Short erhaelt), fuer t in [start, end-1) waehrend Position offen; funding_paid summieren (netto, kann negativ sein).
- Liquidation vereinfacht: faellt Equity <= 0, wird sie auf 0 geklemmt, Position geschlossen (ohne weitere Kosten), kein weiterer Handel bis Fensterende (im Code-Docstring dokumentieren: "vereinfachte Liquidation, kein Maintenance-Margin-Modell").
- Am Fensterende offene Position bleibt offen (mark-to-market), zaehlt NICHT als geschlossener Trade (aber als offene Position ausweisen).
- Geschlossener Trade: von Eroeffnung bis Schliessen (Wechsel oder Liquidation). Trade-PnL = Preis-PnL + anteilige Kosten (Eroeffnungs- und Schlussseite) + Funding waehrend Haltedauer. Gewinn wenn PnL > 0. Win-Rate = Gewinner / geschlossene Trades (0 geschlossene -> win_rate None, Ausgabe "n/a").
- Per-Bar-Equity-Returns fuer Kennzahlen: einfache Returns `eq[t+1]/eq[t] - 1` (endlich auch bei Liquidation; nach Equity 0 -> 0). Sharpe und Profit Factor ueber metrics (sharpe, profit_factor mit pf_cap) auf diesen Returns; Max-DD direkt aus der Equity-Kurve (inkl. Startkapital); total_return = eq_end / capital - 1. Docstring: Lab-Kennzahlen basieren auf der Equity-Kurve (einfache Returns), Research-Kennzahlen (Gates) auf Engine-Log-Returns.
- `LabResult` (dataclass): total_return, max_drawdown, win_rate, sharpe, profit_factor, n_closed_trades, fees_paid, fee_part, slippage_part, funding_paid, final_equity, equity (np.ndarray Laenge end-start), trades (Liste dicts: entry_time, exit_time, side, entry_price, exit_price, qty, pnl, reason), open_position (dict|None), liquidated (bool), n_bars, start_time, end_time.
- `run_backtest(symbol, cfg, params=None, bars=None) -> (LabResult, Bars, info)` laedt Bars via data.load_bars (falls bars None), Positionen auf voller Serie, Fenster, lab_backtest.
- `format_result(res, symbol, cfg) -> str` (nur ASCII): Kopf (Symbol, Quelle, tf, Strategie, Params, Fenster von/bis, Bars, Kapital, Hebel, Groesse, Kosten bp) + die 7 Kennzahlen in fester Reihenfolge: Gesamtreturn, Max-Drawdown, Win-Rate, Sharpe, Profit Factor, geschlossene Trades, gezahlte Fees (+ Funding, Endequity, offene Position, Liquidation ja/nein). Feste Formatierung (z. B. "%.2f %%"), damit zweimal gleicher Aufruf = identischer Text.
- cli.py: NUR den backtest-Teil aendern: Befehl backtest aus PLACEHOLDERS entfernen, `cmd_backtest(args, cfg)` registrieren (p.set_defaults(func=cmd_backtest)), Hilfetext "(Phase 2)" aus der Kurzbeschreibung entfernen. Fuer jedes Symbol aus cfg.data.symbols: run_backtest + Ausgabe; DataError je Symbol -> Meldung, weiter, Exit 1 am Ende. --params via parse_params; bei hold werden Params ignoriert (Hinweis ausgeben, falls angegeben). Beispiel in der Hilfe beibehalten + ein synthetic-Beispiel ergaenzen: `python -m strategy_desk backtest --source synthetic --synthetic 0.5 --strategy hold`.
- Bestehende Tests in tests/test_cli.py, die backtest als Platzhalter pruefen, anpassen (nur diese Stellen).
- Tests tests/test_lab.py, mindestens: hold ohne Kosten/Funding, Hebel 1, size 1 -> Endequity = capital * close[end-1]/close[start] (exakt bis Rundung); Kosten: Einstieg genau 1 Seite auf Notional; Flip = 2 Seiten (mit handgebauter pos-Serie, z. B. via eigener position_fn im Test); Funding Long negativ/Short positiv; Hebel 2 verdoppelt PnL (ohne Kosten, erste Bar); Equity klemmt bei 0 (Crash-Serie mit hohem Hebel) und danach kein Handel; Win-Rate pro geschlossenem Trade; offene Position zaehlt nicht als geschlossen; Fenster: Positionen vor start ignoriert, months-Fenster korrekt; Determinismus (zweimal identischer format_result-Text); CLI `backtest --source synthetic --synthetic 0.5 --strategy hold --root tmp` -> Exit 0, alle 7 Kennzahlen im Text inkl. "Fees"; unbekannte Strategie -> Exit 1 mit Hinweis auf Phase 3; Ausgabe ASCII.


Related: [Phasen-Uebersicht](../Phasen-Uebersicht.md), [SPEC-Text](../Spec/SPEC-Text.md)
