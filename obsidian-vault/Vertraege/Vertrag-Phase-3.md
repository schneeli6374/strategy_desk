---
title: Vertrag Phase 3
tags: [strategy_desk, vertrag]
---

# Phase 3 - Schnittstellen-Vertrag (verbindlich fuer alle Sub-Agents)

Repo: /home/user/strategy_desk, Branch phase-3 (NICHT committen/pushen, das macht der Koordinator).
SPEC-Text: /tmp/claude-0/-home-user-strategy-desk/69b3f055-0672-5d40-a484-90a10bbacf65/scratchpad/spec.txt -> §0, §3 (Kausalitaet, Indikatoren), §4 (Templates), §5 (Sweep/Plateau), §11 (Kausalitaetstest). SPEC hat Vorrang.
Scope NUR Phase 3 = SPEC Anhang A: Templates (§4), Sweep + Plateau (§5). KEIN Ideen-Modul (Phase 6), KEINE Permutation/Gates (Phase 4), kein neuer CLI-Befehl.

## Regeln §0
Python 3.10+, nur numpy/pandas/requests (+pytest). Konsole nur ASCII, Dateien UTF-8, pathlib. Deterministisch. Nie Zahlen erfinden (Warm-up -> Position 0, nie aufgefuellte Preise). Lauffaehig unter Py3.13/pandas 3.0 UND Py3.10/pandas 1.5/numpy 1.26.
Gegentest-Python: /tmp/claude-0/-home-user/69b3f055-0672-5d40-a484-90a10bbacf65/scratchpad/review/venv310/bin/python (danach `find /home/user/strategy_desk -name "*cpython-310*" -delete`). Tests mit `-W error`.

## Vorhanden (Phase 1/2, nicht aendern ausser wo erlaubt)
- `data.Bars(df, symbol, tf, source)` (.close/.high/.low arrays, .cache, .bars_per_year), `data.make_synthetic(tf, n, seed, edge, start=None)`
- `indicators`: `ema(bars, span)`, `sma(bars, n)`, `rolling_std(bars, n, ddof=1)`, `rsi(bars, n)` (Wilder), `donchian_high(bars, n)` / `donchian_low(bars, n)` (Hoch/Tief der letzten n Bars OHNE aktuelle Bar), `cached(bars, key, fn)`; Warm-up = NaN; erster gueltiger Index: EMA span-1, SMA/Std n-1, RSI n, Donchian n. Arrays read-only.
- `engine`: `param_grid(axes) -> (list_of_dicts, shape)` (Einfuegereihenfolge, C-Order), `returns_matrix(bars, position_fn, grid, engine_cfg, return_positions=False) -> R (K, n)`, `validate_positions`, `unit_returns`.
- `metrics`: `metric_vector(R, objective, bars_per_year, pf_cap)`, `profit_factor(R, pf_cap)` (2D -> (K,)), `count_trades`.
- `config`: `EngineConfig` (objective "pf"|"sharpe", pf_cap), `SweepConfig(min_frac_pf_gt_1=0.5, min_plateau_ratio=0.6)`, `Config.sweep`.
- `lab`: `get_position_fn(name)`, `PLACEHOLDER_STRATEGIES={"hold": ...}`, `PARAMLESS_STRATEGIES`, `parse_params`, `run_backtest(symbol, cfg, params=None, bars=None)`.

## Paket strategy_desk/strategies/ (Sub-Agent "Templates")
- `strategies/base.py`: 
  ```python
  @dataclass(frozen=True)
  class Template:
      name: str
      axes: Dict[str, Tuple]        # Achse -> weite Standard-Werteliste (aufsteigend, Tupel); gilt zugleich als erlaubter Bereich [min, max]
      defaults: Dict[str, Any]      # Standardparameter (muessen in den Achsen liegen)
      positions: Callable[[Bars, Dict[str, Any]], np.ndarray]   # roh; float64, Werte {-1,0,1}, Laenge len(bars)
      edge: str                     # 1 Satz: warum soll das funktionieren?
      who_loses: str                # 1 Satz: wer verliert auf der Gegenseite?
      description: str
      def grid(self) -> Tuple[List[Dict], Tuple[int, ...]]: ...      # = engine.param_grid(self.axes) (rechteckig)
      def check_params(self, params: Mapping) -> Dict[str, Any]: ...  # fehlende -> defaults; unbekannt -> ValueError; Wert ausserhalb [min,max] der Achse -> ValueError; Typ: int-Achsen nur ganzzahlige Werte
      def position_fn(self, bars, params) -> np.ndarray: ...          # check_params + positions + engine.validate_positions
  ```
- `strategies/__init__.py`: Registry `REGISTRY: Dict[str, Template]`, `register(t)` (doppelter Name -> ValueError), `get(name)` (unbekannt -> ValueError mit Liste der Namen), `names() -> List[str]` (Registrierungsreihenfolge). Beim Import werden die 5 Templates registriert. Ein neues Template = eine Datei mit wenigen Zeilen + `register(...)`.
- Je Template eine Datei: `ema_cross.py`, `donchian.py`, `rsi_revert.py`, `zscore_revert.py`, `tsmom.py`. Alle Indikatoren ueber `indicators` (Cache). KAUSAL: Position an t nur aus Daten bis close[t]. Warm-up (Indikator NaN) -> Position 0 und Zustand zurueckgesetzt. Zustandsmaschinen als einfache Python/numpy-Schleife (deterministisch).

### Exakte Logik (gilt fuer Templates UND Test-Autor)
- **ema_cross** (fast, mult): `slow = int(math.floor(fast * mult + 0.5))` (muss > fast sein, sonst ValueError). `ef = ema(bars, fast)`, `es = ema(bars, slow)`. pos[t] = +1 wenn ef[t] > es[t], -1 wenn ef[t] < es[t], bei Gleichheit pos[t-1] (Start 0); 0 solange es[t] NaN (also t < slow-1). Long/Short-Flip.
  Achsen: fast (5, 8, 10, 13, 15, 20, 25, 30, 40, 50), mult (1.5, 2.0, 2.5, 3.0, 4.0, 5.0). defaults fast=20, mult=2.5.
- **donchian** (n): `hi = donchian_high(bars, n)`, `lo = donchian_low(bars, n)` (ohne aktuelle Bar). Zustand: +1 wenn close[t] > hi[t], -1 wenn close[t] < lo[t], sonst Zustand halten (ffill); 0 solange hi/lo NaN (t < n).
  Achse: n (10, 15, 20, 30, 40, 55, 70, 90, 120, 150). default n=55.
- **rsi_revert** (n, thr): `r = rsi(bars, n)`. Zwei Zustaende: L[t] = 1 wenn r[t] < thr; 0 wenn r[t] >= 50; sonst L[t-1]. S[t] = 1 wenn r[t] > 100 - thr; 0 wenn r[t] <= 50; sonst S[t-1]. NaN -> L = S = 0. pos = L - S. (thr < 50, damit nie beide Bedingungen gleichzeitig.)
  Achsen: n (7, 10, 14, 20, 28), thr (15, 20, 25, 30, 35). defaults n=14, thr=30.
- **zscore_revert** (n, z): `zs = (close - sma(bars, n)) / rolling_std(bars, n)`; std == 0 -> zs NaN (kein Signal, Zustand 0). L[t] = 1 wenn zs[t] < -z; 0 wenn zs[t] >= 0; sonst L[t-1]. S[t] = 1 wenn zs[t] > z; 0 wenn zs[t] <= 0; sonst S[t-1]. NaN -> 0. pos = L - S.
  Achsen: n (10, 20, 30, 50, 80, 120), z (1.0, 1.5, 2.0, 2.5, 3.0). defaults n=20, z=2.0.
- **tsmom** (n): pos[t] = sign(close[t] - close[t-n]) fuer t >= n (gleich -> 0), 0 fuer t < n.
  Achse: n (5, 10, 20, 30, 50, 80, 120, 180, 250). default n=50.
- Texte edge/who_loses: konkret und kurz, ASCII (z. B. ema_cross: edge "Trends halten laenger an als zufaellig erwartet (Herdenverhalten, langsame Informationsverarbeitung)."; who_loses "Spaete Gegentrend-Haendler und Mean-Reversion-Positionen, die gegen den Trend nachkaufen.").

### Anbindung an lab/backtest (Sub-Agent "Templates")
- `lab.get_position_fn(name)`: zuerst `hold` (Platzhalter bleibt), sonst `strategies.get(name).position_fn`. Fehlermeldung bei unbekanntem Namen nennt alle verfuegbaren Namen (kein "kommt in Phase 3" mehr).
- `run_backtest`: Params werden ueber `template.check_params` validiert und vervollstaendigt (defaults); im Ergebnis/Format die vollstaendigen Params zeigen.
- cli.py: backtest-Hilfe listet die Templates mit Achsen/Defaults (Epilog) und Beispiele `backtest --symbols BTC --tf 4h --strategy ema_cross --params fast=20 mult=3`, `backtest --symbols ETH --tf 4h --strategy donchian --params n=55`, `backtest --source synthetic --synthetic 0.5 --strategy tsmom --params n=50`. Nur backtest-Teil aendern. Bestehende Tests, die "kommt in Phase 3" erwarten, anpassen.

## Modul sweep.py (Sub-Agent "Sweep + Plateau")
- `smooth_grid(G) -> np.ndarray`: G hat Gitterform (d Achsen). Je Achse nacheinander (Achse 0, 1, ...): `s[i] = (x[i-1] + x[i] + x[i+1]) / 3` mit Edge-Padding (Rand: x[-1] := x[0], x[len] := x[len-1]). Achse der Laenge 1 bleibt unveraendert. NaN in G -> ValueError.
- `plateau_choice(metric_grid, pf_grid, objective, cfg_sweep) -> dict`:
  * `smoothed = smooth_grid(metric_grid)`; Wahl = `np.argmax(smoothed)` (flach, C-Order; Gleichstand -> erster Index) -> `idx` (flach) und `cell` (Tupel).
  * Basis b = 1.0 fuer objective "pf", 0.0 fuer "sharpe" (Nulllinie: PF 1 bzw. Sharpe 0).
  * `peak = max(metric_grid)` (rohe Spitze), `smoothed_at = smoothed[cell]`.
  * `ratio = (smoothed_at - b) / (peak - b)` wenn peak > b, sonst ratio = None (kein positiver Wert).
  * `frac = Anteil Zellen mit pf_grid > 1` (immer PF, unabhaengig vom Ziel).
  * `ok = frac >= cfg.min_frac_pf_gt_1 and ratio is not None and ratio >= cfg.min_plateau_ratio`.
  * `reasons`: Liste ASCII-Texte, z. B. "einzelne glueckliche Spitze (Plateau-Quote 0.42 < 0.60)", "zu wenige profitable Zellen (31 % < 50 % mit PF > 1)", "kein positiver Wert im Gitter (Spitze <= Basis)".
  * Rueckgabe dict: idx, cell, smoothed (Array), peak, smoothed_at, value_at (roher Wert an cell), ratio, frac_pf_gt_1, ok, reasons, base.
- `@dataclass SweepResult`: template (Name), objective, grid (Liste Dicts), shape, metric (flach K), metric_grid, pf_grid, smoothed, chosen_idx, chosen_params, value_at, smoothed_at, peak, ratio, frac_pf_gt_1, plateau_ok, reasons, n_bars, start, end.
- `sweep_matrix(R, grid, shape, objective, bars_per_year, engine_cfg, sweep_cfg, template_name="") -> SweepResult`: R (K, m) ist BEREITS auf den Bewertungszeitraum geschnitten; metric = metrics.metric_vector(R, objective, bars_per_year, pf_cap); pf = metrics.profit_factor(R, pf_cap); reshape auf shape; plateau_choice. (Diese Funktion nutzen spaeter Gate 1/2/3 identisch, auch auf Permutationen.)
- `sweep(bars, template, engine_cfg, sweep_cfg, objective=None, start=0, end=None) -> SweepResult`: template = Template-Objekt oder Name; objective None -> engine_cfg.objective; R = engine.returns_matrix(bars, template.position_fn, grid, engine_cfg) auf der vollen Bars-Serie (Positionen kausal, Warm-up), dann R[:, start:end] -> sweep_matrix. Weniger als 2 Bars im Bereich -> DataError.
- `format_sweep(res) -> str` (ASCII): Kopf + Metrik-Gitter als Tabelle (bei 1 Achse eine Zeile, bei 2 Achsen Matrix Zeilen = Achse 0, Spalten = Achse 1; >2 Achsen: flache Liste), gewaehlte Zelle mit [ ] markiert, Spitze mit * markiert, Plateau-Quote, Anteil PF>1, Urteil + Gruende. (Wird in Phase 5 fuers Dashboard wiederverwendet; jetzt nur Bibliothek, kein CLI-Befehl.)
- Tests tests/test_sweep.py (Sub-Agent "Sweep"): smooth_grid an kleinen Hand-Gittern (1D und 2D, Rand), plateau_choice (breites Plateau ok, einzelne Spitze abgelehnt, zu wenige PF>1 abgelehnt, peak <= Basis, sharpe-Basis 0, Gleichstand -> erster Index), sweep_matrix mit handgebautem R, sweep auf synthetischen Daten mit einem Mini-Template (im Test definiert) -> deterministisch, start/end-Slicing wirkt (anderes Fenster -> andere Werte), Ergebnis auf echtem Template (z. B. strategies.get("tsmom")), falls das Paket schon existiert (sonst pytest.importorskip).


Related: [Phasen-Uebersicht](../Phasen-Uebersicht.md), [SPEC-Text](../Spec/SPEC-Text.md)
