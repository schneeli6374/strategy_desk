---
title: Vertrag Phase 4a
tags: [strategy_desk, vertrag]
---

# Phase 4a - Schnittstellen-Vertrag (verbindlich fuer alle Sub-Agents)

Repo: /home/user/strategy_desk, Branch phase-4a (NICHT committen/pushen, das macht der Koordinator).
SPEC: /tmp/claude-0/-home-user-strategy-desk/69b3f055-0672-5d40-a484-90a10bbacf65/scratchpad/spec.txt -> §0, §3 (letzter Punkt: ProcessPoolExecutor, Seeds), §5, §6 (Datenaufteilung, Gate 1, Gate 2, p-Wert, Permutationsverfahren exakt, Invarianten), §11 (Null-/Plant-Test), §13. SPEC hat Vorrang.
Scope NUR Phase 4a = Permutation, Gate 1 + 2, Datenaufteilung, research bis Gate 2. KEIN Walk-forward / Gate 3/4 (Phase 4b), kein results.jsonl/Dashboard (Phase 5), kein Ideen-Modul.

## Regeln §0
Python 3.10+, nur numpy/pandas/requests (+pytest). ASCII-Konsole, UTF-8, pathlib. Deterministisch (Seeds!). `--workers 1` muss funktionieren und identische Zahlen wie `--workers N` liefern. Multiprocessing Windows-spawn-sicher: Worker-Funktionen auf Modulebene, picklebare Argumente, kein Lambda, kein globaler Zustand ausser via Initializer. Nie Zahlen erfinden.
Lauffaehig unter Py3.13/pandas 3.0/numpy 2.5 UND Py3.10/pandas 1.5/numpy 1.26. Gegentest: /tmp/claude-0/-home-user/69b3f055-0672-5d40-a484-90a10bbacf65/scratchpad/review/venv310/bin/python (danach `find /home/user/strategy_desk -name "*cpython-310*" -delete`). Tests mit `-W error`.

## Vorhanden
- `config.GateConfig(wf_min_days=365, g1_min_pf=1.15, g1_min_sharpe=0.8, g1_min_trades=30, g1_max_pf=3.0, g1_max_sharpe=4.0, g2_alpha=0.01, seed=12345, chunk_size=50)`, `config.ResearchConfig(templates=[])` (leer = alle), `Config.gates`, `Config.research`, `Config.train_days=1460`, `Config.perm2=1000`, `Config.perm4=200`, `Config.workers=1`, `Config.engine.objective`, `Config.sweep`. config_from_args: `research --strategy a,b` -> cfg.research.templates.
- `data.Bars(df, symbol, tf, source, meta=None)` (Index UTC "t", Spalten open high low close volume; .cache wird beim Setzen von df geleert), `data.load_bars(sym, cfg)`, `data.make_synthetic(tf, n, seed, edge, start=None)`.
- `strategies.get(name)`, `strategies.names()`, Template (.name, .grid(), .position_fn(bars, params), .axes, .edge, .who_loses).
- `engine.returns_matrix(bars, position_fn, grid, engine_cfg, return_positions=False)`, `engine.unit_returns`.
- `metrics.perf_stats(r, pos, bars_per_year, pf_cap)`, `metrics.p_value(real, perms)`, `metrics.count_trades`.
- `sweep.sweep_matrix(R, grid, shape, objective, bars_per_year, engine_cfg, sweep_cfg, template_name="")` -> SweepResult (chosen_idx, chosen_params, value_at, plateau_ok, reasons, ratio, frac_pf_gt_1, metric_grid, ...); `sweep.sweep(bars, template, engine_cfg, sweep_cfg, objective=None, start=0, end=None)`.

## Festlegung Datenaufteilung (SPEC §6) - Modul split.py (Sub-Agent "Research")
- `@dataclass Split`: n_total, dev_end (D, exklusiv), dev_start_time, dev_end_time (Zeit der letzten Dev-Bar), wf_start_time, wf_end_time, dev_days, wf_days, n_dev, n_wf.
- `split_dev_wf(bars, train_days, wf_min_days) -> Split`: t0 = erste Bar-Zeit; D = erster Index mit time >= t0 + train_days Tage. Dev = Bars [0, D), WF = [D, n). Abbruch mit `InsufficientData` (Unterklasse von net.DataError, Meldung beginnt mit "insufficient_data:"), wenn Daten kuerzer als train_days (D == n oder kein Index) oder WF-Spanne (wf_end_time - wf_start_time + 1 Bar) < wf_min_days Tage.
- `dev_bars(bars, split) -> Bars`: NEUES Bars-Objekt aus df.iloc[:D].copy() (eigener leerer Cache, source/symbol/tf uebernommen, meta {"role": "dev"}). Gate 1 + 2 bekommen AUSSCHLIESSLICH dieses Objekt -> der WF-Bereich ist technisch unsichtbar (auch close[D] wird nicht gelesen; letzter Per-Bar-Return im Dev-Bereich ist 0 nach Engine-Konvention lr[n-1]=0).
- `wf_bars(bars, split)` NICHT in 4a bauen (kommt 4b) - nur Split-Metadaten.

## Modul permute.py (Sub-Agent "Permutation") - SPEC §6 exakt
- `permute_ohlc(open, high, low, close, start, seed) -> (open, high, low, close)` (np.float64-Arrays, Eingabe unveraendert):
  * Log-Preise lo, lh, ll, lc. Fuer i in [start, n): gap[i] = lo[i] - lc[i-1]; rh[i] = lh[i] - lo[i]; rl[i] = ll[i] - lo[i]; rc[i] = lc[i] - lo[i].
  * rng = np.random.default_rng(seed); p1 = rng.permutation(m), p2 = rng.permutation(m) (m = n - start; IN DIESER REIHENFOLGE gezogen).
  * gap' = gap[start:][p1]; (rh', rl', rc') = (rh, rl, rc)[start:][p2] (Tripel gemeinsam).
  * Neu aufbauen fuer i >= start (sequenziell): lo'[i] = lc'[i-1] + gap'[i]; lh'[i] = lo'[i] + rh'[i]; ll'[i] = lo'[i] + rl'[i]; lc'[i] = lo'[i] + rc'[i]; mit lc'[start-1] = lc[start-1]. Bars < start unveraendert (bitgenau). Rueckgabe exp(...) - fuer i < start die ORIGINALwerte (nicht exp(log(x))).
  * start muss in [1, n-1] liegen (start=0 nicht erlaubt: Gap braucht close[i-1]); sonst ValueError. n < 2 -> ValueError. Preise <= 0 / nicht endlich -> DataError.
  * Volume: wandert mit dem Tripel (p2).
- `permute_bars(bars, start, seed) -> Bars`: neues Bars-Objekt (gleicher Index/symbol/tf, source = bars.source, meta {"role": "perm", "seed": seed, "start": start}), eigener Cache.
- `perm_seed(base_seed, index) -> int` = base_seed + index (SPEC: Seed = Basis-Seed + Index).
- Invarianten (per Test zu belegen, SPEC §6): gleicher Startpreis (close[start-1]) und gleicher Endpreis (close[-1], bis Float-Rundung rel 1e-12); Bars vor start bitgenau unveraendert; high >= max(open, close) und low <= min(open, close) fuer alle Bars; die Multimengen von gap, rh, rl, rc sind identisch (also gleicher Mittelwert/Std der Komponenten-Returns); Mittelwert der Close-zu-Close-Log-Returns ab start identisch (Summe bleibt). Hinweis: die Std der Close-zu-Close-Returns ist NICHT exakt invariant (gap und rc werden unabhaengig gemischt) - so dokumentieren, im Test nur "nahe" (rel 10 %) pruefen.
- Gate 2 ruft permute_bars(dev, start=1, seed=perm_seed(seed, i)); Gate 4 (4b) mit start = Ende des ersten Fensters.

## Modul gates.py (Sub-Agent "Gates")
- `@dataclass GateResult`: gate (int), name (str), passed (bool), reason (str; "" wenn bestanden; ASCII, konkret mit Zahlen), metrics (dict), p_value (float|None), perm_values (np.ndarray|None), n_perm (int), n_perm_done (int), early_stopped (bool), chosen_params (dict|None), sweep (SweepResult|None), seconds (float).
- `prepare_matrix(bars, template, engine_cfg) -> (R, grid, shape)` = returns_matrix ueber template.grid() auf der GESAMTEN uebergebenen Bars-Serie.
- `gate1(dev, template, cfg) -> GateResult`: sweep_matrix auf R von dev (ganzer Dev-Bereich); an der gewaehlten Zelle (Plateau-Mitte): perf_stats der Zeile R[chosen] + count_trades der Positionen (return_positions). Bestanden wenn pf >= g1_min_pf UND sharpe >= g1_min_sharpe UND n_trades >= g1_min_trades UND plateau_ok UND pf <= g1_max_pf UND sharpe <= g1_max_sharpe. Gruende (alle zutreffenden, in fester Reihenfolge): "PF 1.08 < 1.15", "Sharpe 0.52 < 0.80", "nur 12 Trades < 30", Plateau-Gruende aus SweepResult.reasons, "verdaechtig perfekt: PF 3.4 > 3.0 (Verdacht auf Future-Data-Leak oder auswendig gelerntes Rauschen)" bzw. Sharpe analog. metrics: pf, sharpe, n_trades, total_return, max_drawdown, value_at, objective, plateau_ratio, frac_pf_gt_1.
- `gate2(dev, template, cfg, real_value=None, progress=None) -> GateResult`:
  * real = Wert der Plateau-Wahl auf den echten Dev-Daten (SweepResult.value_at; aus gate1 uebergeben oder neu berechnet).
  * n = cfg.perm2 Permutationen; fuer i in 0..n-1: perm = permute_bars(dev, start=1, seed=cfg.gates.seed + i); R_i = returns_matrix(perm, ...) mit gleichem Gitter; sw_i = sweep_matrix(R_i, ...) mit gleichem Ziel und gleicher Plateau-Wahl; perm_value[i] = sw_i.value_at (komplett neu optimiert).
  * p = metrics.p_value(real, perm_values) = (1 + #{perm >= real}) / (1 + n). Bestanden bei p < g2_alpha.
  * Unbestehbar-Pruefung vorab: wenn 1/(1+n) >= g2_alpha -> sofort nicht bestanden mit Grund "Gate 2 mit n=%d Permutationen nicht bestehbar (min. p = ...)" (keine Rechnung).
  * Frueher Abbruch (deterministisch, unabhaengig von workers): Permutationen in festen Bloecken zu cfg.gates.chunk_size in Index-Reihenfolge; nach jedem Block: wenn (1 + #{perm >= real}) / (1 + n) >= g2_alpha (kann nicht mehr bestanden werden) -> abbrechen, early_stopped=True, p_value = untere Schranke (1 + hits)/(1 + n), reason "p >= 0.0123 nach 150 von 1000 Permutationen - nicht mehr bestehbar". Sonst alle n rechnen.
  * Parallel: workers > 1 -> concurrent.futures.ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(dev.df, dev.symbol, dev.tf, dev.source, template.name, engine_cfg, sweep_cfg, objective, bars_per_year)); Worker-Funktion `_perm_value(seed)` auf Modulebene; Blockweise `pool.map` in Index-Reihenfolge. workers == 1 -> dieselbe Funktion im Prozess (ohne Pool). Ergebnisse bitgleich.
  * Fortschritt: progress-Callback (i_done, n, elapsed_s) bzw. Standard: ASCII-Zeile auf stderr je Block "Gate 2: 150/1000 Permutationen, 12.3 s, Rest ca. 70 s" (in Tests abschaltbar, z. B. progress=False).
  * metrics: real, p_value, n_perm, n_perm_done, hits, perm_mean, perm_std, perm_max.
- `run_gates_1_2(dev, template, cfg, progress=None) -> List[GateResult]`: Gate 1; nur wenn bestanden Gate 2 (Reihenfolge fest, beim ersten Durchfall abbrechen). Gleiche Funktion fuer echte Daten und Permutationen (zentral: sweep_matrix).
- Bars-Objekte fuer Permutationen immer neu (Indikator-Cache!).

## research (Sub-Agent "Research")
- `research.py`: `@dataclass ResearchResult`: symbol, template, objective, split (Split), gates (List[GateResult]), passed_all (bool, in 4a = Gate 1+2 bestanden), verdict ("bestanden bis Gate 2" / "abgelehnt in Gate 1" / "abgelehnt in Gate 2" / "insufficient_data"), reason, edge, who_loses, started_utc, seconds.
- `run_research(symbol, cfg, bars=None, progress=None) -> List[ResearchResult]`: Bars laden (data.load_bars), Split (InsufficientData -> ein Ergebnis je Template mit verdict insufficient_data, kein Absturz), dev_bars, fuer jedes Template (cfg.research.templates oder strategies.names()) unabhaengig run_gates_1_2 (keine Auswahl zwischen Ideen anhand von Ergebnissen). Fehler bei einem Template -> Ergebnis mit verdict "fehler: ..." und weiter.
- `format_research(results) -> str` (ASCII): je Symbol x Template ein Block: Edge + Wer verliert, Split (Dev von/bis, WF von/bis, Tage), Gate 1 (Kennzahlen, Wahl, Plateau), Gate 2 (p, n, hits, Laufzeit), Urteil + Grund. Am Ende Tabelle Symbol | Template | Urteil | Grund und Hinweis "Walk-forward (Gate 3+4) folgt in Phase 4b".
- cli.py: research aus PLACEHOLDERS entfernen, cmd_research; Flags vorhanden (--symbols --tf --source --train-days --perm2 --perm4 --workers --synthetic --objective --strategy). --perm4 wird in 4a akzeptiert, aber ignoriert (Hinweis). Hilfe mit Beispielaufrufen: `research --source synthetic --synthetic 0.5 --perm2 100 --workers 1` und `research --symbols BTC --tf 4h --perm2 1000 --workers 4`; Kurzbeschreibung ohne "(Phase 4a/4b)" -> "(Gate 1+2; Gate 3+4 folgen in Phase 4b)". Exit 0 wenn der Lauf technisch durchlief (auch wenn alles abgelehnt), 1 bei Fehlern.
- Synthetic: Standard 12000 x 4h ~ 5.5 Jahre -> Dev 4 J., WF ~1.5 J. ok.
- Bestehende Tests, die research als Platzhalter erwarten, anpassen.

## Null-/Plant-Test (SPEC §11; Test-Autor schreibt sie unabhaengig)
- Null: auf make_synthetic(edge=None) mit mehreren Seeds liefert Gate 2 KEINE systematisch kleinen p-Werte (Falsch-Positiv-Rate nahe alpha). Mit reduzierten Permutationen (z. B. 99 je Lauf, alpha fuer den Test 0.05) und schnellen Templates (tsmom, donchian).
- Plant: make_synthetic(edge=0.5 .. 1.0) -> passende Trendfolge-Strategie (tsmom/ema_cross/donchian) besteht Gate 2 (kleines p) mit z. B. 199 Permutationen.
- Laufzeit der Testsuite insgesamt moeglichst < 60 s; rechenintensive Tests mit `@pytest.mark.slow` markieren ist NICHT noetig, aber Datenlaenge/Permutationen klein halten (z. B. synthetic 1h/4h mit kleinem train_days ueber --set/Config).


Related: [Phasen-Uebersicht](../Phasen-Uebersicht.md), [SPEC-Text](../Spec/SPEC-Text.md)
