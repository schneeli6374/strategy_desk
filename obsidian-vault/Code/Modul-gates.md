---
title: Modul gates
tags: [strategy_desk, code]
---

# Modul gates

Datei: `strategy_desk/gates.py`

Gate 1 (In-sample excellence), Gate 2 (Permutationstest), Gate 4 (Walk-forward-
Permutation) und die Gesamtkette Gate 1 -> 4 - SPEC §6.

Gate 1 + 2 laufen AUSSCHLIESSLICH auf dem Entwicklungsfenster (Dev-Bars aus
split.dev_bars); der Walk-forward-Bereich ist fuer sie unsichtbar. Gate 3 (Modul
walkforward) und Gate 4 laufen auf der vollen Serie (Abschnitt "Gate 4" unten).

Zentrale Kette (identisch fuer echte Daten und jede Permutation):

    R  = engine.returns_matrix(bars, template.position_fn, grid, engine_cfg)
    sw = sweep.sweep_matrix(R, grid, shape, objective, bars_per_year, engine_cfg, sweep_cfg)
    Wert = sw.value_at          (roher Zielwert an der Plateau-Mitte, SPEC §5)

Gleiches Gitter (template.grid()), gleiches Ziel (cfg.engine.objective), gleiche
Plateau-Wahl, gleiche Kosten. Jede Permutation wird komplett neu optimiert.

Gate 1: Sweep auf dem ganzen Dev-Bereich; an der gewaehlten Zelle perf_stats der
Zeile R[chosen] und count_trades der zugehoerigen Positionen. Bestanden wenn
PF >= g1_min_pf, Sharpe >= g1_min_sharpe, Trades >= g1_min_trades, Plateau ok und
nicht verdaechtig perfekt (PF <= g1_max_pf, Sharpe <= g1_max_sharpe).

Gate 2: n = cfg.perm2 Bar-Permutationen des Dev-Fensters (permute.permute_bars ab
Bar 1, Seed_i = permute.perm_seed(cfg.gates.seed, i)), auf jeder die Kette oben;
p = metrics.p_value(real, perm_values) = (1 + #{perm >= real}) / (1 + n),
bestanden bei p < g2_alpha.

- Unbestehbar-Pruefung vorab: 1 / (1 + n) >= alpha -> sofort durchgefallen, keine Rechnung.
- Frueher Abbruch: Permutationen laufen in festen Bloecken zu cfg.gates.chunk_size in
  Index-Reihenfolge. Nach jedem Block ist (1 + Treffer) / (1 + n) eine untere Schranke
  fuer das endgueltige p (weitere Permutationen koennen die Trefferzahl nur erhoehen).
  Erreicht sie alpha, ist Gate 2 nicht mehr bestehbar -> Abbruch. Die Bloecke haengen
  nicht von --workers ab, deshalb sind Abbruchpunkt, perm_values und p fuer jedes
  workers bitgleich.
- Parallel (workers > 1): ProcessPoolExecutor mit Startmethode "spawn" auf ALLEN
  Plattformen (so wird unter Linux genau das getestet, was unter Windows laeuft; kein
  fork in einem Prozess mit Threads). Worker-Funktionen auf Modulebene, Daten nur ueber
  den Initializer (DataFrame, Strings, Dataclass-Configs), kein Lambda. workers == 1
  rechnet dieselbe Funktion ohne Pool im eigenen Prozess. Der Pool wird immer sauber
  geschlossen (with-Block; bei Fehlern/KeyboardInterrupt werden offene Auftraege
  storniert). Worker ignorieren SIGINT, Strg+C behandelt allein der Hauptprozess.
- Fortschritt: ASCII-Zeile auf stderr je Block mit Restzeit-Schaetzung (abschaltbar
  mit progress=False) oder eigener Callback progress(i_done, n, elapsed_s).

Gate 4 (Walk-forward-Permutation, Vertrag Phase 4b):

- D = split.dev_end (erster Walk-forward-Bar). Permutation i: permute.permute_bars(full,
  start=D, seed=permute.perm_seed(cfg.gates.seed4, i)) -> Bars < D bitgenau echt, nur der
  Walk-forward-Bereich wird permutiert. Auf JEDER Version laeuft der komplette
  Walk-forward (walkforward.walkforward_value: gleiche Folds, gleiches Gitter, gleiches
  Ziel, gleiche Plateau-Wahl, Returns-Matrix je Permutation neu). Zielwert = metrics.metric
  der zusammengesetzten OOS-Returns. real = derselbe Wert auf den echten Daten (aus Gate 3,
  WFResult.value, oder hier mit walkforward.run_walkforward berechnet).
- p = (1 + #{perm >= real}) / (1 + n), n = cfg.perm4 (SPEC: >= 200; kleiner erlaubt, dann
  config.spec_warnings_g4). alpha = gates.g4_alpha_short, wenn die OOS-Spanne
  (T[e_last - 1] - T[D] + 1 Bar, Folds aus walkforward.fold_bounds, verworfene letzte Fold
  zaehlt nicht) < gates.g4_long_oos_days Tage ist, sonst gates.g4_alpha_long
  (Grenzfall genau 730 Tage -> alpha_long).
- Unbestehbar-Pruefung vorab (1 / (1 + n) >= alpha -> durchgefallen, keine Rechnung),
  frueher Abbruch blockweise (chunk_size) und Parallelisierung exakt wie Gate 2 (dieselbe
  Blockschleife, dieselben Bloecke, spawn-Pool) -> fuer jedes workers bitgleich.
  Worker-Zustand: volles DataFrame, symbol, tf, source, D, Template-Referenz, Config
  (alles picklebar), Worker-Funktion _wf_perm_value auf Modulebene.
- Fortschritt wie Gate 2 mit dem Praefix "Gate 4:" (Gate 4 ist langsam: Restzeit-
  Schaetzung, damit man es vor dem Schlafen starten kann).

run_gates: Gate 1 -> Gate 2 (auf dev_bars) -> Gate 3 -> Gate 4 (auf der vollen Serie),
Abbruch beim ersten Durchfall. walkforward wird nur lazy (in Funktionen) importiert,
weil walkforward selbst GateResult aus diesem Modul importiert.

## Oeffentliche Namen

- `GateResult`
- `prepare_matrix`
- `gate1_check`
- `gate1`
- `gate2`
- `run_gates_1_2`
- `oos_span_days`
- `g4_alpha`
- `gate4`
- `run_gates`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
