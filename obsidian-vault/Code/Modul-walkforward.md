---
title: Modul walkforward
tags: [strategy_desk, code]
---

# Modul walkforward

Datei: `strategy_desk/walkforward.py`

Walk-forward (SPEC §6 Gate 3, §11) - rollende Optimierung mit strikt getrennten OOS-Folds.

Index-Semantik (wie engine.py): Bar t hat die Oeffnungszeit T_t, close[t] liegt am Ende von
Bar t. Per-Bar-Return r[t] = pos[t] * ln(close[t+1] / close[t]) - Kosten - Funding; r[t] ist
erst am Ende von Bar t+1 bekannt und haengt nur von Bars <= t+1 ab.

Exakte Definition (n Bars der VOLLEN Serie, D = split.dev_end = erster Walk-forward-Bar):

- Fold-Grenzen (zeitbasiert): b_0 = D. Fuer Fold k ist e_k der erste Index mit
  T >= T_{b_k} + wf_step_days Tage (n, falls keiner existiert); b_{k+1} = e_k.
  OOS-Bars der Fold k = [b_k, e_k). Die Folds ueberlappen also nie und lassen keine Luecke.
- Letzte Fold: nur behalten, wenn ihre Spanne T_{e-1} - T_b + Bar-Laenge mindestens
  wf_last_fold_min_frac * wf_step_days Tage betraegt (SPEC: >= 1/3 Schrittlaenge); sonst
  verwerfen - ihre Bars zaehlen dann NICHT als OOS (dropped_last = True).
- Entscheidungszeit: die Parameter der Fold k werden am Close von Bar b_k - 1 gewaehlt
  (letzte Bar VOR dem OOS-Bereich) und gelten ab der Position pos[b_k - 1].
- Trainingsfenster: a_k = erster Index mit T >= T_{b_k} - train_days Tage.
  Trainings-Returns = R[:, a_k : b_k - 1], also r[a_k .. b_k - 2]; jeder davon haengt nur
  von Bars <= b_k - 1 ab. Die Parameterwahl sieht damit nie eine Bar >= b_k (SPEC §11:
  OOS-Daten werden nie zur Parameterwahl derselben Fold benutzt).
- Wahl: sw_k = sweep.sweep_matrix(R[:, a_k : b_k - 1], grid, shape, objective, ...) ->
  Zeile c_k = sw_k.chosen_idx (Plateau-Mitte, SPEC §5). plateau_ok ist in Gate 3 nur
  informativ, kein Abbruchgrund. Weniger als 2 Trainings-Returns -> InsufficientData
  (Unterklasse von net.DataError).
- OOS-Returns: R und die Positionen P (engine.returns_matrix(..., return_positions=True))
  werden EINMAL auf der vollen Serie berechnet (kausal). Zusammengesetzte Positionsreihe
  pos_s (Laenge n, 0 ausserhalb der Folds): fuer jede behaltene Fold k und t in
  [b_k - 1, e_k - 1) gilt pos_s[t] = P[c_k, t]. OOS-Returns =
  engine.unit_returns(close, pos_s, engine_cfg, tf)[b_0 - 1 : e_last - 1] (Laenge = Anzahl
  OOS-Bars). Ein Parameter- oder Positionswechsel an einer Fold-Grenze kostet so korrekt
  Fee/Slippage (der Einstieg an b_0 - 1 aus flat = 1 Seite). Fold-Returns = Teilstueck
  [b_k - 1, e_k - 1). OOS-Bar j (j = b_0 .. e_last - 1) gehoert also zum Return r[j - 1]
  (Bewegung von close[j-1] nach close[j]).

Fold 0 und Gate 1/2: bei train_days = Laenge des Entwicklungsfensters ist a_0 = 0 und die
Trainings-Returns R_full[:, 0 : D - 1] sind bitgleich zu R_dev[:, 0 : D - 1] aus Gate 1/2
(dev_bars, kausale Positionen). Gate 1/2 enthalten zusaetzlich r_dev[D - 1]; wegen der
Engine-Konvention lr[n-1] = 0 (und kein Funding in der letzten Bar) besteht dieser Wert
nur aus Kosten bei einem Positionswechsel an Bar D - 1. Das ist bewusst so: Gate 1/2
sehen close[D] nie, die Walk-forward-Wahl von Fold 0 benutzt genau die Returns, deren
Kurse <= close[D - 1] sind.

Gate 3 (SPEC §6): bestanden bei PF(OOS) >= g3_min_pf UND Sharpe(OOS) >= g3_min_sharpe
UND Gesamtreturn expm1(sum) > 0 UND Anteil Folds mit Fold-Summe > 0 >= g3_min_profitable_folds.

Effizienz / Gate 4: je Serie genau EIN returns_matrix-Aufruf (R und P), je Fold nur
sweep_matrix auf einem Slice von R ("Walk-forward ist Slicing + argmax", SPEC §3).
walkforward_value nutzt denselben Kern wie run_walkforward (bitgleicher Zielwert) und
ist die Funktion, die Gate 4 auf jeder Permutation (permutiert ab D) aufruft. Alles ist
deterministisch (keine Zufallszahlen) und eine reine Funktion von Bars, Template und Config.

## Oeffentliche Namen

- `Fold`
- `WFResult`
- `fold_bounds`
- `run_walkforward`
- `walkforward_value`
- `gate3_check`
- `gate3`
- `format_folds`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
