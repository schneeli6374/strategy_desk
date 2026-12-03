---
title: Modul sweep
tags: [strategy_desk, code]
---

# Modul sweep

Datei: `strategy_desk/sweep.py`

Parameter-Sweep und Plateau-Wahl (SPEC §5).

Grundsatz: Ein echter Edge ueberlebt einen weiten Parameterbereich; ein Zufallstreffer
zerfaellt, wenn man den Wert um einen Schritt verschiebt. Deshalb wird nicht die Spitze
des Metrik-Gitters gewaehlt, sondern die Mitte des Plateaus:

1. Metrik-Gitter G (Form = Gitterform des Templates, d Achsen, C-Order wie
   engine.param_grid) je Achse nacheinander mit dem 3-Nachbarn-Mittel glaetten
   (Rand: Edge-Padding) -> smooth_grid.
2. Wahl = argmax des geglaetteten Gitters (Gleichstand -> erster Index in C-Order).
3. Plateau-Check: Anteil der Zellen mit PF > 1 >= sweep_cfg.min_frac_pf_gt_1 UND
   Plateau-Quote (geglaettet an der Wahl - Basis) / (rohe Spitze - Basis)
   >= sweep_cfg.min_plateau_ratio. Basis = 1.0 fuer das Ziel "pf", 0.0 fuer "sharpe".
   Sonst "einzelne glueckliche Spitze" -> ablehnen.

sweep_matrix ist eine reine Funktion der Returns-Matrix (keine Zufallszahlen, keine
versteckten Abhaengigkeiten) und wird spaeter von Gate 1/2/3 identisch genutzt, fuer
echte Daten wie fuer Permutationen. sweep() rechnet die Positionen auf der VOLLEN
Bars-Serie (kausal, Warm-up -> Position 0) und schneidet danach den Bewertungszeitraum
aus R heraus.

## Oeffentliche Namen

- `smooth_grid`
- `objective_base`
- `plateau_choice`
- `SweepResult`
- `sweep_matrix`
- `sweep`
- `format_sweep`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
