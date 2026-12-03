---
title: Modul permute
tags: [strategy_desk, code]
---

# Modul permute

Datei: `strategy_desk/permute.py`

Bar-Permutation fuer die Permutationstests (SPEC §6 "Permutationsverfahren (exakt)").

Verfahren (n Bars, Permutation ab Bar ``start``, 1 <= start <= n-1, m = n - start):

1. Log-Preise lo, lh, ll, lc. Fuer i in [start, n):
   gap[i] = lo[i] - lc[i-1]   (Gap: Open relativ zum vorherigen Close)
   rh[i]  = lh[i] - lo[i]     (High relativ zum Open)
   rl[i]  = ll[i] - lo[i]     (Low relativ zum Open)
   rc[i]  = lc[i] - lo[i]     (Close relativ zum Open)
2. rng = np.random.default_rng(seed); p1 = rng.permutation(m); p2 = rng.permutation(m)
   (genau in dieser Reihenfolge gezogen). gap' = gap[start:][p1]; das Tripel
   (rh', rl', rc') = (rh, rl, rc)[start:][p2] wird GEMEINSAM gemischt (zweite, unabhaengige
   Permutation). Das Volumen wandert mit dem Tripel (p2).
3. Sequenzieller Neuaufbau fuer i >= start, mit lc'[start-1] = lc[start-1]:
   lo'[i] = lc'[i-1] + gap'[i];  lh'[i] = lo'[i] + rh'[i];
   ll'[i] = lo'[i] + rl'[i];     lc'[i] = lo'[i] + rc'[i].
   Rueckgabe exp(...) fuer i >= start; fuer i < start die ORIGINALwerte (bitgenau, nicht
   exp(log(x))).

Umsetzung / Numerik:

- Der Neuaufbau ist vektorisiert, aber BITGLEICH zur sequenziellen Definition: die
  Schritte werden verschraenkt [lc[start-1], gap'[0], rc'[0], gap'[1], rc'[1], ...] in ein
  Array gelegt und mit np.cumsum akkumuliert (add.accumulate rechnet strikt von links nach
  rechts: acc[k] = acc[k-1] + x[k], also genau lo'[i] = lc'[i-1] + gap'[i] und
  lc'[i] = lo'[i] + rc'[i] in derselben Rundungsreihenfolge). lh' und ll' sind elementweise
  Additionen. Belegt per Test gegen eine woertliche Python-Schleife.
- Endpreis: die Summe sum(gap') + sum(rc') = sum(gap) + sum(rc) = lc[n-1] - lc[start-1] ist
  mathematisch exakt invariant (Teleskopsumme; die Komponenten selbst sind nach Sterbenz
  meist exakt). Numerisch entsteht nur der Rundungsfehler der 2m Additionen (waechst etwa
  mit sqrt(2m) * ulp(|lc|)); gemessen auf make_synthetic ueber 50 Seeds: 8760 Bars max.
  5.5e-14, 140000 Bars max. 3.8e-13 relativ. Der Endpreis wird NICHT nachtraeglich auf das
  Original gesetzt.
- Mittelwert der Close-zu-Close-Log-Returns ab start ist invariant (gleiche Summe). Die Std
  der Close-zu-Close-Returns ist NICHT exakt invariant, weil gap und rc unabhaengig gemischt
  werden (r'[i] = gap'[i] + rc'[i] paart Komponenten neu); exakt invariant sind die
  Multimengen von gap, rh, rl und rc (also Mittelwert/Std jeder Komponente). Ohne Gaps
  (open[i] == close[i-1], gap = 0) ist auch die Std der Close-zu-Close-Returns exakt gleich.
- High/Low-Ordnung (high >= max(open, close), low <= min(open, close)) wird im Log-Raum
  garantiert: aus lh >= max(lo, lc) folgt rh >= max(0, rc) (Gleitkomma-Subtraktion mit
  gleichem Subtrahenden rundet monoton), das Tripel bleibt zusammen, und
  lh' = lo' + rh' >= lo' + max(0, rc') = max(lo', lc') (Addition rundet monoton); analog
  fuer Low. Rundungsschutz fuer log/exp: diese sind nur "faithfully rounded" und bei
  Preisen nahe 1 (|Log-Preis| < ~2) nicht garantiert monoton. Deshalb wird (a) im Log-Raum
  rh >= 0 bzw. rh >= rc (rl analog) nur dort erzwungen, wo die Ordnung in den ORIGINAL-
  Preisen gilt, und (b) nach exp die Ordnung nur dort erzwungen, wo sie im Log-Raum gilt.
  Beides aendert Werte hoechstens um die ULP-Ungenauigkeit von log/exp und ist auf
  ueblichen Plattformen wirkungslos. Fehlerhafte Eingabe-Bars (z. B. high < close) werden
  NICHT repariert: ihr Tripel wandert unveraendert mit (keine erfundenen Werte).

Seeds: perm_seed(base_seed, index) = base_seed + index (SPEC §3: Seed = Basis-Seed + Index),
gleicher Seed -> bitgleiches Ergebnis, unabhaengig von Prozess/Worker.

## Oeffentliche Namen

- `permute_ohlc`
- `permute_bars`
- `perm_seed`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
