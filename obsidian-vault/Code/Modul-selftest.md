---
title: Modul selftest
tags: [strategy_desk, code]
---

# Modul selftest

Datei: `strategy_desk/selftest.py`

Selbsttest: die 6 Pflichttests aus SPEC §11 ohne pytest (Befehl `selftest`).

Laeuft komplett im Speicher (keine Dateien, kein Netz, keine Prozesse), nur mit den
Modulen der Phasen 1-7 plus numpy/pandas - also auch dort, wo pytest fehlt (iPad/a-Shell).
Alle Daten und Permutationen haben feste Seeds -> deterministisch. Dieselben Pruefungen
laufen in der pytest-Suite ueber tests/test_selftest.py.

Die 6 Tests (je eine Funktion check_*(full=False) -> CheckResult):

1. Kausalitaet (check_causality): fuer jedes Template (strategies.names()) mit Standard-,
   Rand- (erster/letzter Gitterwert jeder Achse) und Mittel-Parametern gilt
   position_fn(bars[:k]) == position_fn(bars)[:k] bitgenau, fuer viele k inkl. der
   Warm-up-Grenze (erste Position != 0 und jeder ganzzahlige Parameterwert +-1), dazu
   "Zukunft aendern (Preise ab Bar j) aendert Positionen vor j nicht".
2. Permutations-Invarianten (check_permutation, SPEC §6): Bars vor start bitgleich,
   gleicher Start-/Endpreis (rel 1e-12), high >= max(open, close), low <= min(open, close),
   Multimengen der Komponenten (Gaps; Tripel High/Low/Close relativ zum Open gemeinsam),
   damit gleicher Mittelwert/Std je Komponente, gleicher Mittelwert der Close-Returns,
   gleicher Seed -> bitgleich, anderer Seed -> andere Reihe; Volumen wandert mit.
3. Buchhaltung (check_accounting): konstante Long-Position ohne Kosten summiert exakt zu
   ln(End/Start) (Toleranz wie pytest.approx(rel=1e-12): |x - soll| <= max(1e-12*|soll|,
   1e-12)), Short zu -ln(End/Start), auf mehreren Serien/Timeframes.
4. Null-Test (check_null): reiner Zufallsmarkt make_synthetic(edge=None), Gate 2 mit
   alpha 0.05. Begruendung: make_synthetic(edge=None) hat i.i.d. Bars (Gap 0), die
   Bar-Permutation ab Bar 1 ist daher austauschbar mit der echten Reihe; der Rang des
   echten Werts unter {real, perm_1..n} ist gleichverteilt (Gleichstand zaehlt fuer die
   Permutation) -> je Lauf P(p < alpha) <= alpha exakt, unabhaengig von Template, Gitter
   und Plateau-Wahl; der fruehe Abbruch aendert daran nichts (Laeufe mit p < alpha brechen
   nie ab). Die Laeufe (verschiedene Daten-Seeds) sind unabhaengig -> #Falsch-Positive
   <= Binomial(N, q) stochastisch, q = P(p < 0.05):
     reduziert: N = 40 Laeufe x 99 Perm.: p < 0.05 <=> hits <= 3 -> q = 0.04;
                Grenze 4: P(Bin(40, 0.04) >= 5) = 2.1 %.
     --full:    N = 60 Laeufe x 199 Perm.: p < 0.05 <=> hits <= 8 -> q = 0.045;
                Grenze 6: P(Bin(60, 0.045) >= 7) = 1.8 %.
   Eine korrekte Implementierung faellt also nur mit ~1-2 % Wahrscheinlichkeit (bei den
   festen Seeds hier deterministisch). Zusaetzlich: unverzerrte Rang-Schaetzung
   hits/n_done je Lauf, im Mittel unter H0 ca. 0.5 (Std des Mittels ca. 0.29/sqrt(N),
   <= 0.05); verlangt > 0.25 (mehr als 4 Std darunter = "systematisch klein").
5. Plant-Test (check_plant): make_synthetic mit eingepflanztem Trend (edge 0.75), Trend-
   folger tsmom/donchian; verlangt p <= 0.02 (hoechstens 1 bzw. 3 Treffer) in der grossen
   Mehrheit: reduziert >= 5 von 6 Laeufen (99 Perm.), --full >= 10 von 12 (199 Perm.).
   Unter H0 waere P(p <= 0.02) <= 0.02 je Lauf, 5 von 6 also < 1e-7: der Test trennt
   klar. Kalibrierung (tests/test_gates_spec.py): echter Plateau-PF 1.30-1.65, Maximum
   ueber 99 neu optimierte Permutationen 1.13-1.32 -> p = 1/(n+1) in allen Laeufen.
6. Walk-forward (check_walkforward): Folds aus fold_bounds ueberlappen nicht und haben
   keine Luecke (b_0 = D, b_{k+1} = e_k, jeder OOS-Bar genau einmal, Trainingsfenster
   = train_days vor b_k, endet bei b_k - 1); run_walkforward nutzt genau diese Grenzen.
   OOS-Trennung: alle Bars ab b_k veraendern -> Wahl der Folds 0..k bitgleich, OOS-Returns
   vor b_k - 1 unveraendert; Gegenprobe, dass die Veraenderung spaetere Folds wirklich
   beeinflusst (Test nicht trivial).

run_selftest(full=False, log=print) fuehrt alle 6 aus (Fehler/Exception in einem Test ->
"[FEHLT] ... FEHLER: ..." und weiter), Ausgabe nur ASCII, exit_code 0 = alle bestanden.

## Oeffentliche Namen

- `CheckResult`
- `SelftestResult`
- `check_causality`
- `check_permutation`
- `check_accounting`
- `check_null`
- `check_plant`
- `check_walkforward`
- `format_line`
- `run_selftest`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
