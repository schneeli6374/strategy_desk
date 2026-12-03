---
title: Modul research
tags: [strategy_desk, code]
---

# Modul research

Datei: `strategy_desk/research.py`

Befehl research: Ideen (Templates) je Symbol durch die 4 Gates schicken (SPEC §6, §13).

Ablauf je Symbol (run_research):

1. Bars laden (data.load_bars; fehlende Daten -> net.DataError an den Aufrufer).
2. Datenaufteilung (split.split_dev_wf): Entwicklungsfenster = erste train_days Tage,
   Rest = Walk-forward-Bereich (mindestens gates.wf_min_days Tage). Zu wenig Daten ->
   je Template ein Ergebnis mit Urteil "insufficient_data" (kein Absturz).
3. Fuer JEDES Template unabhaengig: neue Kopie der vollen Bars (eigener Indikator-Cache)
   und gates.run_gates (Gate 1 -> 2 -> 3 -> 4, Abbruch beim ersten Durchfall). Gate 1 + 2
   sehen dort nur das Entwicklungsfenster (split.dev_bars), Gate 3 + 4 den Walk-forward-
   Bereich. Ein Fehler in einem Template ergibt das Urteil "fehler: ..." und es geht mit
   dem naechsten Template weiter; meldet die Kette selbst zu wenig Daten (z. B. keine
   Walk-forward-Fold moeglich), lautet das Urteil "insufficient_data".
4. OOS-Nutzungszaehler (Modul oos_usage, SPEC §13): jede Idee, die Gate 3 erreicht (also
   die Out-of-sample-Daten benutzt hat, egal ob sie Gate 3/4 besteht), erhoeht sofort den
   dauerhaften Zaehler ihres OOS-Fensters in state/oos_usage.json. Ideen, die schon an
   Gate 1/2 scheitern, Fehler und insufficient_data zaehlen nicht (sie haben kein Urteil
   auf OOS-Daten erzeugt). Am Ende traegt jedes Ergebnis des Symbols den Stand des Zaehlers
   (ResearchResult.oos_usage); ab count > 1 warnt die Ausgabe vor Multiple Testing.
   Eine beschaedigte Zaehler-Datei bricht VOR jeder Rechnung mit klarer Meldung ab
   (oos_usage.OOSUsageError); record_usage=False schaltet das Zaehlen ab (nur fuer Tests).

Grundsatz (SPEC §6/§13): Ideen werden nie anhand von Ergebnissen - schon gar nicht von
OOS-Ergebnissen - gegeneinander ausgewaehlt oder sortiert. Jedes Template wird fuer sich
bewertet; Urteil und Grund haengen nur von der Idee selbst ab (nicht von den anderen
Ideen und nicht vom Zaehlerstand), und die Ausgabe behaelt die Reihenfolge Symbol x
Template aus der Eingabe bei, egal wie die Urteile ausfallen. Der Multiple-Testing-
Hinweis steht getrennt davon (eigener Abschnitt je Symbol und in der Zusammenfassung).

Urteile: "bestanden (alle 4 Gates)", "abgelehnt in Gate N" (N = 1..4),
"insufficient_data", "fehler: <Meldung>". passed_all ist True genau dann, wenn alle 4
Gates bestanden sind.

## Oeffentliche Namen

- `ResearchResult`
- `resolve_templates`
- `run_research`
- `format_header`
- `format_block`
- `format_usage`
- `format_symbol`
- `format_summary`
- `format_research`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
