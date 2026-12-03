---
title: Modul nightly
tags: [strategy_desk, code]
---

# Modul nightly

Datei: `strategy_desk/nightly.py`

Nachtlauf (Befehl nightly, SPEC §8) und die Strategien-Datei state/desk.json.

Feste Reihenfolge (jeder Schritt loggt eine ASCII-Zeile mit UTC-Zeitstempel):
  1. Registry auffrischen (nur Netzquellen binance_perp/binance_spot/hyperliquid);
     Abruf-Fehler -> Warnung + gespeicherte Registry; keine Registry -> alle Symbole
     werden uebersprungen (SPEC §2: ohne Pruefung kein Backtest), der Lauf schreibt
     trotzdem seinen Bericht. synthetic/csv brauchen keine Registry.
  2. Symbole pruefen (registry.exists auf Hyperliquid x Binance), sonst ueberspringen.
  3. Daten nachladen (data.load_bars); Ladefehler -> Symbol ueberspringen, weiter.
  4. Ideen erzeugen (ideas.generate_ideas: API oder eingebaute Liste); verworfene loggen.
  5. Je Idee x Symbol Gate 1-4 (research.run_research mit dem Template der Idee).
     Jede Idee wird fuer sich bewertet - Ideen werden NIE anhand von OOS-Ergebnissen
     gegeneinander ausgewaehlt (SPEC §13); jede Idee zaehlt im OOS-Nutzungszaehler.
  6. results.jsonl + dashboard.html + brief.md (dieselbe Logik wie research).
  7. Ueberlebende (alle 4 Gates bestanden) -> state/desk.json mit Stufe "paper".

desk.json (Schema 1) wird atomar geschrieben (temp-Datei + fsync + os.replace); eine
kaputte Datei fuehrt zu einer klaren DataError und wird nie still ueberschrieben.
Bestehende Strategien behalten ihre Stufe (keine Ruecksetzung, kein Ueberspringen),
"retired" wird nie automatisch reaktiviert. Ist der Lauf nicht SPEC-konform
(config.spec_warnings / spec_warnings_g4), werden Ueberlebende nur geloggt - ausser
mit allow_nonspec (CLI --allow-nonspec, fuer Tests/Demo), dann mit spec_warnings im Eintrag.

ideas.py wird erst im Lauf importiert (Modul des Ideen-Agents, nur Vertrags-API).

## Oeffentliche Namen

- `base_template`
- `strategy_id`
- `desk_path`
- `empty_desk`
- `load_desk`
- `save_desk`
- `update_desk`
- `NightlyResult`
- `run_nightly`
- `format_summary`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
