---
title: Modul oos_usage
tags: [strategy_desk, code]
---

# Modul oos_usage

Datei: `strategy_desk/oos_usage.py`

OOS-Nutzungszaehler gegen Multiple Testing (SPEC §13, §12).

Problem (SPEC §13 "viele Ideen auf demselben ungesehenen Jahr testen"): Jede Idee, die
Gate 3 erreicht, wird auf den Out-of-sample-Daten (Walk-forward-Bereich) bewertet. Wer
genug Ideen auf demselben OOS-Fenster ausprobiert, findet irgendwann eine, die nur durch
Zufall besteht - und benutzte OOS-Daten werden nie wieder "frisch" (SPEC §12). Dieses
Modul zaehlt deshalb dauerhaft mit, wie viele Ideen je OOS-Fenster schon bewertet wurden.

Datei: state/oos_usage.json (UTF-8, JSON-Objekt). Schluessel je OOS-Fenster:

    "<source>|<symbol>|<tf>|<wf_start_iso>|<wf_end_iso>"

(wf_start/wf_end = Oeffnungszeit der ersten / letzten Bar des Walk-forward-Bereichs aus
split.Split, ISO-8601 in UTC mit "Z", z. B. 2024-01-01T00:00:00Z). Wert:

    {"count": int, "templates": [...], "first_utc": "...", "last_utc": "..."}

- count: Anzahl Bewertungen auf genau diesem Fenster. Jede Idee (Symbol x Template), die
  Gate 3 erreicht, zaehlt +1 - auch wenn sie Gate 3 oder 4 nicht besteht, und auch, wenn
  dasselbe Template spaeter noch einmal laeuft (der Zaehler kann nicht wissen, ob sich
  dazwischen etwas geaendert hat; konservativ = jede Bewertung zaehlt).
- templates: Namen der bewerteten Templates (jeder Name einmal, Reihenfolge der ersten
  Bewertung). first_utc / last_utc: Zeitpunkt der ersten / letzten Bewertung.

Ueberlappende Fenster: Der exakte Schluessel aendert sich, sobald neue Bars dazukommen
(wf_end waechst mit jedem Nachladen). Damit der Zaehler nach einem Daten-Update nicht
scheinbar wieder bei 0 beginnt, meldet state_for() zusaetzlich die Summe ueber alle
gespeicherten Fenster mit gleicher Quelle und gleichem Symbol (Timeframe egal: gleiche
Marktdaten), deren Zeitraum sich mit dem aktuellen ueberschneidet (overlap_count).

Warnung (warning_lines): ab count > 1 "ACHTUNG Multiple Testing: auf diesem OOS-Fenster
wurden bereits N Ideen bewertet"; zusaetzlich, wenn ueberlappende Fenster mehr Bewertungen
ergeben, eine zweite Zeile mit der Gesamtzahl.

Robustheit (bewusste Entscheidung):
- Schreiben atomar: Inhalt in eine temporaere Datei im selben Ordner, flush + fsync, dann
  os.replace (alte oder neue Datei, nie eine halbe). Bei Fehlern wird die temporaere Datei
  entfernt und die alte Datei bleibt unveraendert.
- Kaputte Datei (kein gueltiges JSON/UTF-8 oder falscher Aufbau): klare Fehlermeldung
  (OOSUsageError, Unterklasse von net.DataError) mit Pfad und Abhilfe - die Datei wird
  NICHT ueberschrieben und NICHT automatisch zurueckgesetzt. Grund: Ein stiller Neustart
  bei 0 wuerde genau die Warnung unterdruecken, fuer die es den Zaehler gibt (eine
  erfundene, zu kleine Zahl, SPEC §0), und benutzte OOS-Daten waeren scheinbar wieder
  frisch (SPEC §12). Der Nutzer entscheidet selbst: Datei reparieren oder bewusst
  umbenennen/loeschen (setzt den Zaehler zurueck).
- Gleichzeitige Laeufe auf demselben state/-Ordner sind nicht gegeneinander gesperrt
  (lesen-aendern-schreiben je Idee dauert Millisekunden; im schlimmsten Fall geht eine
  Zaehlung verloren, die Datei bleibt aber gueltig).

## Oeffentliche Namen

- `OOSUsageError`
- `UsageState`
- `usage_path`
- `window_key`
- `split_key`
- `parse_key`
- `load_usage`
- `save_usage`
- `state_for`
- `lookup`
- `record`
- `warning_lines`
- `format_state`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
