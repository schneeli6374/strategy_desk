---
title: Modul brief
tags: [strategy_desk, code]
---

# Modul brief

Datei: `strategy_desk/brief.py`

Morgen-Brief brief.md (SPEC §7): Ueberlebende, Ablehnungen mit Grund, genau eine Entscheidung.

Arbeitet nur auf den JSON-Dicts aus results.jsonl (Schema v1, siehe report.py): ein
run-Dict und die idea-Dicts dieses Laufs in Lauf-Reihenfolge. Damit ist der Brief aus
einer vorhandenen results.jsonl jederzeit byte-identisch neu erzeugbar (keine Uhrzeit,
kein Zufall, keine Python-Objekte).

Aufbau: Kopf (Datum, Lauf-ID, Symbole/Templates, SPEC-Warnungen), "## Ueberlebende",
"## Abgelehnt" (je Idee eine Zeile: Symbol | Template | Gate | Grund), "## Hinweise"
(Multiple Testing, insufficient_data, Fehler, Datenhinweise) und am Ende
"## Deine Entscheidung" mit genau einem Spiegelstrich. Die Entscheidung ist regelbasiert
(decision()) und waehlt nie nach OOS-Ergebnis aus: bei mehreren Ueberlebenden wird die
erste in Lauf-Reihenfolge genannt.

Fehlende Werte erscheinen als "n/a", nie als 0 (SPEC §0).

## Oeffentliche Namen

- `is_survivor`
- `is_error`
- `is_insufficient`
- `decision`
- `render_brief`
- `write_brief`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
