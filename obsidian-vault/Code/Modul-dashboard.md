---
title: Modul dashboard
tags: [strategy_desk, code]
---

# Modul dashboard

Datei: `strategy_desk/dashboard.py`

dashboard.html aus den JSON-Dicts von results.jsonl (Schema v1).

Reines HTML + inline CSS + inline SVG: kein JavaScript, keine externen Ressourcen.
render_dashboard arbeitet ausschliesslich auf Dicts (run-Zeile + idea-Zeilen), damit das
Dashboard jederzeit ohne Rechnen aus einer vorhandenen results.jsonl neu erzeugt werden kann.
Deterministisch: gleiche Eingabe -> byte-identische Ausgabe (keine aktuelle Uhrzeit).

## Oeffentliche Namen

- `render_dashboard`
- `write_dashboard`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
