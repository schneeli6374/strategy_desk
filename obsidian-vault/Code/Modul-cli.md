---
title: Modul cli
tags: [strategy_desk, code]
---

# Modul cli

Datei: `strategy_desk/cli.py`

Kommandozeile: python -m strategy_desk <befehl> (SPEC §10).

Phase 1 setzt `registry` und `fetch` um, Phase 2 den Lab-`backtest`, Phase 4a/4b
`research` (Gate 1 -> 4 mit OOS-Nutzungszaehler), Phase 6 `nightly` (Ablauf in
nightly.py, Ideen aus ideas.py, Scheduler-Hilfe aus scheduler.py), Phase 7a `paper-tick` (Ablauf in
paper.py, Drift-Kill in drift.py), Phase 7b promote/recheck/status/kill/unkill und Phase 8
`selftest` (die 6 Pflichttests aus SPEC §11 ohne pytest, Ablauf in selftest.py). Alle
Befehle sind umgesetzt; der Platzhalter-Mechanismus (PLACEHOLDERS, Exit-Code 2) bleibt fuer
kuenftige Befehle erhalten und ist derzeit leer.

Regeln (SPEC §0): Konsolenausgabe nur ASCII, Fehler als einzeilige Meldung
ohne Traceback (Exit-Code 1). data.py und registry.py werden erst innerhalb der
Befehlsfunktionen importiert (schneller Start, -h funktioniert immer).
Mit gesetzter Umgebungsvariable DESK_DEBUG=1 werden unerwartete Fehler mit
Traceback weitergereicht (nur zur Fehlersuche).

## Oeffentliche Namen

- `to_ascii`
- `out`
- `err`
- `build_parser`
- `cmd_fetch`
- `cmd_registry`
- `cmd_backtest`
- `cmd_research`
- `cmd_nightly`
- `write_outputs`
- `cmd_paper_tick`
- `cmd_status`
- `cmd_promote`
- `cmd_kill`
- `cmd_unkill`
- `cmd_recheck`
- `cmd_selftest`
- `cmd_placeholder`
- `main`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
