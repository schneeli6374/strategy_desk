---
title: Modul report
tags: [strategy_desk, code]
---

# Modul report

Datei: `strategy_desk/report.py`

Ergebnis-Log results.jsonl (SPEC §7, Schema v1).

Jeder research-Lauf haengt an <root>/results/<YYYY-MM-DD>/results.jsonl an (Datum = UTC-
Datum des Laufstarts; nie ueberschreiben): zuerst je Idee (Symbol x Template) eine Zeile
{"type": "idea", ...}, danach GENAU EINE Zeile {"type": "run", "schema": 1, ...}. run_id
verbindet beide. Eine run-Zeile markiert einen vollstaendigen Lauf; idea-Zeilen ohne
run-Zeile (abgebrochener Lauf) werden von select_run ignoriert.

Zeilenformat: json.dumps(..., ensure_ascii=False, sort_keys=True, allow_nan=False), UTF-8.
numpy-Typen -> Python, NaN/inf -> null (nie 0 einsetzen), Zeiten ISO-UTC
("YYYY-MM-DDTHH:MM:SSZ"). Weil sort_keys die Reihenfolge von Objekt-Schluesseln aendert,
traegt SWEEP zusaetzlich "axis_names" (Achsenreihenfolge passend zu "shape").

dashboard.py und brief.py arbeiten nur auf den hier erzeugten Dicts (load_jsonl +
select_run), nicht auf Python-Objekten - Neu-Erzeugen ohne Rechnen ist damit trivial.

## Oeffentliche Namen

- `iso_utc`
- `to_jsonable`
- `dumps`
- `new_run_id`
- `results_dir`
- `settings_of`
- `serialize_sweep`
- `thin_indices`
- `serialize_wf`
- `serialize_gate`
- `serialize_result`
- `build_run_record`
- `append_jsonl`
- `write_run`
- `validate_idea`
- `validate_run`
- `load_jsonl`
- `select_run`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
