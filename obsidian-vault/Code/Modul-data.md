---
title: Modul data
tags: [strategy_desk, code]
---

# Modul data

Datei: `strategy_desk/data.py`

Kerzendaten laden, cachen und erzeugen (SPEC §2).

Quellen: binance_perp (Standard), binance_spot (Fallback), hyperliquid, csv, synthetic.
Regeln: paginieren, Rate-Limit-Pausen, Retries (net.request_json), CSV-Cache in data/
(12 h gueltig, inkrementell, --refresh), unfertige letzte Kerze immer entfernen,
Duplikate droppen, sortieren. Fehlen Daten -> DataError, nie Zahlen erfinden.

## Oeffentliche Namen

- `Bars`
- `clean`
- `drop_unfinished`
- `fetch_binance_perp`
- `fetch_binance_spot`
- `fetch_hyperliquid`
- `load_csv`
- `make_synthetic`
- `synthetic_seed_for`
- `cache_path`
- `load_bars`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
