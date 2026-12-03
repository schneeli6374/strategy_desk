---
title: Modul registry
tags: [strategy_desk, code]
---

# Modul registry

Datei: `strategy_desk/registry.py`

Ticker-Registry: Hyperliquid-Perps geschnitten mit Binance-USDT-Perps (SPEC §2).

Nur Ticker, die auf BEIDEN Boersen handelbar sind, gelten als existent. Das Mapping
HL-Name -> Binance-Symbol beachtet Kilo-Ticker (z. B. kPEPE -> 1000PEPEUSDT) und
manuelle Overrides aus der Config. Gespeichert wird als state/registry.json (UTF-8).

Dieses Modul importiert data.py NICHT (data.py importiert registry lazy).

## Oeffentliche Namen

- `fetch_hl_meta`
- `fetch_binance_perps`
- `build_registry`
- `registry_path`
- `save_registry`
- `load_registry`
- `refresh_registry`
- `lookup`
- `exists`
- `require_tradable`
- `binance_symbol_for`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
