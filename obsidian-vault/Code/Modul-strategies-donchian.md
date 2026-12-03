---
title: Modul strategies donchian
tags: [strategy_desk, code]
---

# Modul strategies donchian

Datei: `strategy_desk/strategies/donchian.py`

Template donchian: Breakout ueber Hoch/Tief der letzten n Bars (SPEC §4).

hi = donchian_high(n), lo = donchian_low(n) (letzte n Bars OHNE aktuelle Bar).
Zustand: +1 wenn close[t] > hi[t], -1 wenn close[t] < lo[t], sonst Zustand halten
(ffill, Start 0); 0 solange hi oder lo NaN ist (Warm-up: t < n).

## Oeffentliche Namen

- `positions`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
