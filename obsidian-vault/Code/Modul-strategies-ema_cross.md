---
title: Modul strategies ema_cross
tags: [strategy_desk, code]
---

# Modul strategies ema_cross

Datei: `strategy_desk/strategies/ema_cross.py`

Template ema_cross: Long/Short-Flip bei EMA-Kreuzung (SPEC §4).

Parameter: fast (EMA-Span der schnellen Linie), mult (slow = fast * mult).
slow = int(floor(fast * mult + 0.5)) (kaufmaennisch gerundet), muss > fast sein.
ef = EMA(fast), es = EMA(slow) auf close (indicators, Cache).
pos[t] = +1 wenn ef[t] > es[t], -1 wenn ef[t] < es[t], bei Gleichheit pos[t-1]
(Start 0); 0 solange es[t] NaN ist (Warm-up: t < slow - 1).

## Oeffentliche Namen

- `slow_span`
- `positions`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
