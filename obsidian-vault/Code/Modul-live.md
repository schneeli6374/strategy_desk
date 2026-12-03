---
title: Modul live
tags: [strategy_desk, code]
---

# Modul live

Datei: `strategy_desk/live.py`

Live-Adapter - bewusst leere Schnittstelle (SPEC 0 und 9).

Echtgeld-Handel ist nicht Teil dieses Projekts: es gibt keine Order-Ausfuehrung,
keine Netzaufrufe und keine API-/Wallet-Keys. Jede Methode wirft
``LiveTradingNotSupported`` mit einer klaren Meldung. Die Paper-Engine
(paper.py) importiert dieses Modul nie.

## Oeffentliche Namen

- `LiveTradingNotSupported`
- `LiveAdapter`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
