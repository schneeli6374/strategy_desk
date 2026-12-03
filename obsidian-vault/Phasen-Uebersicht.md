---
title: Phasen-Uebersicht
tags: [strategy_desk, phasen]
---

# Phasen-Uebersicht strategy_desk

Jede Phase hat einen eigenen Branch auf `schneeli6374/strategy_desk`, aufbauend auf der vorigen.

| Phase | Branch | Inhalt | Vertrag |
|---|---|---|---|
| 1 | phase-1 | Geruest, Config, Datenlader, Registry, CLI | (kein Vertrag) |
| 2 | phase-2 | Engine, Lab-Backtest | [Phase 2](Vertraege/Vertrag-Phase-2.md) |
| 3 | phase-3 | Strategie-Templates, Sweep | [Phase 3](Vertraege/Vertrag-Phase-3.md) |
| 4a | phase-4a | Permutation, Gate 1 und 2 | [Phase 4a](Vertraege/Vertrag-Phase-4a.md) |
| 4b | phase-4b | Walk-forward, Gate 3 und 4, OOS-Zaehler | [Phase 4b](Vertraege/Vertrag-Phase-4b.md) |
| 5 | phase-5 | results.jsonl, Dashboard, Morgen-Brief | [Phase 5](Vertraege/Vertrag-Phase-5.md) |
| 6 | phase-6 | Ideen (API), nightly, Scheduler | [Phase 6](Vertraege/Vertrag-Phase-6.md) |
| 7a | phase-7a | Paper-Engine, Risiko, Drift-Kill | [Phase 7a](Vertraege/Vertrag-Phase-7a.md) |
| 7b | phase-7b | promote, recheck, status, kill/unkill | [Phase 7b](Vertraege/Vertrag-Phase-7b.md) |
| 8 | phase-8 | selftest, SPEC-Abgleich, README, Registry-Pruefung | [Phase 8](Vertraege/Vertrag-Phase-8.md) |

## Naechster Schritt

Erweiterung "Lernen ohne Selbstbetrug" (SPEC-Nachtrag zuerst):

- Ideen-Gedaechtnis nur mit Gate-1/2-Informationen (in-sample)
- Mehrfachtest-Korrektur: strengeres alpha, je mehr Tests auf demselben OOS-Fenster
- echte Funding-/Slippage-Kalibrierung
- Kontrollkennzahl: Anteil der Strategien, die von den Gates bis Paper ueberleben
- optional frische OOS-Fenster (groesserer Umbau)

Related: [SPEC-Text](Spec/SPEC-Text.md), [SPEC-Abgleich](Spec/SPEC-Abgleich.md)
