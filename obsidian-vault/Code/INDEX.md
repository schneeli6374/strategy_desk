---
title: Modul-Uebersicht
tags: [strategy_desk, index]
---

# Modul-Uebersicht

Aus den Modul-Beschreibungen im Code erzeugt (`strategy_desk/`).

- [__main__](Modul-__main__.md): Einstieg: python -m strategy_desk <befehl> (SPEC §10).
- [brief](Modul-brief.md): Morgen-Brief brief.md (SPEC §7): Ueberlebende, Ablehnungen mit Grund, genau eine Entscheidung.
- [cli](Modul-cli.md): Kommandozeile: python -m strategy_desk <befehl> (SPEC §10).
- [config](Modul-config.md): Zentrale Einstellungen als Dataclasses (SPEC §0: alles per CLI ueberschreibbar).
- [dashboard](Modul-dashboard.md): dashboard.html aus den JSON-Dicts von results.jsonl (Schema v1).
- [data](Modul-data.md): Kerzendaten laden, cachen und erzeugen (SPEC §2).
- [drift](Modul-drift.md): Drift-Kill (SPEC 9): Paper-Bar-Returns gegen die Walk-forward-Erwartung pruefen.
- [engine](Modul-engine.md): Deterministische Engine (SPEC §3): Per-Bar-Returns mit Fee, Slippage und Funding,
- [gates](Modul-gates.md): Gate 1 (In-sample excellence), Gate 2 (Permutationstest), Gate 4 (Walk-forward-
- [ideas](Modul-ideas.md): Ideen-Modul (SPEC §1, §13): das Sprachmodell schlaegt vor, die Engine rechnet.
- [indicators](Modul-indicators.md): Kausale Indikatoren mit Cache je Bars-Objekt (SPEC §3).
- [lab](Modul-lab.md): Lab-Backtest (SPEC §3 "Lab-Backtest", Befehl backtest).
- [live](Modul-live.md): Live-Adapter - bewusst leere Schnittstelle (SPEC 0 und 9).
- [metrics](Modul-metrics.md): Metriken auf Per-Bar-Returns (SPEC §3) - reine numpy-Funktionen.
- [net](Modul-net.md): HTTP-Helfer mit Retries und Rate-Limit-Pausen (SPEC §2).
- [nightly](Modul-nightly.md): Nachtlauf (Befehl nightly, SPEC §8) und die Strategien-Datei state/desk.json.
- [oos_usage](Modul-oos_usage.md): OOS-Nutzungszaehler gegen Multiple Testing (SPEC §13, §12).
- [paper](Modul-paper.md): Paper-Engine (Befehl paper-tick, SPEC 9): bar-close-getriebenes Paper-Trading.
- [permute](Modul-permute.md): Bar-Permutation fuer die Permutationstests (SPEC §6 "Permutationsverfahren (exakt)").
- [promote](Modul-promote.md): Promotion-Pfad und Kill-Switch (SPEC §9, Phase 7b).
- [recheck](Modul-recheck.md): Woechentlicher Re-Check aktiver Strategien (Befehl recheck, SPEC §9, Phase 7b).
- [registry](Modul-registry.md): Ticker-Registry: Hyperliquid-Perps geschnitten mit Binance-USDT-Perps (SPEC §2).
- [report](Modul-report.md): Ergebnis-Log results.jsonl (SPEC §7, Schema v1).
- [research](Modul-research.md): Befehl research: Ideen (Templates) je Symbol durch die 4 Gates schicken (SPEC §6, §13).
- [risk](Modul-risk.md): Risikoschicht der Paper-Engine (SPEC 9 "Risiko-Regeln", Phase 7a).
- [scheduler](Modul-scheduler.md): Scheduler-Hilfe fuer den Nachtlauf (SPEC 8).
- [selftest](Modul-selftest.md): Selbsttest: die 6 Pflichttests aus SPEC §11 ohne pytest (Befehl `selftest`).
- [split](Modul-split.md): Datenaufteilung Entwicklungsfenster / Walk-forward-Bereich (SPEC §6).
- [status](Modul-status.md): status (SPEC 9): Tabelle aller Strategien mit Stufe, Tagen in der Stufe, Paper-PF/-Return, Drift-z.
- [strategies/__init__](Modul-strategies-__init__.md): Strategie-Templates und ihre Registry (SPEC §4).
- [strategies/base](Modul-strategies-base.md): Basis der Strategie-Templates (SPEC §4).
- [strategies/donchian](Modul-strategies-donchian.md): Template donchian: Breakout ueber Hoch/Tief der letzten n Bars (SPEC §4).
- [strategies/ema_cross](Modul-strategies-ema_cross.md): Template ema_cross: Long/Short-Flip bei EMA-Kreuzung (SPEC §4).
- [strategies/rsi_revert](Modul-strategies-rsi_revert.md): Template rsi_revert: Mean-Reversion mit Wilder-RSI (SPEC §4).
- [strategies/tsmom](Modul-strategies-tsmom.md): Template tsmom: Time-Series-Momentum (SPEC §4).
- [strategies/zscore_revert](Modul-strategies-zscore_revert.md): Template zscore_revert: Mean-Reversion mit z-Score (SPEC §4).
- [sweep](Modul-sweep.md): Parameter-Sweep und Plateau-Wahl (SPEC §5).
- [symbols](Modul-symbols.md): Ticker-Namen zwischen Hyperliquid (HL) und Binance (SPEC §2, Mapping z. B. kPEPE -> 1000PEPEUSDT).
- [walkforward](Modul-walkforward.md): Walk-forward (SPEC §6 Gate 3, §11) - rollende Optimierung mit strikt getrennten OOS-Folds.

Related: [INDEX](../INDEX.md)
