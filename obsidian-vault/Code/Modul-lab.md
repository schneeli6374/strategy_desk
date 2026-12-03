---
title: Modul lab
tags: [strategy_desk, code]
---

# Modul lab

Datei: `strategy_desk/lab.py`

Lab-Backtest (SPEC §3 "Lab-Backtest", Befehl backtest).

Deterministische Equity-Schleife mit Fees, Slippage und Funding fuer EINE
Positionsreihe, so wie ein Mensch einen Backtest liest: Startkapital, Hebel,
Positionsgroesse als Anteil des freien Kapitals, Gesamtreturn, Max-Drawdown,
Win-Rate je geschlossenem Trade, Sharpe, Profit Factor, Anzahl Trades, Fees.

Abgrenzung zu den Research-Kennzahlen:
  * Lab-Kennzahlen (dieses Modul) basieren auf der Equity-Kurve in Geld
    (einfache Returns je Bar, Hebel und Positionsgroesse wirken).
  * Research-Kennzahlen (Gates, engine.py/metrics.py) basieren auf den
    Engine-Log-Returns je Bar (Position in {-1, 0, +1}, ohne Hebel).
Beide nutzen dieselben Kosten-Parameter (EngineConfig) und dieselbe Konvention
"Position pos[t] wird am Close von Bar t entschieden und ausgefuehrt".

Strategien: der Platzhalter `hold` (immer long, ohne Parameter) und die
Templates aus strategy_desk.strategies (ema_cross, donchian, rsi_revert,
zscore_revert, tsmom). Template-Parameter werden ueber Template.check_params
geprueft und mit den Standardwerten vervollstaendigt (resolve_strategy).
Die Positionsreihe wird immer auf der VOLLEN Serie berechnet (Warm-up der
Indikatoren), gehandelt wird nur im Fenster der letzten N Monate.

## Oeffentliche Namen

- `hold_positions`
- `strategy_names`
- `get_position_fn`
- `resolve_strategy`
- `parse_params`
- `format_params`
- `window_info`
- `window_slice`
- `LabResult`
- `lab_backtest`
- `run_backtest`
- `format_result`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
