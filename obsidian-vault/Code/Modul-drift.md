---
title: Modul drift
tags: [strategy_desk, code]
---

# Modul drift

Datei: `strategy_desk/drift.py`

Drift-Kill (SPEC 9): Paper-Bar-Returns gegen die Walk-forward-Erwartung pruefen.

Definitionen (Vertrag Phase 7a, gelten fuer Paper-Engine und Status gleichermassen):

- Einheits-Return einer Paper-Bar (unit_return_step): fuer die Bar t, deren Return erst
  mit close[t+1] bekannt wird,
      r[t] = pos[t] * ln(close[t+1] / close[t]) - |pos[t] - pos[t-1]| * cost_per_side
             - pos[t] * funding_per_bar(tf)
  Das ist exakt engine.unit_returns fuer eine Bar mit Folgebar (hold = 1); gerechnet wird
  ueber engine.unit_returns selbst, damit Paper, Gates und Walk-forward dieselbe Formel
  und dieselbe Kostendefinition nutzen (bitgleich). Vor der ersten Paper-Bar gilt pos = 0.
- Drift-z: z = (mean(r) - wf_mean) / (wf_std / sqrt(n)), n = Anzahl Paper-Bar-Returns.
- Paper-Drawdown: Max-Drawdown auf exp(cumsum(r)) mit Startwert 1.0 (positiver Anteil),
  identisch zu metrics.max_drawdown (wie wf.max_drawdown).
- Kill (check): n >= drift_min_bars UND z < drift_z_kill (strikt kleiner; z == Schwelle ist
  kein Kill) ODER Paper-Drawdown > drift_dd_factor * wf.max_drawdown (unabhaengig von n,
  nur wenn wf.max_drawdown vorhanden und > 0). Fehlende oder ungueltige WF-Kennzahlen
  fuehren nie zu einem Kill - es werden keine Zahlen erfunden; der Grund steht in reason.

Alle Texte sind ASCII.

## Oeffentliche Namen

- `DriftResult`
- `unit_return_step`
- `returns_values`
- `drift_z`
- `paper_drawdown`
- `check`
- `alarm_text`

Related: [Modul-Uebersicht](INDEX.md), [Phasen-Uebersicht](../Phasen-Uebersicht.md)
