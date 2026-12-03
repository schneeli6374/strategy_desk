"""Drift-Kill (SPEC 9): Paper-Bar-Returns gegen die Walk-forward-Erwartung pruefen.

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
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, List, Mapping, Optional

import numpy as np

from .config import EngineConfig, PaperConfig
from .net import DataError

__all__ = [
    "DriftResult",
    "unit_return_step",
    "returns_values",
    "drift_z",
    "paper_drawdown",
    "check",
    "alarm_text",
]


@dataclass
class DriftResult:
    """Ergebnis der Drift-Pruefung einer Strategie.

    kill: Strategie stoppen? z: Drift-z (None, wenn nicht berechenbar), dd: Paper-Drawdown
    (positiver Anteil), n: Anzahl Paper-Bar-Returns, reason: ASCII-Begruendung.
    """
    kill: bool
    z: Optional[float]
    dd: float
    n: int
    reason: str


# ---------------------------------------------------------------------------
# Einheits-Return einer Bar (gleiche Formel wie engine.unit_returns)
# ---------------------------------------------------------------------------
def _position(value: Any, name: str) -> float:
    """Position -1/0/+1 als float pruefen (bool, NaN, andere Werte -> ValueError)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError("%s muss -1, 0 oder +1 sein, nicht %r" % (name, value))
    v = float(value)
    if v not in (-1.0, 0.0, 1.0):
        raise ValueError("%s muss -1, 0 oder +1 sein, nicht %r" % (name, value))
    return v


def unit_return_step(
    prev_close: float,
    close: float,
    pos_prev: float,
    pos_prevprev: float,
    engine_cfg: EngineConfig,
    tf: str,
) -> float:
    """Einheits-Return der Bar mit Schlusskurs prev_close, bekannt sobald close da ist.

    = pos_prev * ln(close / prev_close) - |pos_prev - pos_prevprev| * cost_per_side
      - pos_prev * funding_per_bar(tf)
    pos_prev: Position, die von prev_close bis close gehalten wurde; pos_prevprev: Position
    davor (vor der ersten Paper-Bar 0). Gerechnet mit engine.unit_returns auf drei Bars
    (Ergebnis = r[1]), also bitgleich zur Engine. Preise <= 0 / nicht endlich -> DataError,
    ungueltige Position oder tf -> ValueError.
    """
    from .engine import unit_returns

    p1 = _position(pos_prev, "pos_prev")
    p0 = _position(pos_prevprev, "pos_prevprev")
    try:
        pc = float(prev_close)
        c = float(close)
    except (TypeError, ValueError):
        raise DataError("Schlusskurs nicht numerisch: %r / %r" % (prev_close, close)) from None
    # Bar 0 nur als Vorgaenger (Position p0), Bar 1 = gesuchte Bar, Bar 2 = Folgebar (close)
    closes = np.array([pc, pc, c], dtype=np.float64)
    pos = np.array([p0, p1, 0.0], dtype=np.float64)
    return float(unit_returns(closes, pos, engine_cfg, tf)[1])


# ---------------------------------------------------------------------------
# Kennzahlen
# ---------------------------------------------------------------------------
def returns_values(returns: Iterable[Any]) -> np.ndarray:
    """Returns als float64-Array; erlaubt Zahlen oder Ledger-Eintraege {"close_utc", "r"}.

    Nicht numerische oder nicht endliche Werte -> DataError (nie still ersetzen).
    """
    vals: List[float] = []
    for i, item in enumerate(returns if returns is not None else []):
        v = item.get("r") if isinstance(item, Mapping) else item
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise DataError("Paper-Return Nr. %d ist keine Zahl: %r" % (i, v))
        f = float(v)
        if not math.isfinite(f):
            raise DataError("Paper-Return Nr. %d ist nicht endlich: %r" % (i, v))
        vals.append(f)
    return np.asarray(vals, dtype=np.float64)


def _finite(value: Any) -> Optional[float]:
    """Endliche Zahl als float, sonst None (None, bool, Text, NaN, inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def drift_z(returns: Iterable[Any], wf_mean: Any, wf_std: Any) -> Optional[float]:
    """Drift-z = (mean(r) - wf_mean) / (wf_std / sqrt(n)).

    n == 0, wf_mean nicht endlich oder wf_std <= 0 / nicht endlich -> None (kein Wert).
    """
    r = returns_values(returns)
    n = int(r.shape[0])
    m = _finite(wf_mean)
    s = _finite(wf_std)
    if n == 0 or m is None or s is None or s <= 0.0:
        return None
    z = (float(np.mean(r)) - m) / (s / math.sqrt(n))
    return float(z) if math.isfinite(z) else None


def paper_drawdown(returns: Iterable[Any]) -> float:
    """Max-Drawdown der Paper-Equity exp(cumsum(r)), Start 1.0, als positiver Anteil.

    Identisch zu metrics.max_drawdown (gleiche Definition wie wf.max_drawdown); leer -> 0.0.
    """
    from .metrics import max_drawdown

    r = returns_values(returns)
    if r.shape[0] == 0:
        return 0.0
    return float(max_drawdown(r))


def _pct(x: float) -> str:
    return "%.2f%%" % (100.0 * x)


def check(returns: Iterable[Any], wf: Optional[Mapping[str, Any]], pc: PaperConfig) -> DriftResult:
    """Drift-Kill-Pruefung nach SPEC 9 / Vertrag Phase 7a (siehe Modul-Docstring).

    returns: Paper-Einheits-Returns (Zahlen oder Ledger-Eintraege {"close_utc", "r"}),
    wf: Walk-forward-Kennzahlen aus desk.json (mean, std, max_drawdown), pc: PaperConfig
    (drift_z_kill, drift_dd_factor, drift_min_bars).
    """
    r = returns_values(returns)
    n = int(r.shape[0])
    wf = wf if isinstance(wf, Mapping) else {}
    dd = paper_drawdown(r)
    z_lim = float(pc.drift_z_kill)
    dd_fac = float(pc.drift_dd_factor)
    min_bars = int(pc.drift_min_bars)

    kill_parts: List[str] = []
    info_parts: List[str] = []

    # --- z-Regel
    mean = _finite(wf.get("mean"))
    std = _finite(wf.get("std"))
    missing = [k for k, v in (("mean", mean), ("std", std)) if v is None]
    z: Optional[float] = None
    if missing:
        info_parts.append("WF-Kennzahlen fehlen (%s) - kein z-Kill" % ", ".join(missing))
    elif std <= 0.0:
        info_parts.append("WF-Kennzahlen fehlen/ungueltig (std=%r <= 0) - kein z-Kill" % std)
    else:
        z = drift_z(r, mean, std)
        if z is None:
            info_parts.append("z nicht berechenbar (n=%d Paper-Bars) - kein z-Kill" % n)
        elif n < min_bars:
            info_parts.append("z=%.2f, aber erst %d von %d Paper-Bars - kein z-Kill" % (z, n, min_bars))
        elif z < z_lim:
            z_txt = "%.2f" % z
            if z_txt == "%.2f" % z_lim:  # knapp unter der Schwelle: volle Genauigkeit zeigen
                z_txt = repr(z)
            kill_parts.append(
                "z=%s < %.2f (n=%d Paper-Bars, Paper-Mittel %.6f, WF-Mittel %.6f, WF-Std %.6f)"
                % (z_txt, z_lim, n, float(np.mean(r)), mean, std)
            )
        else:
            info_parts.append("z=%.2f >= %.2f (n=%d)" % (z, z_lim, n))

    # --- Drawdown-Regel (unabhaengig von n)
    wf_dd = _finite(wf.get("max_drawdown"))
    if wf_dd is None:
        info_parts.append("WF-Kennzahlen fehlen (max_drawdown) - keine Drawdown-Regel")
    elif wf_dd <= 0.0:
        info_parts.append("WF-Max-Drawdown %s <= 0 - keine Drawdown-Regel" % _pct(wf_dd))
    else:
        limit = dd_fac * wf_dd
        if dd > limit:
            kill_parts.append(
                "Paper-Drawdown %s > %.2f x WF-Max-DD %s = %s"
                % (_pct(dd), dd_fac, _pct(wf_dd), _pct(limit))
            )
        else:
            info_parts.append("Paper-Drawdown %s <= %s" % (_pct(dd), _pct(limit)))

    kill = bool(kill_parts)
    reason = "; ".join(kill_parts + info_parts) if kill else "kein Kill: " + "; ".join(info_parts)
    return DriftResult(kill=kill, z=z, dd=dd, n=n, reason=reason)


def _ascii(text: Any) -> str:
    return str(text).encode("ascii", "replace").decode("ascii")


def alarm_text(sid: str, result: DriftResult) -> str:
    """Auffaelliger, mehrzeiliger ASCII-Alarm fuer stderr (mit "!!!").

    Kein Kill -> eine unauffaellige Info-Zeile (ohne "!!!").
    """
    sid = _ascii(sid)
    z_txt = "n/a" if result.z is None else "%.2f" % result.z
    if not result.kill:
        return "Drift-Pruefung %s: %s" % (sid, _ascii(result.reason))
    parts = [p.strip() for p in _ascii(result.reason).split("; ") if p.strip()]
    bar = "!" * 72
    lines = [bar, "!!! DRIFT-KILL %s: %s" % (sid, parts[0] if parts else "")]
    lines += ["!!!   %s" % p for p in parts[1:]]
    lines += [
        "!!! z=%s | Paper-Drawdown %s | n=%d Paper-Bars" % (z_txt, _pct(result.dd), result.n),
        "!!! Strategie gestoppt (nur Paper), offene Position zum letzten Close geschlossen.",
        "!!! Stufe in desk.json bleibt unveraendert (paper_stopped gesetzt) - bitte pruefen.",
        bar,
    ]
    return "\n".join(lines)
