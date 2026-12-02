"""Deterministische Engine (SPEC §3): Per-Bar-Returns mit Fee, Slippage und Funding,
Parametergitter und Returns-Matrix R[param_kombi, bar].

Exakte Definitionen (n = Anzahl Bars, pos = Positionsreihe aus {-1, 0, +1}):

- Zeitkonvention / kein Lookahead: pos[t] wird am Close von Bar t entschieden (kennt nur
  Daten bis einschliesslich close[t]), am Close von t ausgefuehrt und von close[t] bis
  close[t+1] gehalten. r[t] haengt daher nur von close[t], close[t+1] und pos[t-1], pos[t] ab.
- Log-Return:  lr[t] = ln(close[t+1] / close[t]) fuer t = 0..n-2, lr[n-1] = 0 (kein Folgebar;
  die am Ende gehaltene Position verdient in der letzten Bar nichts mehr).
- Brutto:      gross[t] = pos[t] * lr[t]
- Umsatz:      turn[t] = |pos[t] - pos[t-1]| mit pos[-1] := 0 (Einstieg in Bar 0 = 1 Seite,
  Flip +1 -> -1 = 2 Seiten).
- Kosten:      cost[t] = turn[t] * cost_per_side (Fee + Slippage je Seite). Lineare Naeherung
  in Log-Einheiten: exakt waere ln(1 - c) je Seite, fuer c im bp-Bereich ist der Unterschied
  vernachlaessigbar (c = 6.5 bp: Abweichung ca. c^2/2 = 2e-7 je Seite). Eine am Ende offene
  Position wird NICHT kuenstlich geschlossen (keine Schlusskosten).
- Funding:     fund[t] = pos[t] * f * hold[t], f = engine_cfg.funding_per_bar(tf) (skaliert
  mit der Bar-Laenge), hold[t] = 1 fuer t < n-1, hold[n-1] = 0. Signierte Drift: Long zahlt
  (r sinkt), Short erhaelt (r steigt), flat 0.
- Netto:       r[t] = gross[t] - cost[t] - fund[t]  (in genau dieser Reihenfolge gerechnet).
  -0.0 wird zu +0.0 normalisiert (rein kosmetisch, z. B. fuer Ausgaben).
- Buchhaltung: konstante Long-Position ohne Kosten/Funding -> sum(r) = ln(close[-1]/close[0]).

Alles ist elementweise vektorisiert; pos darf 1D (n,) oder 2D (K, n) sein. Eine Zeile der
2D-Rechnung ist bitgleich zur 1D-Rechnung derselben Positionen (nur elementweise
IEEE-Operationen, keine Reduktionen). Metriken: siehe metrics.py (hier re-exportiert).
"""
from __future__ import annotations

import itertools
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np

from .config import EngineConfig
from .metrics import _positions_array
# Re-Exporte fuer die SPEC-Namen (SPEC Anhang A nennt sie in engine.py)
from .metrics import count_trades, metric, metric_vector, p_value, perf_stats  # noqa: F401
from .net import DataError

__all__ = [
    "validate_positions",
    "log_returns",
    "turnover",
    "unit_returns",
    "unit_returns_bars",
    "param_grid",
    "returns_matrix",
    # Re-Exporte aus metrics
    "metric_vector",
    "metric",
    "perf_stats",
    "count_trades",
    "p_value",
]


# ---------------------------------------------------------------------------
# Eingaben pruefen
# ---------------------------------------------------------------------------
def validate_positions(pos: Any, n: Optional[int] = None) -> np.ndarray:
    """Prueft eine Positionsreihe und gibt sie als float64-Array zurueck.

    pos: 1D (n,) oder 2D (K, n). Erlaubt sind nur -1, 0, +1; NaN oder andere Werte
    -> ValueError (mit Index des ersten Problems). n: erwartete Laenge (Anzahl Bars)
    entlang der letzten Achse; Abweichung -> ValueError. Ist pos schon float64, wird
    nicht kopiert (das Ergebnis also nicht veraendern).
    """
    p = _positions_array(pos)
    if n is not None:
        if isinstance(n, bool) or int(n) != n or n < 0:
            raise ValueError("validate_positions: n muss eine ganze Zahl >= 0 sein, nicht %r" % (n,))
        if p.shape[-1] != int(n):
            raise ValueError(
                "Positionsreihe hat Laenge %d, erwartet %d (eine Position je Bar)"
                % (p.shape[-1], int(n))
            )
    return p


def log_returns(close: Any) -> np.ndarray:
    """Log-Returns lr[t] = ln(close[t+1] / close[t]) fuer t = 0..n-2 und lr[n-1] = 0.

    close: 1D-Preisreihe (sonst ValueError). Weniger als 2 Bars, Preise <= 0, NaN/inf
    oder nicht numerisch -> net.DataError (nie Zahlen erfinden). Laenge des Ergebnisses = n.
    """
    try:
        c = np.asarray(close, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise DataError("Schlusskurse nicht numerisch: %s" % exc) from None
    if c.ndim != 1:
        raise ValueError("log_returns: 1D-Preisreihe erwartet, nicht %dD" % c.ndim)
    n = c.shape[0]
    if n < 2:
        raise DataError("zu wenige Bars fuer Returns: %d (mindestens 2 noetig)" % n)
    bad = ~(np.isfinite(c) & (c > 0.0))
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise DataError(
            "ungueltiger Schlusskurs close[%d] = %r (%d ungueltige Werte) - Preise muessen "
            "endlich und > 0 sein" % (i, float(c[i]), int(np.count_nonzero(bad)))
        )
    lr = np.empty(n, dtype=np.float64)
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        np.log(c[1:] / c[:-1], out=lr[:-1])
    lr[-1] = 0.0
    if not np.isfinite(lr).all():
        raise DataError(
            "Log-Returns nicht endlich (Preissprung ausserhalb des float64-Bereichs)"
        )
    return lr


def _turnover(p: np.ndarray) -> np.ndarray:
    """|pos[t] - pos[t-1]| mit pos[-1] := 0, entlang der letzten Achse (ohne Pruefung)."""
    return np.abs(np.diff(p, axis=-1, prepend=0.0))


def turnover(pos: Any) -> np.ndarray:
    """Umsatz je Bar: turn[t] = |pos[t] - pos[t-1]| mit pos[-1] := 0.

    Werte 0, 1 (Ein-/Ausstieg) oder 2 (Flip). 1D oder 2D, entlang der letzten Achse.
    """
    return _turnover(_positions_array(pos))


def _cost_and_funding(engine_cfg: EngineConfig, tf: str, n: int) -> Tuple[float, np.ndarray]:
    """(Kosten je Seite, Funding-Vektor f * hold) fuer n Bars."""
    cost = float(engine_cfg.cost_per_side)
    f = float(engine_cfg.funding_per_bar(tf))  # unbekannter tf -> ValueError
    if not math.isfinite(cost) or cost < 0.0:
        raise ValueError("Kosten je Seite muessen endlich und >= 0 sein, nicht %r" % cost)
    if not math.isfinite(f):
        raise ValueError("Funding je Bar muss endlich sein, nicht %r" % f)
    fvec = np.full(n, f, dtype=np.float64)
    fvec[-1] = 0.0  # hold[n-1] = 0: in der letzten Bar wird nichts mehr gehalten
    return cost, fvec


def _net_returns(
    lr: np.ndarray,
    p: np.ndarray,
    cost: float,
    fvec: np.ndarray,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """r = pos*lr - turn*cost - pos*f*hold (elementweise; p 1D oder 2D, lr/fvec 1D)."""
    r = np.multiply(p, lr, out=out)  # gross (exakt, da pos in {-1, 0, 1})
    r -= _turnover(p) * cost          # cost  (exakt, da turn in {0, 1, 2})
    r -= p * fvec                     # fund  (exakt)
    r += 0.0                          # -0.0 -> +0.0
    return r


# ---------------------------------------------------------------------------
# Per-Bar-Returns
# ---------------------------------------------------------------------------
def unit_returns(close: Any, pos: Any, engine_cfg: EngineConfig, tf: str) -> np.ndarray:
    """Netto-Per-Bar-Log-Returns r (Laenge n) nach Kosten und Funding.

    close: 1D-Preise (n Bars), pos: 1D (n,) oder 2D (K, n) -> Ergebnis in derselben Form.
    engine_cfg: EngineConfig (cost_per_side, funding_per_bar), tf: Timeframe fuer die
    Funding-Skalierung. Definitionen und Konventionen: siehe Modul-Docstring.
    Fehler: DataError (Preise), ValueError (Positionen, Laenge, tf, Kosten).
    """
    lr = log_returns(close)
    p = validate_positions(pos, lr.shape[0])
    cost, fvec = _cost_and_funding(engine_cfg, tf, lr.shape[0])
    return _net_returns(lr, p, cost, fvec)


def unit_returns_bars(bars: Any, pos: Any, engine_cfg: EngineConfig) -> np.ndarray:
    """Wie unit_returns, close und tf kommen aus dem Bars-Objekt."""
    return unit_returns(bars.close, pos, engine_cfg, bars.tf)


# ---------------------------------------------------------------------------
# Parametergitter und Returns-Matrix
# ---------------------------------------------------------------------------
def param_grid(axes: Mapping[str, Any]) -> Tuple[List[Dict[str, Any]], Tuple[int, ...]]:
    """Rechteckiges Gitter als kartesisches Produkt der Achsen.

    axes: dict Name -> Werteliste (list/tuple/range/1D-ndarray). Reihenfolge der Achsen =
    Einfuegereihenfolge des dicts; C-Order: die letzte Achse laeuft am schnellsten, d. h.
    grid[i] gehoert zur Gitterzelle np.unravel_index(i, shape).
    Rueckgabe: (Liste der Param-Dicts, Gitterform). numpy-Skalare werden zu Python-Zahlen
    (JSON-tauglich). Leere Achse oder ungueltige Werteliste -> ValueError.
    Ohne Achsen ({}): ([{}], ()) - eine einzige Kombination ohne Parameter.
    """
    if not isinstance(axes, Mapping):
        raise ValueError("param_grid: dict Name -> Werteliste erwartet, nicht %s" % type(axes).__name__)
    names: List[str] = []
    values: List[List[Any]] = []
    for name, vals in axes.items():
        if not isinstance(name, str) or not name:
            raise ValueError("param_grid: Achsenname muss ein nicht leerer String sein, nicht %r" % (name,))
        if isinstance(vals, np.ndarray):
            if vals.ndim != 1:
                raise ValueError("param_grid: Achse '%s' muss 1D sein, nicht %dD" % (name, vals.ndim))
            vals = vals.tolist()
        elif not isinstance(vals, (list, tuple, range)):
            raise ValueError(
                "param_grid: Achse '%s' braucht eine Werteliste (list/tuple/range), nicht %s"
                % (name, type(vals).__name__)
            )
        vals = [v.item() if isinstance(v, np.generic) else v for v in vals]
        if not vals:
            raise ValueError("param_grid: Achse '%s' ist leer" % name)
        names.append(name)
        values.append(vals)
    grid = [dict(zip(names, combo)) for combo in itertools.product(*values)]
    shape = tuple(len(v) for v in values)
    return grid, shape


def returns_matrix(
    bars: Any,
    position_fn: Callable[[Any, Dict[str, Any]], Any],
    grid: List[Dict[str, Any]],
    engine_cfg: EngineConfig,
    return_positions: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Returns-Matrix R[k, t] = Netto-Per-Bar-Log-Return von Parameterkombination grid[k].

    position_fn(bars, params) -> Positionsreihe (Laenge n, Werte -1/0/+1, kausal);
    params ist eine Kopie von grid[k]. grid: Liste von Param-Dicts (z. B. param_grid(...)[0]).
    R wird speichersparend direkt als (K, n) float64 befuellt, Positionen zeilenweise
    berechnet und geprueft (ungueltig -> ValueError mit den Parametern). Jede Zeile ist
    bitgleich zu unit_returns(bars.close, pos_k, engine_cfg, bars.tf).
    return_positions=True -> (R, P) mit P (K, n) float64.

    Walk-forward (spaeter): metric_vector(R[:, a:b], ...).argmax(). Hinweis: r[a] enthaelt
    die Kosten relativ zu pos[a-1] (durchgehende Position, kein kuenstlicher Neueinstieg
    am Fensteranfang) und r[b-1] den Return bis close[b].
    """
    if not callable(position_fn):
        raise ValueError("returns_matrix: position_fn muss aufrufbar sein")
    if isinstance(grid, Mapping):
        raise ValueError("returns_matrix: grid muss eine Liste von Param-Dicts sein, nicht ein dict")
    grid = list(grid)
    if not grid:
        raise ValueError("returns_matrix: leeres Parametergitter")
    for i, params in enumerate(grid):
        if not isinstance(params, Mapping):
            raise ValueError(
                "returns_matrix: grid[%d] ist kein dict (%s) - param_grid liefert "
                "(grid, shape), hier nur grid uebergeben" % (i, type(params).__name__)
            )
    lr = log_returns(bars.close)
    n = lr.shape[0]
    cost, fvec = _cost_and_funding(engine_cfg, bars.tf, n)
    k_total = len(grid)
    R = np.empty((k_total, n), dtype=np.float64)
    P = np.empty((k_total, n), dtype=np.float64) if return_positions else None
    for k, params in enumerate(grid):
        raw = position_fn(bars, dict(params))
        try:
            pos = validate_positions(raw, n)
            if pos.ndim != 1:
                raise ValueError("1D-Positionsreihe erwartet, nicht %dD" % pos.ndim)
        except ValueError as exc:
            raise ValueError(
                "returns_matrix: position_fn(%r) liefert ungueltige Positionen: %s"
                % (dict(params), exc)
            ) from exc
        _net_returns(lr, pos, cost, fvec, out=R[k])
        if P is not None:
            P[k] = pos
    if P is not None:
        return R, P
    return R
