"""Metriken auf Per-Bar-Returns (SPEC §3) - reine numpy-Funktionen.

Konventionen (gelten fuer alle Funktionen dieses Moduls):

- Eingabe r: Per-Bar-Returns, normalerweise die Netto-Log-Returns der Engine
  (engine.unit_returns / engine.returns_matrix). Erlaubt sind 1D (n,) oder 2D (K, n);
  gerechnet wird immer entlang der LETZTEN Achse (eine Zeile = eine Parameterkombination).
  1D -> Python-float, 2D -> np.ndarray (K,) float64.
  Der Lab-Backtest (lab.py) nutzt profit_factor/sharpe auch auf einfachen Equity-Returns;
  die Formeln sind dieselben, nur die Eingabe ist eine andere Return-Art.
- Alle Werte muessen endlich sein: NaN/inf in r -> ValueError (nie stillschweigend mit
  kaputten Zahlen weiterrechnen). Leere Reihen (n = 0) sind erlaubt und liefern 0.0.
- Bitgleichheit 1D/2D: jede Zeile eines 2D-Arrays liefert exakt (bitgleich) dasselbe
  Ergebnis wie dieselbe Zeile als 1D-Array. Dazu werden 1D-Eingaben intern als (1, n)
  gerechnet, und ALLE Summen laufen ueber _rowsum, eine deterministische paarweise
  Baumsumme aus elementweisen Additionen. Deren Ergebnis haengt nicht von K, vom
  Speicherlayout (C/Fortran, Slices R[:, a:b]) oder von numpys interner Summations-
  reihenfolge ab; die Rundungsfehler wachsen wie bei paarweiser Summation nur mit log2(n).
  Kumulierte Summen (np.cumsum) sind per Definition sequentiell und damit ebenfalls
  layout-unabhaengig; Minimum/Maximum sind exakt.
- Keine RuntimeWarnings: Divisionen laufen ueber np.divide(where=...), moegliche
  Ueberlaeufe bei absurden Eingaben sind gezielt unterdrueckt (Ergebnis dann inf bzw.
  gedeckelt).
- Positionsreihen (count_trades, perf_stats): nur Werte aus {-1, 0, +1}; NaN oder andere
  Werte -> ValueError (Warm-up als 0 kodieren, nicht als NaN).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from .config import OBJECTIVES

__all__ = [
    "profit_factor",
    "sharpe",
    "total_log_return",
    "total_return",
    "max_drawdown",
    "mean_std",
    "metric_vector",
    "metric",
    "count_trades",
    "p_value",
    "perf_stats",
]

FloatOrArray = Union[float, np.ndarray]


# ---------------------------------------------------------------------------
# Interne Helfer
# ---------------------------------------------------------------------------
def _as_2d(r: Any, name: str = "r") -> Tuple[np.ndarray, bool]:
    """Wandelt r in ein 2D-float64-Array (K, n); zweiter Wert: war die Eingabe 1D?"""
    try:
        a = np.asarray(r, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("%s: numerisches Array erwartet (%s)" % (name, exc)) from None
    if a.ndim == 1:
        a2, one = a.reshape(1, -1), True
    elif a.ndim == 2:
        a2, one = a, False
    else:
        raise ValueError("%s: 1D (n,) oder 2D (K, n) erwartet, nicht %dD" % (name, a.ndim))
    if a2.size:
        finite = np.isfinite(a2)
        if not finite.all():
            bad = int(a2.size - np.count_nonzero(finite))
            raise ValueError(
                "%s enthaelt %d nicht endliche Werte (NaN/inf) - Returns muessen endlich sein"
                % (name, bad)
            )
    return a2, one


def _out(res: np.ndarray, one: bool) -> FloatOrArray:
    """1D-Eingabe -> Python-float, 2D-Eingabe -> (K,)-Array."""
    return float(res[0]) if one else res


def _rowsum(x: np.ndarray, overwrite: bool = False) -> np.ndarray:
    """Deterministische paarweise Summe je Zeile eines 2D-Arrays (K, m) -> (K,).

    Baumsumme: Element i wird mit Element i + m//2 addiert (bei ungeradem m kommt das
    letzte Element zur letzten Teilsumme), bis eine Spalte uebrig bleibt. Es werden nur
    elementweise IEEE-Additionen verwendet, deshalb ist das Ergebnis einer Zeile
    unabhaengig von K, vom Speicherlayout und von numpys Reduktions-Interna
    (Grundlage der 1D/2D-Bitgleichheit). Fehlerwachstum wie paarweise Summation, O(log m).
    overwrite=True: x ist ein Hilfsarray des Aufrufers und darf als Puffer ueberschrieben
    werden (spart Speicher; gleiches Ergebnis). Leere Zeilen (m = 0) ergeben 0.0;
    -0.0 wird zu +0.0 normalisiert.
    """
    m = x.shape[-1]
    if m == 0:
        return np.zeros(x.shape[0], dtype=np.float64)
    if m == 1:
        return x[:, 0] + 0.0
    h = m // 2
    if overwrite:
        buf = x
        np.add(x[:, :h], x[:, h:2 * h], out=buf[:, :h])
    else:
        buf = x[:, :h] + x[:, h:2 * h]
    if m % 2:
        buf[:, h - 1] += x[:, m - 1]
    m = h
    while m > 1:
        h = m // 2
        np.add(buf[:, :h], buf[:, h:2 * h], out=buf[:, :h])
        if m % 2:
            buf[:, h - 1] += buf[:, m - 1]
        m = h
    return buf[:, 0] + 0.0


def _check_cap(pf_cap: Any) -> float:
    try:
        cap = float(pf_cap)
    except (TypeError, ValueError):
        raise ValueError("pf_cap muss eine Zahl > 0 sein, nicht %r" % (pf_cap,)) from None
    if not math.isfinite(cap) or cap <= 0:
        raise ValueError("pf_cap muss endlich und > 0 sein, nicht %r" % (pf_cap,))
    return cap


def _check_bpy(bars_per_year: Any) -> float:
    try:
        bpy = float(bars_per_year)
    except (TypeError, ValueError):
        raise ValueError(
            "bars_per_year muss eine Zahl > 0 sein, nicht %r" % (bars_per_year,)
        ) from None
    if not math.isfinite(bpy) or bpy <= 0:
        raise ValueError("bars_per_year muss endlich und > 0 sein, nicht %r" % (bars_per_year,))
    return bpy


def _check_objective(objective: Any) -> str:
    if not isinstance(objective, str) or objective not in OBJECTIVES:
        raise ValueError(
            "Optimierungsziel muss %s sein, nicht %r" % (" oder ".join(OBJECTIVES), objective)
        )
    return objective


def _fmt_index(idx: Tuple[Any, ...]) -> str:
    vals = [int(i) for i in idx]
    return str(vals[0]) if len(vals) == 1 else "(%s)" % ", ".join(str(v) for v in vals)


def _positions_array(pos: Any, name: str = "pos") -> np.ndarray:
    """Prueft eine Positionsreihe (1D oder 2D) und gibt sie als float64-Array zurueck.

    Erlaubt sind nur -1, 0, +1. NaN oder andere Werte (0.5, 2, inf ...) -> ValueError mit
    Index des ersten Problems. Ist die Eingabe schon float64, wird nicht kopiert.
    (Gemeinsame Pruefung fuer metrics und engine.validate_positions.)
    """
    try:
        p = np.asarray(pos, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "%s: numerische Positionsreihe erwartet (Werte -1, 0, +1): %s" % (name, exc)
        ) from None
    if p.ndim not in (1, 2):
        raise ValueError("%s: 1D (n,) oder 2D (K, n) erwartet, nicht %dD" % (name, p.ndim))
    ok = (p == 0.0) | (p == 1.0) | (p == -1.0)
    if not ok.all():
        nan_mask = np.isnan(p)
        n_nan = int(np.count_nonzero(nan_mask))
        if n_nan:
            first = np.unravel_index(int(np.flatnonzero(nan_mask)[0]), p.shape)
            raise ValueError(
                "%s enthaelt %d NaN-Wert(e), erster an Index %s - Positionen muessen -1, 0 "
                "oder +1 sein (Warm-up als 0 kodieren, nicht als NaN)"
                % (name, n_nan, _fmt_index(first))
            )
        first = np.unravel_index(int(np.flatnonzero(~ok)[0]), p.shape)
        raise ValueError(
            "%s enthaelt ungueltigen Wert %r an Index %s (%d ungueltige Werte) - erlaubt "
            "sind nur -1, 0, +1"
            % (name, float(p[first]), _fmt_index(first), int(np.count_nonzero(~ok)))
        )
    return p


def _pf_2d(a: np.ndarray, cap: float) -> np.ndarray:
    """Profit Factor je Zeile (Regeln siehe profit_factor)."""
    # sum(r[r > 0]) bzw. -sum(r[r < 0]); Nullen statt Ueberspringen aendern die Summe nicht
    gains = _rowsum(np.maximum(a, 0.0), overwrite=True)
    losses = 0.0 - _rowsum(np.minimum(a, 0.0), overwrite=True)
    has_loss = losses > 0.0
    pf = np.zeros(a.shape[0], dtype=np.float64)
    with np.errstate(over="ignore"):  # G / winziges L -> inf, wird unten gedeckelt
        np.divide(gains, losses, out=pf, where=has_loss)
    pf = np.where(has_loss, pf, np.where(gains > 0.0, cap, 0.0))
    return np.minimum(pf, cap)


def _mean_std_2d(a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Mittelwert und Std (ddof=1) je Zeile, zweistufig (erst Mittel, dann Abweichungen).

    n = 0 -> (0.0, 0.0); n = 1 -> (r[0], 0.0). Konstante Zeilen (min == max) bekommen
    exakt mean = Wert und std = 0.0 (sonst erzeugt die Rundung des Mittelwerts eine
    winzige Schein-Std und damit eine absurde Sharpe).
    """
    k, n = a.shape
    if n == 0:
        return np.zeros(k, dtype=np.float64), np.zeros(k, dtype=np.float64)
    mean = _rowsum(a) / n
    lo = a.min(axis=-1)
    const = lo == a.max(axis=-1)
    mean = np.where(const, lo, mean) + 0.0
    if n < 2:
        return mean, np.zeros(k, dtype=np.float64)
    dev = a - mean[:, None]
    np.multiply(dev, dev, out=dev)
    std = np.sqrt(_rowsum(dev, overwrite=True) / (n - 1))
    std = np.where(const, 0.0, std)
    return mean, std


def _sharpe_from(mean: np.ndarray, std: np.ndarray, bpy: float) -> np.ndarray:
    """mean / std * sqrt(bars_per_year); std == 0 (inkl. n < 2) -> 0.0."""
    s = np.zeros(mean.shape, dtype=np.float64)
    np.divide(mean, std, out=s, where=std > 0.0)
    return s * math.sqrt(bpy)


def _max_dd_2d(a: np.ndarray) -> np.ndarray:
    """Max-Drawdown je Zeile (siehe max_drawdown)."""
    k, n = a.shape
    if n == 0:
        return np.zeros(k, dtype=np.float64)
    cs = np.cumsum(a, axis=-1)                    # log e[t]
    peak = np.maximum.accumulate(cs, axis=-1)     # log running max von e
    np.maximum(peak, 0.0, out=peak)               # Startwert e = 1.0 (log 0) zaehlt mit
    np.subtract(cs, peak, out=cs)                 # log(e / peak) <= 0
    worst = np.min(cs, axis=-1)                   # log des tiefsten e / peak
    return 0.0 - np.expm1(worst)                  # 1 - e/peak; 0.0 - x vermeidet -0.0


# ---------------------------------------------------------------------------
# Oeffentliche Metriken (1D -> float, 2D -> (K,))
# ---------------------------------------------------------------------------
def profit_factor(r: Any, pf_cap: float = 20.0) -> FloatOrArray:
    """Profit Factor: Summe der Gewinne / Summe der Verluste, gedeckelt bei pf_cap.

    G = sum(r[r > 0]), L = -sum(r[r < 0]).
    L > 0 -> pf = G / L; L == 0 -> pf = pf_cap falls G > 0 (keine Verluste), sonst 0.0
    (keine Aktivitaet = kein Edge). Danach pf = min(pf, pf_cap).
    Keine Division durch 0, keine Warnungen. Auf Log-Returns gerechnet (SPEC §3).
    """
    cap = _check_cap(pf_cap)
    a, one = _as_2d(r)
    return _out(_pf_2d(a, cap), one)


def sharpe(r: Any, bars_per_year: float) -> FloatOrArray:
    """Annualisierte Sharpe: mean(r) / std(r, ddof=1) * sqrt(bars_per_year).

    Kein risikofreier Zins (Krypto-Perps, Funding ist schon in r enthalten).
    n < 2 oder std == 0 -> 0.0.
    """
    bpy = _check_bpy(bars_per_year)
    a, one = _as_2d(r)
    mean, std = _mean_std_2d(a)
    return _out(_sharpe_from(mean, std, bpy), one)


def total_log_return(r: Any) -> FloatOrArray:
    """Gesamt-Log-Return = sum(r)."""
    a, one = _as_2d(r)
    return _out(_rowsum(a), one)


def total_return(r: Any) -> FloatOrArray:
    """Gesamtreturn als Anteil = expm1(sum(r)) (z. B. 0.25 = +25 %).

    Nur fuer Log-Returns sinnvoll. Ueberlauf bei absurden Summen (> ca. 709) -> inf.
    """
    a, one = _as_2d(r)
    with np.errstate(over="ignore"):
        res = np.expm1(_rowsum(a))
    return _out(res, one)


def max_drawdown(r: Any) -> FloatOrArray:
    """Maximaler Drawdown als positiver Anteil (0.25 = -25 % vom Hoch), 0.0 wenn nie unter Peak.

    Definition (SPEC §3): Equity e = exp(cumsum(r)) mit Startwert 1.0 davor,
    max_dd = max(1 - e / running_peak). Gerechnet wird mathematisch identisch im
    Log-Raum: 1 - e/peak = -expm1(cumsum - running_max(0, cumsum)). Das vermeidet
    Ueberlauf von exp() und Ausloeschung bei kleinen Drawdowns. Ergebnis in [0, 1).
    Fuer Log-Returns gedacht (einfache Returns muessten erst mit log1p umgerechnet werden).
    """
    a, one = _as_2d(r)
    return _out(_max_dd_2d(a), one)


def mean_std(r: Any) -> Tuple[FloatOrArray, FloatOrArray]:
    """(Mittelwert, Std mit ddof=1) je Reihe.

    n = 0 -> (0.0, 0.0); n = 1 -> (r[0], 0.0) (Std erst ab 2 Werten definiert).
    """
    a, one = _as_2d(r)
    mean, std = _mean_std_2d(a)
    return _out(mean, one), _out(std, one)


# ---------------------------------------------------------------------------
# Optimierungsziel (zentral fuer alle Gates)
# ---------------------------------------------------------------------------
def metric_vector(
    R: Any, objective: str, bars_per_year: float, pf_cap: float = 20.0
) -> np.ndarray:
    """Optimierungsziel je Zeile der Returns-Matrix R (K, n) -> (K,) float64.

    objective: "pf" (Profit Factor, gedeckelt bei pf_cap) oder "sharpe" (annualisiert);
    alles andere -> ValueError. 1D-Eingabe wird als (1, n) behandelt und gibt (1,) zurueck.
    Diese EINE Funktion verwenden alle Gates identisch fuer echte Daten und Permutationen
    (gleiches Ziel, gleiche Deckelung, gleiche Annualisierung). Alle Argumente werden
    unabhaengig vom Ziel geprueft. Walk-forward: metric_vector(R[:, a:b], ...).argmax().
    """
    obj = _check_objective(objective)
    cap = _check_cap(pf_cap)
    bpy = _check_bpy(bars_per_year)
    a, _ = _as_2d(R, "R")
    if obj == "pf":
        return _pf_2d(a, cap)
    mean, std = _mean_std_2d(a)
    return _sharpe_from(mean, std, bpy)


def metric(r: Any, objective: str, bars_per_year: float, pf_cap: float = 20.0) -> float:
    """Optimierungsziel einer einzelnen Return-Reihe (1D) als float (= metric_vector-Zeile)."""
    a = np.asarray(r)
    if a.ndim != 1:
        raise ValueError(
            "metric: 1D-Return-Reihe erwartet, nicht %dD (fuer 2D metric_vector nutzen)" % a.ndim
        )
    return float(metric_vector(a, objective, bars_per_year, pf_cap)[0])


# ---------------------------------------------------------------------------
# Trades, p-Wert, Zusammenfassung
# ---------------------------------------------------------------------------
def count_trades(pos: Any) -> Union[int, np.ndarray]:
    """Anzahl neuer Positionen: t mit pos[t] != 0 und pos[t] != pos[t-1], pos[-1] := 0.

    Flip (+1 -> -1) = 1 neuer Trade; Schliessen (-> 0) ist kein neuer Trade; eine schon
    in Bar 0 eroeffnete Position zaehlt. 1D -> int, 2D (K, n) -> (K,) int64-Array.
    """
    p = _positions_array(pos)
    one = p.ndim == 1
    p2 = p.reshape(1, -1) if one else p
    prev = np.zeros_like(p2)
    prev[:, 1:] = p2[:, :-1]
    new = (p2 != 0.0) & (p2 != prev)
    res = np.count_nonzero(new, axis=-1).astype(np.int64)
    return int(res[0]) if one else res


def p_value(real: Any, perms: Any) -> float:
    """Permutations-p-Wert: p = (1 + #{perm >= real}) / (1 + n_perm) (SPEC §6).

    real: Skalar, perms: 1D-Folge der permutierten Werte (gleiches Ziel, gleiches Gitter).
    Gleichstand zaehlt als "mindestens so gut" (konservativ). NaN in real/perms,
    n_perm == 0 oder falsche Formen -> ValueError. Ergebnis in (0, 1].
    """
    try:
        rv = np.asarray(real, dtype=np.float64)
        pv = np.asarray(perms, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("p_value: numerische Werte erwartet (%s)" % exc) from None
    if rv.ndim != 0:
        raise ValueError("p_value: real muss ein einzelner Wert sein, nicht Form %s" % (rv.shape,))
    if pv.ndim != 1:
        raise ValueError("p_value: perms muss 1D sein, nicht Form %s" % (pv.shape,))
    if pv.size == 0:
        raise ValueError("p_value: keine Permutationen (n_perm == 0) - p-Wert nicht definiert")
    if np.isnan(rv):
        raise ValueError("p_value: realer Wert ist NaN")
    n_nan = int(np.count_nonzero(np.isnan(pv)))
    if n_nan:
        raise ValueError("p_value: perms enthaelt %d NaN-Wert(e)" % n_nan)
    k = int(np.count_nonzero(pv >= rv))
    return (1.0 + k) / (1.0 + pv.size)


def perf_stats(
    r: Any, pos: Any, bars_per_year: float, pf_cap: float = 20.0
) -> Dict[str, Any]:
    """Kennzahlen einer einzelnen Reihe (1D) als dict (feste Schluessel-Reihenfolge).

    r: Per-Bar-Returns (Log), pos: zugehoerige Positionen (gleiche Laenge).
    Schluessel: pf, sharpe, total_return, total_log_return, max_drawdown, mean, std
    (floats), n_trades, n_bars (ints). Die Werte sind bitgleich zu den Einzelfunktionen.
    """
    cap = _check_cap(pf_cap)
    bpy = _check_bpy(bars_per_year)
    a, one = _as_2d(r)
    if not one:
        raise ValueError("perf_stats: 1D-Return-Reihe erwartet (fuer 2D metric_vector nutzen)")
    p = _positions_array(pos)
    n = a.shape[1]
    if p.ndim != 1 or p.shape[0] != n:
        raise ValueError(
            "perf_stats: pos muss 1D mit Laenge %d sein (wie r), nicht Form %s" % (n, p.shape)
        )
    mean, std = _mean_std_2d(a)
    total = _rowsum(a)
    with np.errstate(over="ignore"):
        tot_ret = np.expm1(total)
    return {
        "pf": float(_pf_2d(a, cap)[0]),
        "sharpe": float(_sharpe_from(mean, std, bpy)[0]),
        "total_return": float(tot_ret[0]),
        "total_log_return": float(total[0]),
        "max_drawdown": float(_max_dd_2d(a)[0]),
        "mean": float(mean[0]),
        "std": float(std[0]),
        "n_trades": int(count_trades(p)),
        "n_bars": int(n),
    }


def format_p(p: float, alpha: Optional[float] = None) -> str:
    """p-Wert mit 4 Nachkommastellen; liegt p nah an alpha, so viele Stellen, dass die
    Anzeige nie ueber die Grenze rundet (z. B. 10/1001 = 0.00999 statt "0.0100")."""
    if alpha is None or float(p) == float(alpha):
        return "%.4f" % p
    for digits in range(4, 11):
        sp, sa = "%.*f" % (digits, p), "%.*f" % (digits, alpha)
        if sp != sa:
            return sp
    return "%.10f" % p
