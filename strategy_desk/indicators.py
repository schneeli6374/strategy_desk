"""Kausale Indikatoren mit Cache je Bars-Objekt (SPEC §3).

Regeln (SPEC §3 "Alle Indikatoren kausal ... Indikator-Cache je Bars-Objekt"):

* Kausal: der Wert an Index t nutzt nur Daten bis einschliesslich Index t. Daraus folgt
  fuer jede Funktion f und jedes k: ``f(x[:k]) == f(x)[:k]`` (gleiche Werte, gleiche
  NaN-Positionen). Kein Lookahead, kein zentriertes Fenster, kein Rueckwaerts-Fuellen.
* Warm-up = NaN. Solange nicht genug Daten vorliegen, steht dort NaN - nie ein
  aufgefuellter oder erfundener Wert. Warm-up-Laengen (Anzahl fuehrender NaN bei
  endlicher Eingabe):

    ema_arr(x, span)           span - 1   (pandas ewm, adjust=False, min_periods=span)
    sma_arr(x, n)              n - 1      (rolling(n, min_periods=n).mean())
    rolling_std_arr(x, n, d)   n - 1      (Definition wie rolling(n, min_periods=n).std(ddof=d),
                                          numerisch stabil selbst gerechnet, siehe dort)
    rsi_arr(x, n)              n          (Wilder, erster Wert an Index n)
    donchian_high_arr(h, n)    n          (rolling max der letzten n Bars, shift(1))
    donchian_low_arr(l, n)     n          (rolling min der letzten n Bars, shift(1))

* Eingaben werden als np.float64 gelesen (1D). Ausgaben sind neue, beschreibbare
  np.float64-Arrays gleicher Laenge; die Eingabe wird nie veraendert.
* NaN-Politik: inf -> ValueError. NaN ist nur als fuehrender Block erlaubt (z. B. das
  Warm-up eines vorgelagerten Indikators, damit sich Indikatoren verketten lassen); der
  Indikator wird dann auf dem endlichen Rest berechnet und der fuehrende Block bleibt
  NaN. NaN nach dem ersten endlichen Wert -> ValueError (pandas wuerde sonst still
  fortschreiben, also Werte erfinden).
* Parameter (span, n) muessen ganzzahlig und >= 1 sein; 20 und 20.0 sind gleichwertig,
  2.5, 0, True, "20" usw. -> ValueError. ddof ganzzahlig >= 0 und kleiner als n.

Cache (je Bars-Objekt, in ``bars.cache``):

* Key = Tupel ``(name, *params)`` mit normalisierten int-Parametern:
  ``("ema", span)``, ``("sma", n)``, ``("rolling_std", n, ddof)``, ``("rsi", n)`` - alle
  auf close -, ``("donchian_high", n)`` auf high, ``("donchian_low", n)`` auf low.
  Diese Namen sind fuer dieses Modul reserviert; eigene Eintraege (Phase 3) ueber
  ``cached`` brauchen eigene Namen.
* Zurueckgegebene Arrays sind read-only (``flags.writeable = False``); der zweite Aufruf
  mit gleichen Parametern liefert dasselbe Objekt ohne Neuberechnung.
* Der Cache setzt voraus, dass ``bars.df`` nach dem Erzeugen nicht mehr veraendert
  wird (Bars gilt als unveraenderlich; neue Daten = neues Bars-Objekt).
"""
from __future__ import annotations

import math
import numbers
from itertools import accumulate
from typing import Any, Callable, Hashable, Tuple

import numpy as np
import pandas as pd

__all__ = [
    "ema_arr",
    "sma_arr",
    "rolling_std_arr",
    "rsi_arr",
    "donchian_high_arr",
    "donchian_low_arr",
    "cached",
    "ema",
    "sma",
    "rolling_std",
    "rsi",
    "donchian_high",
    "donchian_low",
]


# ---------------------------------------------------------------------------
# Pruefung und Normalisierung
# ---------------------------------------------------------------------------
def _int_param(value: Any, what: str, minimum: int) -> int:
    """Normalisiert einen ganzzahligen Parameter (int, np.integer oder ganzzahliger float).

    bool, Strings, None, nicht endliche oder nicht ganzzahlige Werte und Werte unter
    ``minimum`` -> ValueError.
    """
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("%s muss eine ganze Zahl >= %d sein (erhalten: %s)" % (what, minimum, ascii(value)))
    if isinstance(value, numbers.Integral):
        v = int(value)
    elif isinstance(value, numbers.Real):
        f = float(value)
        if not math.isfinite(f) or not f.is_integer():
            raise ValueError("%s muss eine ganze Zahl >= %d sein (erhalten: %s)" % (what, minimum, ascii(value)))
        v = int(f)
    else:
        raise ValueError("%s muss eine ganze Zahl >= %d sein (erhalten: %s)" % (what, minimum, ascii(value)))
    if v < minimum:
        raise ValueError("%s muss eine ganze Zahl >= %d sein (erhalten: %s)" % (what, minimum, ascii(value)))
    return v


def _window(value: Any, func: str, pname: str = "n") -> int:
    """Fensterlaenge/Span: ganzzahlig >= 1, als int."""
    return _int_param(value, "%s: %s" % (func, pname), 1)


def _std_params(n: Any, ddof: Any) -> Tuple[int, int]:
    """(n, ddof) fuer rolling_std: n >= 1, ddof >= 0, ddof < n (sonst nur NaN)."""
    w = _window(n, "rolling_std")
    d = _int_param(ddof, "rolling_std: ddof", 0)
    if d >= w:
        raise ValueError(
            "rolling_std: ddof (%d) muss kleiner als n (%d) sein, sonst ist die Std ueberall undefiniert" % (d, w)
        )
    return w, d


def _as_input(x: Any, func: str) -> Tuple[np.ndarray, int]:
    """Eingabe als 1D-np.float64 plus Index des ersten endlichen Werts.

    inf -> ValueError; NaN nur als fuehrender Block, sonst ValueError.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("%s: Eingabe muss 1D sein (erhalten: %d Dimensionen)" % (func, arr.ndim))
    finite = np.isfinite(arr)
    if finite.all():
        return arr, 0
    if np.isinf(arr).any():
        raise ValueError("%s: Eingabe enthaelt inf" % func)
    if not finite.any():
        return arr, arr.size  # nur NaN -> Ausgabe nur NaN
    first = int(np.argmax(finite))
    if not finite[first:].all():
        raise ValueError(
            "%s: Eingabe enthaelt NaN nach dem ersten gueltigen Wert (Index %d); "
            "erlaubt ist NaN nur als fuehrender Block (Warm-up)" % (func, first + int(np.argmin(finite[first:])))
        )
    return arr, first


def _apply(x: Any, func: str, core: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Berechnet ``core`` auf dem endlichen Teil der Eingabe; fuehrende NaN bleiben NaN.

    Liefert immer ein neues, beschreibbares np.float64-Array gleicher Laenge.
    """
    arr, first = _as_input(x, func)
    out = np.full(arr.size, np.nan, dtype=np.float64)
    if first < arr.size:
        out[first:] = core(arr[first:])
    return out


# ---------------------------------------------------------------------------
# Kerne (Eingabe: endliches 1D-np.float64-Array)
# ---------------------------------------------------------------------------
def _ema_core(v: np.ndarray, span: int) -> np.ndarray:
    return pd.Series(v).ewm(span=span, adjust=False, min_periods=span).mean().to_numpy(dtype=np.float64)


def _sma_core(v: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(v).rolling(n, min_periods=n).mean().to_numpy(dtype=np.float64)


def _std_core(v: np.ndarray, n: int, ddof: int) -> np.ndarray:
    """Std je Fenster v[t-n+1..t], korrigierter Zwei-Pass-Algorithmus (Chan/Golub/LeVeque).

    Jedes Fenster wird nur aus seinen eigenen n Werten in fester Reihenfolge berechnet
    (Spalten-Schleife ueber j = 0..n-1, elementweise vektorisiert) -> kausal und fuer
    jede Praefix-Laenge bitgleich. Aufwand O(len * n), Speicher O(len).
    """
    size = v.size
    out = np.full(size, np.nan, dtype=np.float64)
    m = size - n + 1  # Anzahl vollstaendiger Fenster
    if m <= 0:
        return out
    total = v[0:m].copy()
    for j in range(1, n):
        total += v[j:j + m]
    mean = total / n
    ss = np.zeros(m, dtype=np.float64)
    corr = np.zeros(m, dtype=np.float64)
    for j in range(n):
        dev = v[j:j + m] - mean
        corr += dev
        ss += dev * dev
    # Korrekturterm corr^2/n gleicht den Rundungsfehler des Mittelwerts aus; bei einem
    # konstanten Fenster sind alle Abweichungen gleich -> ss == corr^2/n -> exakt 0
    var = (ss - corr * corr / n) / (n - ddof)
    np.maximum(var, 0.0, out=var)  # Rundung kann minimal negativ machen
    out[n - 1:] = np.sqrt(var)
    return out


def _donchian_core(v: np.ndarray, n: int, upper: bool) -> np.ndarray:
    roll = pd.Series(v).rolling(n, min_periods=n)
    ext = roll.max() if upper else roll.min()
    return ext.shift(1).to_numpy(dtype=np.float64)


def _rsi_core(v: np.ndarray, n: int) -> np.ndarray:
    """Wilder-RSI (siehe rsi_arr)."""
    m = v.size
    out = np.full(m, np.nan, dtype=np.float64)
    if m <= n:  # es braucht n Diffs, also n + 1 Werte
        return out
    d = np.diff(v)  # d[i] = v[i+1] - v[i] (Vertrags-Diff an Index i+1)
    gain = np.where(d > 0.0, d, 0.0)
    loss = np.where(d < 0.0, -d, 0.0)
    nf = float(n)
    nm1 = float(n - 1)
    # Seed: einfacher Mittelwert der ersten n Diffs; fsum = korrekt gerundet und
    # unabhaengig von der Summationsreihenfolge der numpy-Version
    seed_g = math.fsum(gain[:n].tolist()) / nf
    seed_l = math.fsum(loss[:n].tolist()) / nf

    def step(avg: float, new: float) -> float:
        return (avg * nm1 + new) / nf

    avg_g = np.fromiter(accumulate(gain[n:].tolist(), step, initial=seed_g), dtype=np.float64, count=m - n)
    avg_l = np.fromiter(accumulate(loss[n:].tolist(), step, initial=seed_l), dtype=np.float64, count=m - n)

    res = np.full(m - n, 50.0, dtype=np.float64)  # avg_gain == avg_loss == 0 -> 50
    has_loss = avg_l > 0.0
    with np.errstate(over="ignore"):  # winziges avg_loss: RS -> inf, RSI -> 100 (Grenzwert)
        res[has_loss] = 100.0 - 100.0 / (1.0 + avg_g[has_loss] / avg_l[has_loss])
    res[~has_loss & (avg_g > 0.0)] = 100.0  # nur Gewinne -> 100
    out[n:] = res
    return out


# ---------------------------------------------------------------------------
# Array-Funktionen
# ---------------------------------------------------------------------------
def ema_arr(x: Any, span: Any) -> np.ndarray:
    """Exponentieller gleitender Durchschnitt, kausal (adjust=False).

    Entspricht ``pd.Series(x).ewm(span=span, adjust=False, min_periods=span).mean()``:
    alpha = 2 / (span + 1), y[0] = x[0], y[t] = (1 - alpha) * y[t-1] + alpha * x[t].
    Die ersten span - 1 Werte sind NaN (Warm-up). span ganzzahlig >= 1.
    """
    s = _window(span, "ema", "span")
    return _apply(x, "ema", lambda v: _ema_core(v, s))


def sma_arr(x: Any, n: Any) -> np.ndarray:
    """Einfacher gleitender Durchschnitt der letzten n Werte (inkl. t).

    Entspricht ``rolling(n, min_periods=n).mean()``; die ersten n - 1 Werte sind NaN.
    """
    w = _window(n, "sma")
    return _apply(x, "sma", lambda v: _sma_core(v, w))


def rolling_std_arr(x: Any, n: Any, ddof: Any = 1) -> np.ndarray:
    """Gleitende Standardabweichung der letzten n Werte (inkl. t).

    Gleiche Definition wie ``rolling(n, min_periods=n).std(ddof=ddof)`` (Stichproben-Std
    der letzten n Werte inkl. t, Nenner n - ddof); die ersten n - 1 Werte sind NaN.
    ddof ganzzahlig >= 0 und < n. Konstantes Fenster -> exakt 0.

    Bewusst NICHT ueber pandas gerechnet: pandas' Online-Algorithmus (Add/Remove-Updates)
    schleppt Rundungsreste grosser frueherer Werte mit. Nach einem Preissturz um mehrere
    Groessenordnungen (z. B. 80 -> 0.0001) lag dessen Std gemessen um bis zu ~1000 %
    daneben (pandas 1.5 und 3.0). Hier wird jedes Fenster eigenstaendig mit dem
    korrigierten Zwei-Pass-Algorithmus gerechnet (Fehler nahe Maschinengenauigkeit).
    """
    w, d = _std_params(n, ddof)
    return _apply(x, "rolling_std", lambda v: _std_core(v, w, d))


def rsi_arr(x: Any, n: Any) -> np.ndarray:
    """Wilder-RSI, kausal, eigene deterministische Rekursion.

    Diffs d[t] = x[t] - x[t-1] (t >= 1), Gewinn = max(d, 0), Verlust = max(-d, 0).
    Start: avg_gain/avg_loss = einfacher Mittelwert der ersten n Diffs d[1..n] -> erster
    RSI-Wert an Index n. Danach avg = (avg * (n - 1) + neu) / n.
    RSI = 100 - 100 / (1 + avg_gain / avg_loss); avg_loss == 0 und avg_gain > 0 -> 100;
    beide 0 -> 50. Index 0..n-1 NaN. n ganzzahlig >= 1 (n = 1: nur letzter Diff zaehlt).
    """
    w = _window(n, "rsi")
    return _apply(x, "rsi", lambda v: _rsi_core(v, w))


def donchian_high_arr(high: Any, n: Any) -> np.ndarray:
    """Donchian-Hoch: Maximum der letzten n Bars OHNE die aktuelle Bar.

    Entspricht ``rolling(n, min_periods=n).max().shift(1)``: Wert an t = max(high[t-n..t-1]).
    Eine Spitze an Bar t ist also erst ab t + 1 sichtbar. Index 0..n-1 NaN.
    """
    w = _window(n, "donchian_high")
    return _apply(high, "donchian_high", lambda v: _donchian_core(v, w, True))


def donchian_low_arr(low: Any, n: Any) -> np.ndarray:
    """Donchian-Tief: Minimum der letzten n Bars OHNE die aktuelle Bar.

    Entspricht ``rolling(n, min_periods=n).min().shift(1)``: Wert an t = min(low[t-n..t-1]).
    Index 0..n-1 NaN.
    """
    w = _window(n, "donchian_low")
    return _apply(low, "donchian_low", lambda v: _donchian_core(v, w, False))


# ---------------------------------------------------------------------------
# Cache je Bars-Objekt
# ---------------------------------------------------------------------------
def cached(bars: Any, key: Tuple[Hashable, ...], fn: Callable[[], Any]) -> Any:
    """Liefert ``bars.cache[key]``; fehlt der Eintrag, wird ``fn()`` einmal berechnet.

    key: Tupel ``(name, *params)`` mit str-Namen und hashbaren, bereits normalisierten
    Parametern (sonst ValueError). Ist das Ergebnis ein np.ndarray, wird es read-only
    gesetzt (``fn`` soll ein neues Array liefern, keine Sicht auf fremde Daten).
    Wirft ``fn`` eine Ausnahme, wird nichts gespeichert. Gleicher Key -> dasselbe Objekt.
    """
    if not isinstance(key, tuple) or not key or not isinstance(key[0], str):
        raise ValueError("Cache-Key muss ein Tupel (name, *params) mit str-Namen sein (erhalten: %s)" % ascii(key))
    try:
        hash(key)
    except TypeError:
        raise ValueError("Cache-Key muss hashbar sein (erhalten: %s)" % ascii(key)) from None
    cache = bars.cache
    if key in cache:
        return cache[key]
    value = fn()
    if isinstance(value, np.ndarray):
        value.flags.writeable = False
    cache[key] = value
    return value


def ema(bars: Any, span: Any) -> np.ndarray:
    """EMA(span) auf close, gecacht unter ``("ema", span)``; read-only."""
    s = _window(span, "ema", "span")
    return cached(bars, ("ema", s), lambda: ema_arr(bars.close, s))


def sma(bars: Any, n: Any) -> np.ndarray:
    """SMA(n) auf close, gecacht unter ``("sma", n)``; read-only."""
    w = _window(n, "sma")
    return cached(bars, ("sma", w), lambda: sma_arr(bars.close, w))


def rolling_std(bars: Any, n: Any, ddof: Any = 1) -> np.ndarray:
    """Rolling-Std(n, ddof) auf close, gecacht unter ``("rolling_std", n, ddof)``; read-only."""
    w, d = _std_params(n, ddof)
    return cached(bars, ("rolling_std", w, d), lambda: rolling_std_arr(bars.close, w, d))


def rsi(bars: Any, n: Any) -> np.ndarray:
    """Wilder-RSI(n) auf close, gecacht unter ``("rsi", n)``; read-only."""
    w = _window(n, "rsi")
    return cached(bars, ("rsi", w), lambda: rsi_arr(bars.close, w))


def donchian_high(bars: Any, n: Any) -> np.ndarray:
    """Donchian-Hoch(n) auf high (ohne aktuelle Bar), gecacht unter ``("donchian_high", n)``."""
    w = _window(n, "donchian_high")
    return cached(bars, ("donchian_high", w), lambda: donchian_high_arr(bars.high, w))


def donchian_low(bars: Any, n: Any) -> np.ndarray:
    """Donchian-Tief(n) auf low (ohne aktuelle Bar), gecacht unter ``("donchian_low", n)``."""
    w = _window(n, "donchian_low")
    return cached(bars, ("donchian_low", w), lambda: donchian_low_arr(bars.low, w))
