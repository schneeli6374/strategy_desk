"""Bar-Permutation fuer die Permutationstests (SPEC §6 "Permutationsverfahren (exakt)").

Verfahren (n Bars, Permutation ab Bar ``start``, 1 <= start <= n-1, m = n - start):

1. Log-Preise lo, lh, ll, lc. Fuer i in [start, n):
   gap[i] = lo[i] - lc[i-1]   (Gap: Open relativ zum vorherigen Close)
   rh[i]  = lh[i] - lo[i]     (High relativ zum Open)
   rl[i]  = ll[i] - lo[i]     (Low relativ zum Open)
   rc[i]  = lc[i] - lo[i]     (Close relativ zum Open)
2. rng = np.random.default_rng(seed); p1 = rng.permutation(m); p2 = rng.permutation(m)
   (genau in dieser Reihenfolge gezogen). gap' = gap[start:][p1]; das Tripel
   (rh', rl', rc') = (rh, rl, rc)[start:][p2] wird GEMEINSAM gemischt (zweite, unabhaengige
   Permutation). Das Volumen wandert mit dem Tripel (p2).
3. Sequenzieller Neuaufbau fuer i >= start, mit lc'[start-1] = lc[start-1]:
   lo'[i] = lc'[i-1] + gap'[i];  lh'[i] = lo'[i] + rh'[i];
   ll'[i] = lo'[i] + rl'[i];     lc'[i] = lo'[i] + rc'[i].
   Rueckgabe exp(...) fuer i >= start; fuer i < start die ORIGINALwerte (bitgenau, nicht
   exp(log(x))).

Umsetzung / Numerik:

- Der Neuaufbau ist vektorisiert, aber BITGLEICH zur sequenziellen Definition: die
  Schritte werden verschraenkt [lc[start-1], gap'[0], rc'[0], gap'[1], rc'[1], ...] in ein
  Array gelegt und mit np.cumsum akkumuliert (add.accumulate rechnet strikt von links nach
  rechts: acc[k] = acc[k-1] + x[k], also genau lo'[i] = lc'[i-1] + gap'[i] und
  lc'[i] = lo'[i] + rc'[i] in derselben Rundungsreihenfolge). lh' und ll' sind elementweise
  Additionen. Belegt per Test gegen eine woertliche Python-Schleife.
- Endpreis: die Summe sum(gap') + sum(rc') = sum(gap) + sum(rc) = lc[n-1] - lc[start-1] ist
  mathematisch exakt invariant (Teleskopsumme; die Komponenten selbst sind nach Sterbenz
  meist exakt). Numerisch entsteht nur der Rundungsfehler der 2m Additionen (waechst etwa
  mit sqrt(2m) * ulp(|lc|)); gemessen auf make_synthetic ueber 50 Seeds: 8760 Bars max.
  5.5e-14, 140000 Bars max. 3.8e-13 relativ. Der Endpreis wird NICHT nachtraeglich auf das
  Original gesetzt.
- Mittelwert der Close-zu-Close-Log-Returns ab start ist invariant (gleiche Summe). Die Std
  der Close-zu-Close-Returns ist NICHT exakt invariant, weil gap und rc unabhaengig gemischt
  werden (r'[i] = gap'[i] + rc'[i] paart Komponenten neu); exakt invariant sind die
  Multimengen von gap, rh, rl und rc (also Mittelwert/Std jeder Komponente). Ohne Gaps
  (open[i] == close[i-1], gap = 0) ist auch die Std der Close-zu-Close-Returns exakt gleich.
- High/Low-Ordnung (high >= max(open, close), low <= min(open, close)) wird im Log-Raum
  garantiert: aus lh >= max(lo, lc) folgt rh >= max(0, rc) (Gleitkomma-Subtraktion mit
  gleichem Subtrahenden rundet monoton), das Tripel bleibt zusammen, und
  lh' = lo' + rh' >= lo' + max(0, rc') = max(lo', lc') (Addition rundet monoton); analog
  fuer Low. Rundungsschutz fuer log/exp: diese sind nur "faithfully rounded" und bei
  Preisen nahe 1 (|Log-Preis| < ~2) nicht garantiert monoton. Deshalb wird (a) im Log-Raum
  rh >= 0 bzw. rh >= rc (rl analog) nur dort erzwungen, wo die Ordnung in den ORIGINAL-
  Preisen gilt, und (b) nach exp die Ordnung nur dort erzwungen, wo sie im Log-Raum gilt.
  Beides aendert Werte hoechstens um die ULP-Ungenauigkeit von log/exp und ist auf
  ueblichen Plattformen wirkungslos. Fehlerhafte Eingabe-Bars (z. B. high < close) werden
  NICHT repariert: ihr Tripel wandert unveraendert mit (keine erfundenen Werte).

Seeds: perm_seed(base_seed, index) = base_seed + index (SPEC §3: Seed = Basis-Seed + Index),
gleicher Seed -> bitgleiches Ergebnis, unabhaengig von Prozess/Worker.
"""
from __future__ import annotations

import operator
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .data import COLUMNS, Bars
from .net import DataError

__all__ = ["permute_ohlc", "permute_bars", "perm_seed"]

ArrayTuple4 = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


# ---------------------------------------------------------------------------
# Validierung
# ---------------------------------------------------------------------------
def _as_int(value, name: str) -> int:
    """Ganzzahl (auch numpy-Integer) oder ValueError; bool und float sind nicht erlaubt."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("permute: %s muss eine ganze Zahl sein, nicht %r" % (name, value))
    try:
        return operator.index(value)
    except TypeError:
        raise ValueError("permute: %s muss eine ganze Zahl sein, nicht %r" % (name, value)) from None


def _check_inputs(arrays, names) -> Tuple[np.ndarray, ...]:
    """Wandelt in float64-Arrays (ohne die Eingabe zu veraendern) und prueft Form/Werte."""
    out = []
    n = None
    for arr, name in zip(arrays, names):
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim != 1:
            raise ValueError("permute: %s muss eindimensional sein (ndim=%d)" % (name, a.ndim))
        if n is None:
            n = a.shape[0]
        elif a.shape[0] != n:
            raise ValueError(
                "permute: alle Spalten muessen gleich lang sein (%s hat %d statt %d Werte)"
                % (name, a.shape[0], n)
            )
        out.append(a)
    return tuple(out)


def _check_prices(o, h, l, c) -> None:
    """Preise muessen endlich und > 0 sein (Log-Preise), sonst DataError."""
    for a, name in ((o, "open"), (h, "high"), (l, "low"), (c, "close")):
        bad = ~(np.isfinite(a) & (a > 0))
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            raise DataError(
                "permute: ungueltiger Preis %s[%d] = %r (Preise muessen endlich und > 0 sein; "
                "%d ungueltige Werte)" % (name, i, float(a[i]), int(bad.sum()))
            )


def _check_start(start, n: int) -> int:
    if n < 2:
        raise ValueError("permute: mindestens 2 Bars noetig (n=%d)" % n)
    s = _as_int(start, "start")
    if not 1 <= s <= n - 1:
        raise ValueError(
            "permute: start=%d ausserhalb von [1, %d] (start=0 nicht erlaubt: der Gap der "
            "ersten permutierten Bar braucht close[start-1])" % (s, n - 1)
        )
    return s


def _check_seed(seed) -> int:
    s = _as_int(seed, "seed")
    if s < 0:
        raise ValueError("permute: seed muss >= 0 sein (seed=%d)" % s)
    return s


# ---------------------------------------------------------------------------
# Kern
# ---------------------------------------------------------------------------
def _permutations(m: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """p1 (Gaps) und p2 (Tripel + Volumen) aus EINEM Generator, in dieser Reihenfolge."""
    rng = np.random.default_rng(seed)
    p1 = rng.permutation(m)
    p2 = rng.permutation(m)
    return p1, p2


def _log_permuted(o, h, l, c, start: int, p1: np.ndarray, p2: np.ndarray) -> ArrayTuple4:
    """Permutierte Log-Preise (lo', lh', ll', lc') fuer die Bars [start, n).

    Bitgleich zur sequenziellen Definition (siehe Modul-Docstring). Enthaelt den
    Rundungsschutz (a) fuer log: rh/rl werden nur dort an 0 bzw. rc geklemmt, wo die
    Ordnung in den Originalpreisen gilt (wirkungslos bei monotonem log).
    """
    m = o.shape[0] - start
    lc_all = np.log(c[start - 1:])          # lc[start-1 .. n-1]
    lc_prev = lc_all[:-1]                   # lc[i-1] fuer i in [start, n)
    lc_t = lc_all[1:]
    lo_t = np.log(o[start:])
    lh_t = np.log(h[start:])
    ll_t = np.log(l[start:])

    gap = lo_t - lc_prev
    rh = lh_t - lo_t
    rl = ll_t - lo_t
    rc = lc_t - lo_t

    # Rundungsschutz (a): Ordnung der Originalpreise auf den Log-Komponenten erhalten.
    o_t, h_t, l_t, c_t = o[start:], h[start:], l[start:], c[start:]
    rh = np.where((h_t >= o_t) & (rh < 0.0), 0.0, rh)
    rh = np.where((h_t >= c_t) & (rh < rc), rc, rh)
    rl = np.where((l_t <= o_t) & (rl > 0.0), 0.0, rl)
    rl = np.where((l_t <= c_t) & (rl > rc), rc, rl)

    gap_p = gap[p1]
    rh_p = rh[p2]
    rl_p = rl[p2]
    rc_p = rc[p2]

    # Sequenzieller Neuaufbau als verschraenkte kumulative Summe (strikt links -> rechts).
    steps = np.empty(2 * m + 1, dtype=np.float64)
    steps[0] = lc_all[0]
    steps[1::2] = gap_p
    steps[2::2] = rc_p
    acc = np.cumsum(steps)
    lo_n = acc[1::2]
    lc_n = acc[2::2]
    lh_n = lo_n + rh_p
    ll_n = lo_n + rl_p
    return lo_n, lh_n, ll_n, lc_n


def _exp_prices(lo_n, lh_n, ll_n, lc_n) -> ArrayTuple4:
    """exp der Log-Preise mit Rundungsschutz (b): Ordnung nur dort erzwingen, wo sie im
    Log-Raum gilt (aendert hoechstens ULP-Fehler eines nicht monotonen exp)."""
    with np.errstate(over="ignore", under="ignore"):
        o_n = np.exp(lo_n)
        h_n = np.exp(lh_n)
        l_n = np.exp(ll_n)
        c_n = np.exp(lc_n)
    h_n = np.where(lh_n >= lo_n, np.maximum(h_n, o_n), h_n)
    h_n = np.where(lh_n >= lc_n, np.maximum(h_n, c_n), h_n)
    l_n = np.where(ll_n <= lo_n, np.minimum(l_n, o_n), l_n)
    l_n = np.where(ll_n <= lc_n, np.minimum(l_n, c_n), l_n)
    for a, name in ((o_n, "open"), (h_n, "high"), (l_n, "low"), (c_n, "close")):
        if not (np.isfinite(a) & (a > 0)).all():
            raise DataError(
                "permute: permutierter Pfad liefert nicht darstellbare Preise (%s ausserhalb des "
                "float64-Bereichs) - Eingabedaten pruefen" % name
            )
    return o_n, h_n, l_n, c_n


def _permute_arrays(o, h, l, c, v: Optional[np.ndarray], start: int, seed: int):
    """Gemeinsamer Kern von permute_ohlc und permute_bars (identische Zufallszuege)."""
    m = o.shape[0] - start
    p1, p2 = _permutations(m, seed)
    tail = _exp_prices(*_log_permuted(o, h, l, c, start, p1, p2))
    out = []
    for orig, new in zip((o, h, l, c), tail):
        a = orig.copy()          # Bars < start: Originalwerte bitgenau
        a[start:] = new
        out.append(a)
    if v is not None:
        vv = v.copy()
        vv[start:] = v[start:][p2]
        out.append(vv)
    return tuple(out)


# ---------------------------------------------------------------------------
# Oeffentliche API
# ---------------------------------------------------------------------------
def permute_ohlc(open, high, low, close, start, seed) -> ArrayTuple4:  # noqa: A002 (SPEC-Name)
    """Permutiert eine OHLC-Serie ab Bar ``start`` nach SPEC §6 (Verfahren: Modul-Docstring).

    Parameter: open/high/low/close als eindimensionale Arrays gleicher Laenge n (werden
    nach float64 gewandelt, die Eingabe bleibt unveraendert); start in [1, n-1]
    (Gate 2: 1, Gate 4: Ende des ersten Fensters); seed >= 0 (ganze Zahl).
    Rueckgabe: neue float64-Arrays (open, high, low, close); Bars < start bitgenau Original.
    Fehler: ValueError bei n < 2, start ausserhalb [1, n-1], ungueltigem seed oder Form;
    DataError bei Preisen <= 0 oder nicht endlich.
    """
    o, h, l, c = _check_inputs((open, high, low, close), ("open", "high", "low", "close"))
    s = _check_start(start, o.shape[0])
    sd = _check_seed(seed)
    _check_prices(o, h, l, c)
    return _permute_arrays(o, h, l, c, None, s, sd)


def permute_bars(bars: Bars, start, seed) -> Bars:
    """Neues Bars-Objekt mit permutierter Serie (gleicher Index, symbol, tf, source).

    OHLC wie permute_ohlc (identische Werte bei gleichem seed/start), das Volumen wandert
    mit dem Tripel (p2). meta = {"role": "perm", "seed": seed, "start": start}; eigener,
    leerer Indikator-Cache (das Original-Bars-Objekt und sein DataFrame bleiben unveraendert).
    """
    o, h, l, c, v = _check_inputs(
        (bars.open, bars.high, bars.low, bars.close, bars.volume),
        ("open", "high", "low", "close", "volume"),
    )
    s = _check_start(start, o.shape[0])
    sd = _check_seed(seed)
    _check_prices(o, h, l, c)
    cols = _permute_arrays(o, h, l, c, v, s, sd)
    df = pd.DataFrame(dict(zip(COLUMNS, cols)), index=bars.df.index.copy())
    return Bars(df, bars.symbol, bars.tf, bars.source, meta={"role": "perm", "seed": sd, "start": s})


def perm_seed(base_seed, index) -> int:
    """Seed der Permutation Nummer ``index``: base_seed + index (SPEC §3)."""
    return _as_int(base_seed, "base_seed") + _as_int(index, "index")
