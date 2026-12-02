"""Tests fuer strategy_desk.indicators (SPEC §3: kausale Indikatoren, Cache je Bars-Objekt).

Offline, deterministisch (alle Zufallsserien mit festem Seed).
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from strategy_desk import indicators as ind
from strategy_desk.data import Bars, make_synthetic


# ---------------------------------------------------------------------------
# Hilfen
# ---------------------------------------------------------------------------
def _walk(n: int = 150, seed: int = 11, start: float = 100.0, vol: float = 0.02) -> np.ndarray:
    """Positive Zufallspreisreihe (geometrischer Random Walk), deterministisch."""
    rng = np.random.default_rng(seed)
    return start * np.exp(np.cumsum(rng.normal(0.0, vol, n)))


def _bars(n: int = 300, seed: int = 5) -> Bars:
    return Bars(make_synthetic("4h", n, seed, edge=0.5), "BTC", "4h", "synthetic")


def _lead_nan(a: np.ndarray) -> int:
    """Anzahl fuehrender NaN."""
    isn = np.isnan(a)
    return int(a.size if isn.all() else np.argmin(isn))


# (Name, Array-Funktion, Parameter, Warm-up-Laenge = Anzahl fuehrender NaN)
CASES = [
    ("ema", ind.ema_arr, (1,), 0),
    ("ema", ind.ema_arr, (2,), 1),
    ("ema", ind.ema_arr, (10,), 9),
    ("sma", ind.sma_arr, (1,), 0),
    ("sma", ind.sma_arr, (7,), 6),
    ("rolling_std", ind.rolling_std_arr, (2,), 1),
    ("rolling_std", ind.rolling_std_arr, (9,), 8),
    ("rolling_std", ind.rolling_std_arr, (1, 0), 0),
    ("rolling_std", ind.rolling_std_arr, (9, 0), 8),
    ("rsi", ind.rsi_arr, (1,), 1),
    ("rsi", ind.rsi_arr, (2,), 2),
    ("rsi", ind.rsi_arr, (14,), 14),
    ("donchian_high", ind.donchian_high_arr, (1,), 1),
    ("donchian_high", ind.donchian_high_arr, (20,), 20),
    ("donchian_low", ind.donchian_low_arr, (1,), 1),
    ("donchian_low", ind.donchian_low_arr, (20,), 20),
]
CASE_IDS = ["%s%s" % (c[0], c[2]) for c in CASES]
EXCLUDES_CURRENT_BAR = {"donchian_high", "donchian_low"}

ARRAY_FUNCS = [ind.ema_arr, ind.sma_arr, ind.rolling_std_arr, ind.rsi_arr, ind.donchian_high_arr, ind.donchian_low_arr]
CACHE_FUNCS = [ind.ema, ind.sma, ind.rolling_std, ind.rsi, ind.donchian_high, ind.donchian_low]


# ---------------------------------------------------------------------------
# Kausalitaet
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name,fn,params,warm", CASES, ids=CASE_IDS)
def test_causal_prefix_all_k(name, fn, params, warm):
    """f(x[:k]) == f(x)[:k] fuer JEDES k = 0..N (inkl. k < Warm-up, k == Warm-up, k == N)."""
    n = 150
    for seed in (0, 1, 2):
        x = _walk(n, seed)
        full = fn(x, *params)
        ks = list(range(0, n + 1))
        assert warm in ks and warm + 1 in ks and n in ks
        for k in ks:
            part = fn(x[:k], *params)
            assert part.shape == (k,)
            assert np.array_equal(np.isnan(part), np.isnan(full[:k])), (name, params, seed, k)
            # bitgleich, nicht nur naeherungsweise
            np.testing.assert_array_equal(part, full[:k], err_msg="%s%s seed=%d k=%d" % (name, params, seed, k))


@pytest.mark.parametrize("name,fn,params,warm", CASES, ids=CASE_IDS)
def test_future_change_does_not_alter_past(name, fn, params, warm):
    """Wilde Aenderungen ab Index k aendern keinen Wert vor k.

    Donchian schliesst die aktuelle Bar aus: dort bleibt sogar Index k unveraendert.
    """
    n = 120
    x = _walk(n, 21)
    base = fn(x, *params)
    rng = np.random.default_rng(99)
    for k in sorted({0, 1, 2, max(warm - 1, 0), warm, warm + 1, 37, n - 2, n - 1}):
        y = x.copy()
        y[k:] = y[k:] * rng.uniform(0.2, 5.0, n - k)
        y[k] = x[k] * 50.0  # extreme Spitze genau an k
        out = fn(y, *params)
        upto = k + 1 if name in EXCLUDES_CURRENT_BAR else k
        upto = min(upto, n)
        np.testing.assert_array_equal(out[:upto], base[:upto], err_msg="%s%s k=%d" % (name, params, k))
        # Gegenprobe: die aktuelle Bar fliesst ein (ausser bei Donchian und den
        # entarteten Faellen rsi(1) in {0, 50, 100} und rolling_std(1, ddof=0) == 0)
        degenerate = name in ("rsi", "rolling_std") and params[0] == 1
        if name not in EXCLUDES_CURRENT_BAR and not degenerate and k >= warm:
            assert out[k] != base[k], (name, params, k)


@pytest.mark.parametrize("name,fn,params,warm", CASES, ids=CASE_IDS)
def test_warmup_length_and_no_gaps(name, fn, params, warm):
    x = _walk(80, 4)
    out = fn(x, *params)
    assert _lead_nan(out) == warm
    assert np.isfinite(out[warm:]).all()
    # zu kurze Serie: nur NaN, nie erfundene Werte
    short = fn(x[:warm], *params)
    assert short.shape == (warm,) and np.isnan(short).all()


@pytest.mark.parametrize("name,fn,params,warm", CASES, ids=CASE_IDS)
def test_output_type_and_input_untouched(name, fn, params, warm):
    x = _walk(60, 8)
    keep = x.copy()
    out = fn(x, *params)
    assert isinstance(out, np.ndarray) and out.dtype == np.float64 and out.shape == x.shape
    assert out.flags.writeable  # Array-Funktionen liefern frische Arrays
    np.testing.assert_array_equal(x, keep)
    # Liste und Integer-Array werden als float64 gelesen
    np.testing.assert_array_equal(fn(list(x), *params), out)
    ints = np.arange(1, 61, dtype=np.int64) * 3 % 17 + 1
    np.testing.assert_array_equal(fn(ints, *params), fn(ints.astype(np.float64), *params))
    # leere Eingabe -> leeres Ergebnis
    empty = fn(np.array([], dtype=np.float64), *params)
    assert empty.shape == (0,) and empty.dtype == np.float64


@pytest.mark.parametrize("name,fn,params,warm", CASES, ids=CASE_IDS)
def test_leading_nan_passthrough(name, fn, params, warm):
    """Fuehrender NaN-Block (Warm-up eines vorgelagerten Indikators) wird durchgereicht."""
    x = _walk(70, 6)
    for lead in (1, 5):
        xn = np.concatenate([np.full(lead, np.nan), x])
        out = fn(xn, *params)
        assert np.isnan(out[:lead]).all()
        np.testing.assert_array_equal(out[lead:], fn(x, *params))
        assert _lead_nan(out) == lead + warm
    assert np.isnan(fn(np.full(10, np.nan), *params)).all()


def test_chained_indicators():
    x = _walk(100, 3)
    out = ind.ema_arr(ind.sma_arr(x, 5), 3)
    assert _lead_nan(out) == 4 + 2
    np.testing.assert_array_equal(out[4:], ind.ema_arr(ind.sma_arr(x, 5)[4:], 3))


@pytest.mark.parametrize("fn", ARRAY_FUNCS, ids=lambda f: f.__name__)
def test_bad_input_values(fn):
    x = _walk(40, 1)
    mid = x.copy()
    mid[20] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        fn(mid, 3)
    for bad in (np.inf, -np.inf):
        y = x.copy()
        y[10] = bad
        with pytest.raises(ValueError, match="inf"):
            fn(y, 3)
    with pytest.raises(ValueError):
        fn(np.ones((5, 4)), 3)
    with pytest.raises(ValueError):
        fn(5.0, 3)
    with pytest.raises(ValueError):
        fn(["a", "b", "c"], 3)


# ---------------------------------------------------------------------------
# EMA / SMA / Std
# ---------------------------------------------------------------------------
def test_ema_adjust_false_by_hand():
    # span 3 -> alpha = 0.5: y0=1, y1=1.5, y2=2.25, y3=3.125, y4=4.0625; erste 2 Werte NaN
    out = ind.ema_arr([1.0, 2.0, 3.0, 4.0, 5.0], 3)
    np.testing.assert_array_equal(out, [np.nan, np.nan, 2.25, 3.125, 4.0625])
    # adjust=True ergaebe an Index 2: (3 + 0.5*2 + 0.25*1) / 1.75 = 17/7
    assert not math.isclose(out[2], 17.0 / 7.0, rel_tol=1e-6)


def test_ema_matches_manual_recursion_and_pandas():
    x = _walk(200, 13)
    for span in (1, 2, 5, 10, 33):
        alpha = 2.0 / (span + 1.0)
        y = np.empty_like(x)
        y[0] = x[0]
        for t in range(1, x.size):
            y[t] = (1.0 - alpha) * y[t - 1] + alpha * x[t]
        y[: span - 1] = np.nan
        out = ind.ema_arr(x, span)
        np.testing.assert_allclose(out, y, rtol=1e-13, atol=0.0)
        ref = pd.Series(x).ewm(span=span, adjust=False, min_periods=span).mean().to_numpy()
        np.testing.assert_array_equal(out, ref)


def test_sma_std_by_hand():
    np.testing.assert_array_equal(ind.sma_arr([1.0, 2.0, 3.0, 4.0], 2), [np.nan, 1.5, 2.5, 3.5])
    np.testing.assert_allclose(
        ind.rolling_std_arr([1.0, 2.0, 4.0], 2), [np.nan, math.sqrt(0.5), math.sqrt(2.0)], rtol=1e-15
    )
    np.testing.assert_allclose(ind.rolling_std_arr([1.0, 2.0, 4.0], 2, ddof=0), [np.nan, 0.5, 1.0], rtol=1e-15)
    np.testing.assert_array_equal(ind.rolling_std_arr([3.0, 3.0, 3.0, 3.0], 3), [np.nan, np.nan, 0.0, 0.0])


def test_sma_std_match_sliding_window_reference():
    x = _walk(250, 17)
    for w in (1, 2, 5, 20):
        win = np.lib.stride_tricks.sliding_window_view(x, w)
        sma = ind.sma_arr(x, w)
        assert np.isnan(sma[: w - 1]).all()
        np.testing.assert_allclose(sma[w - 1:], win.mean(axis=1), rtol=1e-12)
        np.testing.assert_array_equal(sma, pd.Series(x).rolling(w, min_periods=w).mean().to_numpy())
        for ddof in (0, 1):
            if ddof >= w:
                continue
            sd = ind.rolling_std_arr(x, w, ddof=ddof)
            assert np.isnan(sd[: w - 1]).all()
            np.testing.assert_allclose(sd[w - 1:], win.std(axis=1, ddof=ddof), rtol=1e-12, atol=1e-14)
            # gleiche Definition wie pandas (dessen Online-Algorithmus ist nur ungenauer)
            ref = pd.Series(x).rolling(w, min_periods=w).std(ddof=ddof).to_numpy()
            assert np.array_equal(np.isnan(sd), np.isnan(ref))
            np.testing.assert_allclose(sd, ref, rtol=1e-6, atol=1e-12)


def test_rolling_std_exact_after_crash():
    """Nach einem Sturz um 6 Groessenordnungen bleibt die Std exakt (Referenz: statistics,
    rechnet intern mit Bruechen). pandas' Online-Algorithmus lag hier bis ~1000 % daneben."""
    import statistics

    rng = np.random.default_rng(0)
    pre = 80.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, 60)))
    crash = np.geomspace(pre[-1], 1e-4, 8)
    post = 1e-4 * np.exp(np.cumsum(rng.normal(0.0, 0.02, 60)))
    x = np.r_[pre, crash, post]
    for w in (2, 5, 20):
        for ddof, ref_fn in ((1, statistics.stdev), (0, statistics.pstdev)):
            sd = ind.rolling_std_arr(x, w, ddof=ddof)
            ref = np.array([ref_fn(x[t - w + 1:t + 1].tolist()) for t in range(w - 1, x.size)])
            np.testing.assert_allclose(sd[w - 1:], ref, rtol=1e-12, atol=0.0)


def test_rolling_std_constant_windows_exactly_zero():
    x = np.r_[_walk(30, 5), np.full(12, 0.1), _walk(10, 6)]
    sd = ind.rolling_std_arr(x, 4)
    assert (sd[30 + 3:30 + 12] == 0.0).all()  # Fenster komplett im konstanten Block
    assert (sd[np.isfinite(sd)] >= 0.0).all()
    inexact = 0
    for c in (0.1, 1.0 / 3.0, 123.456789, 1e-7, 0.7):
        for w in (3, 5, 7):
            total = 0.0
            for _ in range(w):
                total += c
            inexact += (total / w) != c  # naiver Mittelwert waere hier nicht exakt c
            for ddof in (0, 1):
                assert (ind.rolling_std_arr(np.full(12, c), w, ddof)[w - 1:] == 0.0).all(), (c, w, ddof)
    assert inexact > 0  # der Test deckt wirklich Faelle mit Rundungsrest ab


# ---------------------------------------------------------------------------
# Wilder-RSI
# ---------------------------------------------------------------------------
def _rsi_fraction(x, n):
    """Unabhaengige exakte Referenz (Brueche) nach Vertragsdefinition."""
    xs = [Fraction(float(v)) for v in x]
    out = [math.nan] * len(xs)
    if len(xs) <= n:
        return np.array(out)
    d = [xs[t] - xs[t - 1] for t in range(1, len(xs))]  # d[i] gehoert zu Index i+1
    g = [max(v, Fraction(0)) for v in d]
    lo = [max(-v, Fraction(0)) for v in d]
    ag = sum(g[:n], Fraction(0)) / n
    al = sum(lo[:n], Fraction(0)) / n

    def val(a, b):
        if b == 0:
            return 100.0 if a > 0 else 50.0
        return float(100 - Fraction(100) / (1 + a / b))

    out[n] = val(ag, al)
    for t in range(n + 1, len(xs)):
        ag = (ag * (n - 1) + g[t - 1]) / n
        al = (al * (n - 1) + lo[t - 1]) / n
        out[t] = val(ag, al)
    return np.array(out)


def test_rsi_by_hand_small_example():
    # Diffs: +1, -0.5, +1.5, -1, +0.5, +1.5; n = 3
    # Index 3: avg_g = 2.5/3, avg_l = 0.5/3 -> RS = 5     -> RSI = 100*5/6
    # Index 4: avg_g = 5/9,   avg_l = 4/9   -> RS = 5/4   -> RSI = 100*5/9
    # Index 5: avg_g = 29/54, avg_l = 16/54 -> RS = 29/16 -> RSI = 100*29/45
    # Index 6: avg_g = 139/162, avg_l = 32/162 -> RS = 139/32 -> RSI = 100*139/171
    x = [10.0, 11.0, 10.5, 12.0, 11.0, 11.5, 13.0]
    out = ind.rsi_arr(x, 3)
    assert np.isnan(out[:3]).all()
    np.testing.assert_allclose(out[3:], [100 * 5 / 6, 100 * 5 / 9, 100 * 29 / 45, 100 * 139 / 171], rtol=1e-13)


@pytest.mark.parametrize("n", [1, 2, 5, 14])
def test_rsi_matches_exact_reference(n):
    x = _walk(120, 31 + n)
    out = ind.rsi_arr(x, n)
    ref = _rsi_fraction(x, n)
    assert np.array_equal(np.isnan(out), np.isnan(ref))
    np.testing.assert_allclose(out, ref, rtol=1e-11, atol=1e-9)
    fin = out[np.isfinite(out)]
    assert ((fin >= 0.0) & (fin <= 100.0)).all()


def test_rsi_edge_cases():
    n = 5
    up = np.arange(1.0, 31.0)
    r = ind.rsi_arr(up, n)
    assert np.isnan(r[:n]).all() and (r[n:] == 100.0).all()  # nur Anstiege -> 100
    r = ind.rsi_arr(np.full(30, 7.0), n)
    assert np.isnan(r[:n]).all() and (r[n:] == 50.0).all()  # konstant -> 50
    r = ind.rsi_arr(up[::-1], n)
    assert (r[n:] == 0.0).all()  # nur Rueckgaenge -> 0
    # erst Anstieg, dann flach: avg_loss bleibt 0, avg_gain > 0 -> 100
    r = ind.rsi_arr(np.r_[np.arange(1.0, 8.0), np.full(20, 7.0)], n)
    assert (r[n:] == 100.0).all()
    # erst flach (Seed beide 0 -> 50), dann Anstieg -> 100
    r = ind.rsi_arr(np.r_[np.full(n + 1, 3.0), np.arange(4.0, 10.0)], n)
    assert r[n] == 50.0 and (r[n + 1:] == 100.0).all()
    # n = 1: nur der letzte Diff zaehlt
    r = ind.rsi_arr([1.0, 2.0, 2.0, 1.0, 3.0], 1)
    np.testing.assert_array_equal(r, [np.nan, 100.0, 50.0, 0.0, 100.0])
    # genau n Werte = nur n-1 Diffs -> noch kein RSI
    assert np.isnan(ind.rsi_arr(up[:n], n)).all()
    assert np.isfinite(ind.rsi_arr(up[: n + 1], n)[n])


def test_rsi_tiny_loss_no_warning():
    # avg_loss = kleinste Subnormalzahl, avg_gain riesig: RS laeuft ueber -> Grenzwert 100,
    # ohne RuntimeWarning (Testlauf mit -W error)
    r = ind.rsi_arr([1e-323, 0.0, 1e300], 2)
    assert r[2] == 100.0


# ---------------------------------------------------------------------------
# Donchian
# ---------------------------------------------------------------------------
def test_donchian_excludes_current_bar():
    n = 5
    high = np.full(30, 10.0)
    high[12] = 50.0
    dh = ind.donchian_high_arr(high, n)
    assert np.isnan(dh[:n]).all()
    assert dh[12] == 10.0  # Spitze an t ist an t noch NICHT sichtbar
    assert (dh[13:13 + n] == 50.0).all()  # sichtbar ab t+1 fuer genau n Bars
    assert dh[13 + n] == 10.0
    low = np.full(30, 10.0)
    low[12] = 2.0
    dl = ind.donchian_low_arr(low, n)
    assert dl[12] == 10.0 and (dl[13:13 + n] == 2.0).all() and dl[13 + n] == 10.0
    # Breakout-Pruefung high[t] > Donchian-Hoch[t] ist so ueberhaupt erst moeglich
    assert high[12] > dh[12]


def test_donchian_matches_loop_reference():
    x = _walk(160, 41)
    for n in (1, 3, 20):
        dh = ind.donchian_high_arr(x, n)
        dl = ind.donchian_low_arr(x, n)
        for t in range(x.size):
            if t < n:
                assert math.isnan(dh[t]) and math.isnan(dl[t])
            else:
                assert dh[t] == x[t - n:t].max()
                assert dl[t] == x[t - n:t].min()
        ref = pd.Series(x).rolling(n, min_periods=n).max().shift(1).to_numpy()
        np.testing.assert_array_equal(dh, ref)


# ---------------------------------------------------------------------------
# Parameter-Pruefung
# ---------------------------------------------------------------------------
BAD_WINDOWS = [0, -1, 2.5, 0.0, -3.0, True, False, "20", None, float("nan"), float("inf"), [20], np.float64(1.5)]


@pytest.mark.parametrize("fn", ARRAY_FUNCS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("bad", BAD_WINDOWS, ids=repr)
def test_invalid_window_array(fn, bad):
    with pytest.raises(ValueError):
        fn(_walk(30, 2), bad)


@pytest.mark.parametrize("fn", CACHE_FUNCS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("bad", BAD_WINDOWS, ids=repr)
def test_invalid_window_cache(fn, bad):
    bars = _bars(60)
    with pytest.raises(ValueError):
        fn(bars, bad)
    assert bars.cache == {}


@pytest.mark.parametrize("fn", ARRAY_FUNCS, ids=lambda f: f.__name__)
def test_integral_float_window_equivalent(fn):
    x = _walk(50, 9)
    ref = fn(x, 4)
    for alt in (4.0, np.int64(4), np.int32(4), np.float64(4.0)):
        np.testing.assert_array_equal(fn(x, alt), ref)


def test_rolling_std_ddof_validation():
    x = _walk(30, 2)
    for n, ddof in ((5, -1), (5, 0.5), (5, True), (1, 1), (3, 3), (3, 4), (5, "1"), (5, None)):
        with pytest.raises(ValueError):
            ind.rolling_std_arr(x, n, ddof)
        bars = _bars(40)
        with pytest.raises(ValueError):
            ind.rolling_std(bars, n, ddof)
        assert bars.cache == {}
    np.testing.assert_array_equal(ind.rolling_std_arr(x, 5, 2.0), ind.rolling_std_arr(x, 5, 2))


# ---------------------------------------------------------------------------
# Cache je Bars-Objekt
# ---------------------------------------------------------------------------
def test_cache_values_use_correct_columns():
    bars = _bars()
    close, high, low = bars.close, bars.high, bars.low
    assert not np.array_equal(close, high) and not np.array_equal(close, low)
    np.testing.assert_array_equal(ind.ema(bars, 10), ind.ema_arr(close, 10))
    np.testing.assert_array_equal(ind.sma(bars, 10), ind.sma_arr(close, 10))
    np.testing.assert_array_equal(ind.rolling_std(bars, 10), ind.rolling_std_arr(close, 10, 1))
    np.testing.assert_array_equal(ind.rolling_std(bars, 10, ddof=0), ind.rolling_std_arr(close, 10, 0))
    np.testing.assert_array_equal(ind.rsi(bars, 14), ind.rsi_arr(close, 14))
    np.testing.assert_array_equal(ind.donchian_high(bars, 20), ind.donchian_high_arr(high, 20))
    np.testing.assert_array_equal(ind.donchian_low(bars, 20), ind.donchian_low_arr(low, 20))
    assert list(bars.cache) == [
        ("ema", 10),
        ("sma", 10),
        ("rolling_std", 10, 1),
        ("rolling_std", 10, 0),
        ("rsi", 14),
        ("donchian_high", 20),
        ("donchian_low", 20),
    ]


@pytest.mark.parametrize(
    "func,arr_name,args",
    [
        (ind.ema, "ema_arr", (20,)),
        (ind.sma, "sma_arr", (20,)),
        (ind.rolling_std, "rolling_std_arr", (20, 1)),
        (ind.rsi, "rsi_arr", (14,)),
        (ind.donchian_high, "donchian_high_arr", (20,)),
        (ind.donchian_low, "donchian_low_arr", (20,)),
    ],
    ids=lambda v: getattr(v, "__name__", str(v)),
)
def test_cache_same_object_no_recompute(monkeypatch, func, arr_name, args):
    calls = []
    orig = getattr(ind, arr_name)

    def counting(*a, **k):
        calls.append(a[1:])
        return orig(*a, **k)

    monkeypatch.setattr(ind, arr_name, counting)
    bars = _bars()
    first = func(bars, *args)
    second = func(bars, *args)
    assert second is first
    assert len(calls) == 1
    # normalisierte Parameter (float/np-Typen) treffen denselben Eintrag
    alt = tuple(float(a) for a in args)
    assert func(bars, *alt) is first
    assert func(bars, *(np.int64(a) for a in args)) is first
    assert len(calls) == 1 and len(bars.cache) == 1
    (key,) = bars.cache
    assert key[0] == func.__name__ and all(type(p) is int for p in key[1:])
    # anderer Parameter -> neuer Eintrag, neues Objekt
    other = func(bars, *((args[0] + 1,) + args[1:]))
    assert other is not first and len(calls) == 2 and len(bars.cache) == 2


def test_cache_read_only():
    bars = _bars()
    for arr in (
        ind.ema(bars, 5),
        ind.sma(bars, 5),
        ind.rolling_std(bars, 5),
        ind.rsi(bars, 5),
        ind.donchian_high(bars, 5),
        ind.donchian_low(bars, 5),
    ):
        assert arr.dtype == np.float64 and arr.shape == (len(bars),)
        assert not arr.flags.writeable
        keep = arr.copy()
        with pytest.raises(ValueError):
            arr[-1] = 0.0
        with pytest.raises(ValueError):
            arr += 1.0
        np.testing.assert_array_equal(arr, keep)
    # Cache-Werte selbst sind read-only
    assert all(not v.flags.writeable for v in bars.cache.values())


def test_cache_distinct_params_and_keys():
    bars = _bars()
    a = ind.ema(bars, 10)
    b = ind.ema(bars, 20)
    c = ind.sma(bars, 10)
    s1 = ind.rolling_std(bars, 10)
    s0 = ind.rolling_std(bars, 10, ddof=0)
    s1b = ind.rolling_std(bars, 10.0, 1.0)
    assert len({id(v) for v in (a, b, c, s1, s0)}) == 5
    assert s1b is s1
    assert set(bars.cache) == {("ema", 10), ("ema", 20), ("sma", 10), ("rolling_std", 10, 1), ("rolling_std", 10, 0)}
    assert not np.array_equal(a, b, equal_nan=True)


def test_cache_key_normalized_on_first_call():
    """Erster Aufruf mit float/np-Typen speichert trotzdem reine int-Keys."""
    bars = _bars(80)
    ind.ema(bars, 20.0)
    ind.sma(bars, np.float64(7.0))
    ind.rolling_std(bars, np.int64(9), 0.0)
    ind.rsi(bars, np.int32(14))
    ind.donchian_high(bars, 5.0)
    ind.donchian_low(bars, np.float32(5.0))
    keys = list(bars.cache)
    assert keys == [
        ("ema", 20),
        ("sma", 7),
        ("rolling_std", 9, 0),
        ("rsi", 14),
        ("donchian_high", 5),
        ("donchian_low", 5),
    ]
    assert all(type(p) is int for key in keys for p in key[1:])


def test_cache_is_per_bars_object():
    b1 = _bars(seed=7)
    b2 = _bars(seed=7)
    e1 = ind.ema(b1, 12)
    e2 = ind.ema(b2, 12)
    assert e1 is not e2
    np.testing.assert_array_equal(e1, e2)  # deterministisch, bitgleich
    assert ("ema", 12) in b1.cache and ("ema", 12) in b2.cache
    b3 = _bars(seed=8)
    assert b3.cache == {}
    assert not np.array_equal(ind.ema(b3, 12), e1, equal_nan=True)


def test_cache_causal_on_bars_prefix():
    bars = _bars(200, seed=3)
    full = {f.__name__: f(bars, 10) for f in CACHE_FUNCS}
    for k in (1, 9, 10, 11, 57, 199, 200):
        part = Bars(bars.df.iloc[:k], bars.symbol, bars.tf, bars.source)
        for f in CACHE_FUNCS:
            np.testing.assert_array_equal(f(part, 10), full[f.__name__][:k], err_msg="%s k=%d" % (f.__name__, k))


def test_cached_generic_helper():
    bars = _bars(50)
    calls = []

    def make():
        calls.append(1)
        return np.arange(5, dtype=np.float64)

    v1 = ind.cached(bars, ("mein_signal", 3, 0.5), make)
    v2 = ind.cached(bars, ("mein_signal", 3, 0.5), make)
    assert v1 is v2 and len(calls) == 1
    assert not v1.flags.writeable
    assert bars.cache[("mein_signal", 3, 0.5)] is v1
    # Nicht-Arrays werden unveraendert gespeichert
    obj = ind.cached(bars, ("info",), lambda: {"a": 1})
    assert obj == {"a": 1} and ind.cached(bars, ("info",), lambda: {"a": 2}) is obj

    # Ausnahme in fn -> nichts gespeichert, naechster Aufruf rechnet neu
    def boom():
        raise RuntimeError("kaputt")

    with pytest.raises(RuntimeError):
        ind.cached(bars, ("boom",), boom)
    assert ("boom",) not in bars.cache
    assert ind.cached(bars, ("boom",), lambda: 1.5) == 1.5

    for bad in ("ema", (), (1, 2), ["ema", 1], ("x", [1, 2]), None):
        with pytest.raises(ValueError):
            ind.cached(bars, bad, make)
    assert len(calls) == 1


def test_deterministic_repeat():
    x = _walk(300, 77)
    for name, fn, params, _ in CASES:
        a = fn(x, *params)
        b = fn(x.copy(), *params)
        np.testing.assert_array_equal(a, b, err_msg="%s%s" % (name, params))
