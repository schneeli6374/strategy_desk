"""Black-Box-Tests der Strategie-Templates (SPEC §3, §4, §11; Vertrag Phase 3).

Unabhaengig vom Implementierungscode geschrieben: jede Template-Logik ist hier als
eigene Referenz in reinem Python (Schleife) direkt aus dem Vertragstext nachgebaut und
wird mit ``strategies.get(name).position_fn(bars, params)`` verglichen. Indikatorwerte
kommen aus den (Phase-2-getesteten) Array-Funktionen ``indicators.*_arr``.

Zusaetzlich: Kausalitaet (§11), Warm-up-Grenzen, Gitter, check_params, Registry und
handgebaute Mini-Serien mit von Hand vorhergesagten Positionen. Einige Hand-Tests
legen Indikatorreihen direkt in den Indikator-Cache des Bars-Objekts (Vertrag: "Alle
Indikatoren ueber ``indicators`` (Cache)"; Cache-Keys laut indicators.py), um die
Zustandsmaschinen an exakten Schwellen (RSI == 50, z == 0, ef == es, NaN mitten in der
Reihe) zu pruefen.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest

from strategy_desk import engine, indicators
from strategy_desk.data import Bars, make_synthetic

pytestmark = pytest.mark.filterwarnings("error")

TEMPLATE_NAMES = ("ema_cross", "donchian", "rsi_revert", "zscore_revert", "tsmom")

# Achsen und Defaults exakt laut Vertrag (Reihenfolge der Achsen = Reihenfolge im Vertrag)
EXPECTED_AXES = {
    "ema_cross": {"fast": (5, 8, 10, 13, 15, 20, 25, 30, 40, 50), "mult": (1.5, 2.0, 2.5, 3.0, 4.0, 5.0)},
    "donchian": {"n": (10, 15, 20, 30, 40, 55, 70, 90, 120, 150)},
    "rsi_revert": {"n": (7, 10, 14, 20, 28), "thr": (15, 20, 25, 30, 35)},
    "zscore_revert": {"n": (10, 20, 30, 50, 80, 120), "z": (1.0, 1.5, 2.0, 2.5, 3.0)},
    "tsmom": {"n": (5, 10, 20, 30, 50, 80, 120, 180, 250)},
}
EXPECTED_DEFAULTS = {
    "ema_cross": {"fast": 20, "mult": 2.5},
    "donchian": {"n": 55},
    "rsi_revert": {"n": 14, "thr": 30},
    "zscore_revert": {"n": 20, "z": 2.0},
    "tsmom": {"n": 50},
}
INT_AXES = {"ema_cross": ("fast",), "donchian": ("n",), "rsi_revert": ("n", "thr"),
            "zscore_revert": ("n",), "tsmom": ("n",)}

N_BARS = 700  # groesster Warm-up im Gitter: ema_cross slow = 250 bzw. tsmom n = 250


# ---------------------------------------------------------------------------
# Hilfen
# ---------------------------------------------------------------------------
def _strategies():
    return pytest.importorskip("strategy_desk.strategies")


def _tpl(name):
    return _strategies().get(name)


def _syn_bars(n=N_BARS, seed=1, edge=0.5, tf="4h"):
    return Bars(make_synthetic(tf, n, seed, edge), "BTC", tf, "synthetic")


def _bars_from(close, high=None, low=None, tf="4h"):
    close = np.asarray(close, dtype=np.float64)
    high = close.copy() if high is None else np.asarray(high, dtype=np.float64)
    low = close.copy() if low is None else np.asarray(low, dtype=np.float64)
    n = close.size
    idx = pd.date_range("2024-01-01", periods=n, freq="4h", tz="UTC", name="t")
    open_ = np.concatenate([[close[0]], close[:-1]])
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                       "volume": np.full(n, 1000.0)}, index=idx)
    return Bars(df, "TEST", tf, "csv")


def _prefix(bars, k):
    """Neues Bars-Objekt aus den ersten k Bars (frischer Cache)."""
    return Bars(bars.df.iloc[:k].copy(), bars.symbol, bars.tf, bars.source)


def _inject(bars, key, values):
    arr = np.asarray(values, dtype=np.float64).copy()
    assert arr.shape == (len(bars),)
    arr.flags.writeable = False
    bars.cache[key] = arr


def _slow(fast, mult):
    return int(math.floor(fast * mult + 0.5))


def _isnan(x):
    return x != x


# ---------------------------------------------------------------------------
# Referenzlogik (aus dem Vertragstext, reine Python-Schleifen)
# ---------------------------------------------------------------------------
def ref_ema_cross_from(ef, es):
    """pos[t] = +1 wenn ef > es, -1 wenn ef < es, Gleichheit -> pos[t-1] (Start 0);
    0 solange es NaN (Zustand zurueckgesetzt)."""
    out = []
    prev = 0.0
    for f, s in zip(ef, es):
        f, s = float(f), float(s)
        if _isnan(s) or _isnan(f):
            cur = 0.0
        elif f > s:
            cur = 1.0
        elif f < s:
            cur = -1.0
        else:
            cur = prev
        out.append(cur)
        prev = cur
    return np.array(out, dtype=np.float64)


def ref_ema_cross(bars, fast, mult):
    slow = _slow(fast, mult)
    assert slow > fast
    c = bars.close
    return ref_ema_cross_from(indicators.ema_arr(c, fast), indicators.ema_arr(c, slow))


def ref_donchian_from(close, hi, lo):
    """+1 wenn close > hi, -1 wenn close < lo, sonst Zustand halten; 0 solange hi/lo NaN."""
    out = []
    state = 0.0
    for c, h, l in zip(close, hi, lo):
        c, h, l = float(c), float(h), float(l)
        if _isnan(h) or _isnan(l):
            state = 0.0
        elif c > h:
            state = 1.0
        elif c < l:
            state = -1.0
        out.append(state)
    return np.array(out, dtype=np.float64)


def ref_donchian(bars, n):
    return ref_donchian_from(bars.close, indicators.donchian_high_arr(bars.high, n),
                             indicators.donchian_low_arr(bars.low, n))


def ref_rsi_from(r, thr):
    """L: 1 wenn r < thr, 0 wenn r >= 50, sonst halten. S: 1 wenn r > 100-thr, 0 wenn
    r <= 50, sonst halten. NaN -> L = S = 0. pos = L - S."""
    out = []
    L = S = 0
    for v in r:
        v = float(v)
        if _isnan(v):
            L = S = 0
        else:
            if v < thr:
                L = 1
            elif v >= 50:
                L = 0
            if v > 100 - thr:
                S = 1
            elif v <= 50:
                S = 0
        out.append(float(L - S))
    return np.array(out, dtype=np.float64)


def ref_rsi_revert(bars, n, thr):
    return ref_rsi_from(indicators.rsi_arr(bars.close, n), thr)


def ref_zscore_from(close, m, s, z):
    """zs = (close - sma) / std; std == 0 oder NaN -> zs NaN -> L = S = 0.
    L: 1 wenn zs < -z, 0 wenn zs >= 0, sonst halten. S: 1 wenn zs > z, 0 wenn zs <= 0,
    sonst halten. pos = L - S."""
    out = []
    L = S = 0
    for c, mm, ss in zip(close, m, s):
        c, mm, ss = float(c), float(mm), float(ss)
        if _isnan(mm) or _isnan(ss) or ss == 0.0:
            L = S = 0
        else:
            zs = (c - mm) / ss
            if zs < -z:
                L = 1
            elif zs >= 0:
                L = 0
            if zs > z:
                S = 1
            elif zs <= 0:
                S = 0
        out.append(float(L - S))
    return np.array(out, dtype=np.float64)


def ref_zscore_revert(bars, n, z):
    c = bars.close
    return ref_zscore_from(c, indicators.sma_arr(c, n), indicators.rolling_std_arr(c, n, 1), z)


def ref_tsmom(bars, n):
    """pos[t] = sign(close[t] - close[t-n]) fuer t >= n (gleich -> 0), 0 fuer t < n."""
    c = [float(x) for x in bars.close]
    out = []
    for t in range(len(c)):
        if t < n:
            out.append(0.0)
        else:
            d = c[t] - c[t - n]
            out.append(1.0 if d > 0 else (-1.0 if d < 0 else 0.0))
    return np.array(out, dtype=np.float64)


def reference(name, bars, params):
    if name == "ema_cross":
        return ref_ema_cross(bars, params["fast"], params["mult"])
    if name == "donchian":
        return ref_donchian(bars, params["n"])
    if name == "rsi_revert":
        return ref_rsi_revert(bars, params["n"], params["thr"])
    if name == "zscore_revert":
        return ref_zscore_revert(bars, params["n"], params["z"])
    if name == "tsmom":
        return ref_tsmom(bars, params["n"])
    raise AssertionError(name)


def warmup(name, params):
    """Anzahl Bars mit Pflicht-Position 0 laut Vertrag."""
    if name == "ema_cross":
        return _slow(params["fast"], params["mult"]) - 1      # t < slow - 1
    if name == "zscore_revert":
        return params["n"] - 1                                # SMA/Std erst ab n - 1
    return params["n"]                                        # donchian, rsi, tsmom: t < n


def _grid_ref(name):
    """Vollstaendiges Gitter aus den Vertragsachsen (C-Order)."""
    axes = EXPECTED_AXES[name]
    keys = list(axes)
    return [dict(zip(keys, combo)) for combo in itertools.product(*axes.values())]


def _sample_params(name, k=6, seed=0):
    """Defaults + Gitterecken + einige zufaellige Gitterpunkte."""
    grid = _grid_ref(name)
    rng = np.random.default_rng(seed)
    picks = [EXPECTED_DEFAULTS[name], grid[0], grid[-1]]
    axes = EXPECTED_AXES[name]
    if len(axes) == 2:  # die beiden anderen Ecken
        a, b = axes.values()
        ka, kb = axes.keys()
        picks += [{ka: a[0], kb: b[-1]}, {ka: a[-1], kb: b[0]}]
    picks += [grid[i] for i in rng.choice(len(grid), size=min(k, len(grid)), replace=False)]
    out, seen = [], set()
    for p in picks:
        key = tuple(sorted(p.items()))
        if key not in seen:
            seen.add(key)
            out.append(dict(p))
    return out


def _assert_same(actual, expected, msg=""):
    actual = np.asarray(actual)
    assert actual.shape == expected.shape, msg
    bad = np.flatnonzero(actual != expected)
    assert bad.size == 0, "%s: erste Abweichung bei t=%d (ist %r, soll %r), %d Abweichungen" % (
        msg, bad[0], actual[bad[0]], expected[bad[0]], bad.size)


# ---------------------------------------------------------------------------
# Selbstpruefung der Referenz an Hand-Beispielen (laeuft auch ohne Implementierung)
# ---------------------------------------------------------------------------
def test_reference_self_check_state_machines():
    nan = float("nan")
    # ema_cross: Gleichheit haelt, NaN setzt zurueck
    assert ref_ema_cross_from([nan, 1, 2, 2, 1, 1], [nan, 2, 1, 2, 2, 1]).tolist() == [0, -1, 1, 1, -1, -1]
    # rsi: thr=30 -> L ein bei < 30, aus bei >= 50; S ein bei > 70, aus bei <= 50
    r = [nan, 29, 40, 50, 30, 71, 60, 50.0, nan, 60]
    assert ref_rsi_from(r, 30).tolist() == [0, 1, 1, 0, 0, -1, -1, 0, 0, 0]
    # tsmom
    b = _bars_from([10, 11, 12, 10, 13, 12])
    assert ref_tsmom(b, 2).tolist() == [0, 0, 1, -1, 1, 1]


# ---------------------------------------------------------------------------
# Registry und Template-Objekte
# ---------------------------------------------------------------------------
def test_registry_contains_all_templates():
    s = _strategies()
    names = s.names()
    assert isinstance(names, list)
    for name in TEMPLATE_NAMES:
        assert name in names
        assert name in s.REGISTRY
        assert s.get(name) is s.REGISTRY[name]
    assert names == list(s.REGISTRY)  # Registrierungsreihenfolge
    assert len(names) == len(set(names))


def test_registry_unknown_and_duplicate():
    s = _strategies()
    with pytest.raises(ValueError) as ei:
        s.get("gibt_es_nicht")
    msg = str(ei.value)
    for name in TEMPLATE_NAMES:
        assert name in msg  # Fehlermeldung nennt die verfuegbaren Namen
    before = list(s.names())
    with pytest.raises(ValueError):
        s.register(s.get("tsmom"))
    assert s.names() == before


@pytest.mark.parametrize("name", TEMPLATE_NAMES)
def test_template_fields(name):
    t = _tpl(name)
    assert t.name == name
    for text in (t.edge, t.who_loses, t.description):
        assert isinstance(text, str) and text.strip()
        assert text.isascii()
    assert list(t.axes) == list(EXPECTED_AXES[name])
    for k, vals in t.axes.items():
        assert isinstance(vals, tuple)
        assert tuple(vals) == EXPECTED_AXES[name][k]
        assert list(vals) == sorted(vals)
    assert dict(t.defaults) == EXPECTED_DEFAULTS[name]
    for k, v in t.defaults.items():
        assert min(t.axes[k]) <= v <= max(t.axes[k])


# ---------------------------------------------------------------------------
# Gitter
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", TEMPLATE_NAMES)
def test_grid_rectangular_c_order(name):
    t = _tpl(name)
    grid, shape = t.grid()
    axes = EXPECTED_AXES[name]
    keys = list(axes)
    assert tuple(shape) == tuple(len(v) for v in axes.values())
    assert len(grid) == int(np.prod(shape))
    # C-Order: grid[i] gehoert zu np.unravel_index(i, shape), letzte Achse am schnellsten
    for i, params in enumerate(grid):
        cell = np.unravel_index(i, shape)
        assert params == {k: axes[k][c] for k, c in zip(keys, cell)}
    # jede Kombination genau einmal
    combos = [tuple(p[k] for k in keys) for p in grid]
    assert len(set(combos)) == len(combos)
    assert set(combos) == set(itertools.product(*axes.values()))
    # identisch zu engine.param_grid
    g2, s2 = engine.param_grid(t.axes)
    assert grid == g2 and tuple(shape) == tuple(s2)


def test_ema_cross_slow_greater_fast_on_grid():
    grid, _ = _tpl("ema_cross").grid()
    for p in grid:
        assert _slow(p["fast"], p["mult"]) > p["fast"], p


# ---------------------------------------------------------------------------
# check_params
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", TEMPLATE_NAMES)
def test_check_params_defaults_and_errors(name):
    t = _tpl(name)
    assert t.check_params({}) == EXPECTED_DEFAULTS[name]
    assert t.check_params(dict(EXPECTED_DEFAULTS[name])) == EXPECTED_DEFAULTS[name]
    axes = EXPECTED_AXES[name]
    # teilweise angegeben -> Rest aus den Defaults
    first = list(axes)[0]
    part = t.check_params({first: axes[first][-1]})
    exp = dict(EXPECTED_DEFAULTS[name])
    exp[first] = axes[first][-1]
    assert part == exp
    # Gitterrand ist erlaubt
    for k, vals in axes.items():
        assert t.check_params({k: vals[0]})[k] == vals[0]
        assert t.check_params({k: vals[-1]})[k] == vals[-1]
    # unbekannter Name
    with pytest.raises(ValueError):
        t.check_params({"gibt_es_nicht": 1})
    with pytest.raises(ValueError):
        t.check_params(dict(EXPECTED_DEFAULTS[name], extra=3))
    # ausserhalb [min, max]
    for k, vals in axes.items():
        lo, hi = min(vals), max(vals)
        step = 1 if k in INT_AXES[name] else 0.5
        with pytest.raises(ValueError):
            t.check_params({k: lo - step})
        with pytest.raises(ValueError):
            t.check_params({k: hi + step})
    # int-Achsen: nur ganzzahlige Werte
    for k in INT_AXES[name]:
        vals = axes[k]
        with pytest.raises(ValueError):
            t.check_params({k: vals[0] + 0.5})


@pytest.mark.parametrize("name", TEMPLATE_NAMES)
def test_position_fn_rejects_bad_params(name):
    t = _tpl(name)
    bars = _syn_bars(n=300, seed=3)
    with pytest.raises(ValueError):
        t.position_fn(bars, {"gibt_es_nicht": 1})
    k, vals = next(iter(EXPECTED_AXES[name].items()))
    with pytest.raises(ValueError):
        t.position_fn(bars, {k: max(vals) * 10})


def test_ema_cross_mult_below_range_raises():
    t = _tpl("ema_cross")
    with pytest.raises(ValueError):
        t.position_fn(_syn_bars(n=300), {"fast": 20, "mult": 1.0})  # slow == fast


# ---------------------------------------------------------------------------
# Vergleich mit der Referenz
# ---------------------------------------------------------------------------
FULL_GRID_SERIES = [(1, 0.5), (7, None)]
SAMPLE_SERIES = [(42, 0.5), (3, 0.25), (11, 1.0), (5, None)]


@pytest.mark.parametrize("seed,edge", FULL_GRID_SERIES)
@pytest.mark.parametrize("name", TEMPLATE_NAMES)
def test_matches_reference_full_grid(name, seed, edge):
    t = _tpl(name)
    bars = _syn_bars(seed=seed, edge=edge)
    for params in _grid_ref(name):
        got = t.position_fn(bars, dict(params))
        _assert_same(got, reference(name, bars, params), "%s %r seed=%d" % (name, params, seed))


@pytest.mark.parametrize("seed,edge", SAMPLE_SERIES)
@pytest.mark.parametrize("name", TEMPLATE_NAMES)
def test_matches_reference_more_series(name, seed, edge):
    t = _tpl(name)
    bars = _syn_bars(n=900, seed=seed, edge=edge)
    for params in _sample_params(name, seed=seed):
        got = t.position_fn(bars, dict(params))
        _assert_same(got, reference(name, bars, params), "%s %r seed=%d" % (name, params, seed))


OFF_GRID = {
    "ema_cross": [{"fast": 7, "mult": 1.75}, {"fast": 33, "mult": 4.5}],
    "donchian": [{"n": 17}, {"n": 11}],
    "rsi_revert": [{"n": 9, "thr": 22}, {"n": 28, "thr": 16}],
    "zscore_revert": [{"n": 15, "z": 1.25}, {"n": 11, "z": 2.75}],
    "tsmom": [{"n": 7}, {"n": 249}],
}


@pytest.mark.parametrize("name", TEMPLATE_NAMES)
def test_off_grid_params_inside_range(name):
    """Werte innerhalb [min, max], aber nicht auf dem Gitter sind erlaubt (Vertrag:
    nur 'ausserhalb [min,max]' -> ValueError)."""
    t = _tpl(name)
    bars = _syn_bars(seed=19, edge=0.5)
    for params in OFF_GRID[name]:
        assert t.check_params(params) == params
        _assert_same(t.position_fn(bars, dict(params)), reference(name, bars, params), name)


@pytest.mark.parametrize("name", TEMPLATE_NAMES)
def test_missing_params_use_defaults(name):
    t = _tpl(name)
    bars = _syn_bars(seed=23)
    _assert_same(t.position_fn(bars, {}), reference(name, bars, EXPECTED_DEFAULTS[name]), name)


# ---------------------------------------------------------------------------
# Form, Wertebereich, Warm-up
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", TEMPLATE_NAMES)
def test_output_shape_values_warmup(name):
    t = _tpl(name)
    for seed, edge in [(1, 0.5), (8, None)]:
        bars = _syn_bars(seed=seed, edge=edge)
        for params in _sample_params(name, seed=seed):
            pos = np.asarray(t.position_fn(bars, dict(params)))
            assert pos.ndim == 1 and pos.shape == (len(bars),)
            assert pos.dtype == np.float64
            assert set(np.unique(pos).tolist()) <= {-1.0, 0.0, 1.0}
            w = warmup(name, params)
            assert np.all(pos[:w] == 0.0), (name, params, w)
            # extreme Parameter (z. B. rsi thr=15, zscore z=3) duerfen ganz ohne Signal sein;
            # die Defaults muessen auf diesen Serien handeln (gegen "immer 0")
            if params == EXPECTED_DEFAULTS[name]:
                assert np.any(pos != 0.0), (name, params)


@pytest.mark.parametrize("name", ["ema_cross", "tsmom"])
def test_warmup_boundary_first_signal(name):
    """ema_cross: ab t = slow - 1 gibt es ein Signal (ef != es fast sicher);
    tsmom: ab t = n (close[n] != close[0])."""
    t = _tpl(name)
    bars = _syn_bars(seed=2, edge=0.5)
    for params in _sample_params(name, seed=2):
        pos = t.position_fn(bars, dict(params))
        w = warmup(name, params)
        ref = reference(name, bars, params)
        assert ref[w] != 0.0  # Selbstpruefung der Serie
        assert pos[w] == ref[w] and np.all(pos[:w] == 0.0)


@pytest.mark.parametrize("name", TEMPLATE_NAMES)
def test_deterministic_and_cache_independent(name):
    t = _tpl(name)
    df = make_synthetic("4h", 500, 31, 0.5)
    b1 = Bars(df.copy(), "BTC", "4h", "synthetic")
    b2 = Bars(df.copy(), "BTC", "4h", "synthetic")
    df_before = b1.df.copy()
    params = EXPECTED_DEFAULTS[name]
    p1 = np.array(t.position_fn(b1, dict(params)))
    p1b = np.array(t.position_fn(b1, dict(params)))  # zweiter Aufruf (Cache warm)
    for other in _sample_params(name, seed=4):         # andere Parameter fuellen den Cache
        t.position_fn(b1, dict(other))
    p1c = np.array(t.position_fn(b1, dict(params)))
    p2 = np.array(t.position_fn(b2, dict(params)))     # frisches Objekt
    _assert_same(p1b, p1, name)
    _assert_same(p1c, p1, name)
    _assert_same(p2, p1, name)
    pd.testing.assert_frame_equal(b1.df, df_before)    # Bars-Daten unveraendert


# ---------------------------------------------------------------------------
# Kausalitaet (SPEC §11): Positionen auf bars[:k] == erste k Positionen der vollen Serie
# ---------------------------------------------------------------------------
def _ks(n, w, seed):
    rng = np.random.default_rng(seed)
    ks = {2, 3, 5, w - 2, w - 1, w, w + 1, w + 2, w + 10, n // 2, n - 1, n}
    ks |= set(int(x) for x in rng.integers(2, n + 1, size=6))
    return sorted(k for k in ks if 2 <= k <= n)


@pytest.mark.parametrize("seed,edge", [(1, 0.5), (13, None)])
@pytest.mark.parametrize("name", TEMPLATE_NAMES)
def test_causality_prefix(name, seed, edge):
    t = _tpl(name)
    full_bars = _syn_bars(n=600, seed=seed, edge=edge)
    grid = _grid_ref(name)
    param_sets = [EXPECTED_DEFAULTS[name], grid[0], grid[-1]]
    for params in param_sets:
        full = np.asarray(t.position_fn(full_bars, dict(params)))
        w = warmup(name, params)
        for k in _ks(len(full_bars), w, seed + k_seed(name)):
            part = np.asarray(t.position_fn(_prefix(full_bars, k), dict(params)))
            assert part.shape == (k,)
            _assert_same(part, full[:k], "%s %r k=%d" % (name, params, k))


def k_seed(name):
    return TEMPLATE_NAMES.index(name) * 100


@pytest.mark.parametrize("name", TEMPLATE_NAMES)
def test_causality_future_change_does_not_affect_past(name):
    """Zukunft veraendern (Preise ab Bar j) darf Positionen vor j nicht aendern."""
    t = _tpl(name)
    df = make_synthetic("4h", 600, 77, 0.5)
    j = 400
    df2 = df.copy()
    scale = np.ones(len(df2))
    scale[j:] = 1.3
    for col in ("open", "high", "low", "close"):
        df2[col] = df2[col].to_numpy() * scale
    b1 = Bars(df, "BTC", "4h", "synthetic")
    b2 = Bars(df2, "BTC", "4h", "synthetic")
    for params in _sample_params(name, k=3, seed=5):
        p1 = np.asarray(t.position_fn(b1, dict(params)))
        p2 = np.asarray(t.position_fn(b2, dict(params)))
        _assert_same(p2[:j], p1[:j], "%s %r" % (name, params))


# ---------------------------------------------------------------------------
# Handgebaute Mini-Serien (Preise) mit von Hand vorhergesagten Positionen
# ---------------------------------------------------------------------------
def test_hand_donchian_breakout_uses_previous_bars_only():
    """n = 10; high = close + 0.5, low = close - 0.5.

    t 0..9 : Warm-up -> 0. close 100 ausser close[3] = 104 (high 104.5), close[6] = 96 (low 95.5)
    t = 10 : hi = max(high[0..9]) = 104.5, close 104.5 ist NICHT > hi -> 0
    t = 11 : hi = max(high[1..10]) = 105.0, close 105.2 > 105.0 -> +1
             (inkl. aktueller Bar waere hi = 105.7 -> kein Ausbruch)
    t = 12 : close 100 -> halten +1
    t = 13 : lo = min(low[3..12]) = 95.5, close 95.6 -> halten +1
    t = 14 : lo = min(low[4..13]) = 95.1, close 95.0 < 95.1 -> -1
             (inkl. aktueller Bar waere lo = 94.5 -> kein Ausbruch)
    t = 15 : close 100 -> halten -1
    """
    close = [100.0] * 10 + [104.5, 105.2, 100.0, 95.6, 95.0, 100.0]
    close[3] = 104.0
    close[6] = 96.0
    c = np.array(close)
    bars = _bars_from(c, c + 0.5, c - 0.5)
    expected = np.array([0.0] * 10 + [0, 1, 1, 1, -1, -1], dtype=np.float64)
    _assert_same(ref_donchian(bars, 10), expected, "Referenz")
    _assert_same(_tpl("donchian").position_fn(bars, {"n": 10}), expected, "donchian")


def test_hand_donchian_no_signal_during_warmup():
    """Steiler Anstieg schon im Warm-up: trotzdem 0 bis t = n - 1, ab t = n +1."""
    c = np.arange(1, 31, dtype=np.float64) * 10.0
    bars = _bars_from(c)
    expected = np.array([0.0] * 10 + [1.0] * 20)
    _assert_same(_tpl("donchian").position_fn(bars, {"n": 10}), expected, "donchian")


def test_hand_tsmom_equality_gives_zero():
    """n = 5: pos[t] = sign(close[t] - close[t-5]) fuer t >= 5.

    close: 10 11 12 13 14 | 10 12 12 15 13 | 10 13
    t=5: 10 vs 10 -> 0 ; t=6: 12 vs 11 -> +1 ; t=7: 12 vs 12 -> 0 ; t=8: 15 vs 13 -> +1
    t=9: 13 vs 14 -> -1 ; t=10: 10 vs 10 -> 0 ; t=11: 13 vs 12 -> +1
    """
    bars = _bars_from([10, 11, 12, 13, 14, 10, 12, 12, 15, 13, 10, 13])
    expected = np.array([0, 0, 0, 0, 0, 0, 1, 0, 1, -1, 0, 1], dtype=np.float64)
    _assert_same(ref_tsmom(bars, 5), expected, "Referenz")
    _assert_same(_tpl("tsmom").position_fn(bars, {"n": 5}), expected, "tsmom")


def test_hand_rsi_exit_exactly_at_50_long_and_short():
    """n = 7, thr = 30. Sieben Verluste von je 1 -> RSI[7] = 0 -> Long.
    Dann +6: avg_gain = 6/7 == avg_loss = 6/7 -> RSI[8] == 50 exakt -> Exit (>= 50).
    Spiegelbild fuer Short: RSI[7] = 100 -> Short, dann -6 -> RSI 50 -> Exit (<= 50)."""
    down = [100.0 - i for i in range(8)] + [99.0]          # 100..93, dann 99
    up = [100.0 + i for i in range(8)] + [101.0]           # 100..107, dann 101
    for close, sign in ((down, 1.0), (up, -1.0)):
        bars = _bars_from(close)
        r = indicators.rsi_arr(bars.close, 7)
        assert r[7] == (0.0 if sign > 0 else 100.0) and r[8] == 50.0  # Konstruktion pruefen
        expected = np.array([0.0] * 7 + [sign, 0.0])
        _assert_same(ref_rsi_revert(bars, 7, 30), expected, "Referenz")
        _assert_same(_tpl("rsi_revert").position_fn(bars, {"n": 7, "thr": 30}), expected, "rsi_revert")


def test_hand_zscore_entry_and_hold():
    """n = 10, z = 1.0. close = 100 101 99 101 99 101 99 101 99 100 | 97 99.

    t=9 : Fenster Summe 1000 -> sma 100 == close -> zs = 0 -> kein Einstieg (0)
    t=10: Fenster close[1..10], Summe 997 -> sma 99.7, zs = -2.02 < -1 -> Long
    t=11: Fenster close[2..11], Summe 995 -> sma 99.5, zs = -0.39 (zwischen -1 und 0) -> halten
    """
    c = np.array([100.0, 101, 99, 101, 99, 101, 99, 101, 99, 100, 97, 99])
    m = indicators.sma_arr(c, 10)
    s = indicators.rolling_std_arr(c, 10, 1)
    assert m[9] == 100.0 and c[9] - m[9] == 0.0 and s[9] > 0.0
    assert (c[10] - m[10]) / s[10] < -1.0 and -1.0 < (c[11] - m[11]) / s[11] < 0.0
    bars = _bars_from(c)
    expected = np.array([0.0] * 10 + [1.0, 1.0])
    _assert_same(ref_zscore_revert(bars, 10, 1.0), expected, "Referenz")
    _assert_same(_tpl("zscore_revert").position_fn(bars, {"n": 10, "z": 1.0}), expected, "zscore_revert")


def test_hand_zscore_exit_at_exact_zero_price_series():
    """n = 10, z = 1.0; nach einem Long-Einstieg exakt zs = 0 -> Exit (zs >= 0)."""
    # t=11: Fenster close[2..11] = [100 x 8, 91, 99], Summe 990 -> sma 99 == close[11].
    close = [100.0, 100, 100, 100, 100, 100, 100, 100, 100, 100, 91, 99]
    c = np.array(close)
    m = indicators.sma_arr(c, 10)
    s = indicators.rolling_std_arr(c, 10, 1)
    # t=10: Fenster [100 x 9, 91] -> sma 99.1, zs = -8.1/std(=2.846) < -1 -> Long
    # t=11: Fenster close[2..11] = [100 x 8, 91, 99], Summe 990 -> sma 99 == close -> zs = 0 -> Exit
    assert m[11] == 99.0 and c[11] - m[11] == 0.0 and s[11] > 0.0
    assert (c[10] - m[10]) / s[10] < -1.0
    bars = _bars_from(c)
    expected = np.array([0.0] * 10 + [1.0, 0.0])  # t=9: std == 0 -> kein Signal
    _assert_same(ref_zscore_revert(bars, 10, 1.0), expected, "Referenz")
    _assert_same(_tpl("zscore_revert").position_fn(bars, {"n": 10, "z": 1.0}), expected, "zscore_revert")


def test_hand_zscore_constant_window_std_zero_no_signal():
    """Konstante Preise: std == 0 -> zs NaN -> kein Signal (Position 0, nie inf/NaN)."""
    bars = _bars_from(np.full(40, 100.0))
    pos = _tpl("zscore_revert").position_fn(bars, {"n": 10, "z": 1.0})
    _assert_same(pos, np.zeros(40), "zscore_revert")


# ---------------------------------------------------------------------------
# Handgebaute Indikatorreihen im Cache (exakte Schwellen der Zustandsmaschinen)
# ---------------------------------------------------------------------------
NAN = float("nan")


def test_cache_rsi_revert_thresholds():
    """thr = 30, n = 14 (Cache-Key ("rsi", 14)).

    t : r     -> L S pos
    0 : NaN   -> 0 0  0
    1 : 30    -> 0 0  0   (30 ist nicht < 30)
    2 : 29.9  -> 1 0  1
    3 : 49.9  -> 1 0  1   (halten)
    4 : 50    -> 0 0  0   (Exit genau bei 50)
    5 : 70    -> 0 0  0   (70 ist nicht > 70)
    6 : 70.1  -> 0 1 -1
    7 : 50.1  -> 0 1 -1   (halten)
    8 : 50    -> 0 0  0   (Exit genau bei 50)
    9 : 10    -> 1 0  1
    10: NaN   -> 0 0  0   (Warm-up/NaN setzt zurueck)
    11: 40    -> 0 0  0   (kein alter Zustand)
    12: 80    -> 0 1 -1
    13: 20    -> 1 0  1   (Short-Exit da <= 50, Long-Einstieg)
    """
    r = [NAN, 30, 29.9, 49.9, 50, 70, 70.1, 50.1, 50, 10, NAN, 40, 80, 20]
    expected = np.array([0, 0, 1, 1, 0, 0, -1, -1, 0, 1, 0, 0, -1, 1], dtype=np.float64)
    _assert_same(ref_rsi_from(r, 30), expected, "Referenz")
    bars = _syn_bars(n=len(r), seed=1)
    _inject(bars, ("rsi", 14), r)
    _assert_same(_tpl("rsi_revert").position_fn(bars, {"n": 14, "thr": 30}), expected, "rsi_revert")


def test_cache_zscore_thresholds_and_nan_reset():
    """n = 20, z = 2.0. close = 100 + zs, sma = 100, std = 1 (Keys ("sma", 20),
    ("rolling_std", 20, 1)) -> (close - sma) / std = zs; an t = 9 std = 0 -> NaN -> Zustand 0.

    zs : NaN -2 -2.01 -1 0 2 2.01 1 0 [std=0] -1 -3 0.5 3 -0.5
    pos:  0   0   1    1 0 0  -1  -1 0   0     0  1  0  -1   0
    """
    zs = [NAN, -2.0, -2.01, -1.0, 0.0, 2.0, 2.01, 1.0, 0.0, 5.0, -1.0, -3.0, 0.5, 3.0, -0.5]
    n = len(zs)
    close = np.array([100.0 if v != v else 100.0 + v for v in zs])
    sma = np.full(n, 100.0)
    sma[0] = NAN
    std = np.ones(n)
    std[0] = NAN
    std[9] = 0.0
    expected = np.array([0, 0, 1, 1, 0, 0, -1, -1, 0, 0, 0, 1, 0, -1, 0], dtype=np.float64)
    _assert_same(ref_zscore_from(close, sma, std, 2.0), expected, "Referenz")
    bars = _bars_from(close)
    _inject(bars, ("sma", 20), sma)
    _inject(bars, ("rolling_std", 20, 1), std)
    _assert_same(_tpl("zscore_revert").position_fn(bars, {"n": 20, "z": 2.0}), expected, "zscore_revert")


def test_cache_ema_cross_equality_holds_previous():
    """fast = 10, mult = 2.0 -> slow = 20 (Keys ("ema", 10), ("ema", 20)).

    ef : x   x   2 3 3 1 1 2   x 2 2
    es : NaN NaN 1 3 2 2 1 1 NaN 2 1
    pos: 0   0   1 1 1 -1 -1 1 0 0 1   (Gleichheit -> pos[t-1]; NaN setzt zurueck)
    """
    ef = [5.0, 5.0, 2, 3, 3, 1, 1, 2, 5.0, 2, 2]
    es = [NAN, NAN, 1, 3, 2, 2, 1, 1, NAN, 2, 1]
    expected = np.array([0, 0, 1, 1, 1, -1, -1, 1, 0, 0, 1], dtype=np.float64)
    _assert_same(ref_ema_cross_from(ef, es), expected, "Referenz")
    bars = _syn_bars(n=len(ef), seed=3)
    _inject(bars, ("ema", 10), ef)
    _inject(bars, ("ema", 20), es)
    _assert_same(_tpl("ema_cross").position_fn(bars, {"fast": 10, "mult": 2.0}), expected, "ema_cross")


def test_cache_ema_cross_slow_rounding():
    """slow = floor(fast * mult + 0.5): fast 13, mult 2.5 -> 32.5 + 0.5 -> 33 (nicht 32)."""
    assert _slow(13, 2.5) == 33 and _slow(15, 1.5) == 23 and _slow(5, 1.5) == 8
    n = 6
    bars = _syn_bars(n=n, seed=4)
    _inject(bars, ("ema", 13), [1.0] * n)
    _inject(bars, ("ema", 33), [0.0] * n)   # ef > es -> immer +1
    _inject(bars, ("ema", 32), [2.0] * n)   # falsch gerundet -> immer -1
    pos = _tpl("ema_cross").position_fn(bars, {"fast": 13, "mult": 2.5})
    _assert_same(pos, np.ones(n), "ema_cross slow-Rundung")


def test_cache_donchian_equal_is_no_breakout():
    """close == hi bzw. close == lo ist kein Ausbruch (strikt > bzw. <); NaN setzt zurueck."""
    bars = _syn_bars(n=8, seed=5)
    c = bars.close
    hi = c + np.array([NAN, 0.0, -1e-9, 1.0, 1.0, NAN, 1.0, 1.0])
    lo = c + np.array([NAN, -1.0, -1.0, 0.0, 1e-9, NAN, -1.0, -1.0])
    # t1: c == hi -> 0 ; t2: c > hi -> +1 ; t3: c == lo -> halten +1 ; t4: c < lo -> -1
    # t5: NaN -> 0 ; t6, t7: weder noch -> 0 (Zustand zurueckgesetzt)
    expected = np.array([0, 0, 1, 1, -1, 0, 0, 0], dtype=np.float64)
    _assert_same(ref_donchian_from(c, hi, lo), expected, "Referenz")
    _inject(bars, ("donchian_high", 20), hi)
    _inject(bars, ("donchian_low", 20), lo)
    _assert_same(_tpl("donchian").position_fn(bars, {"n": 20}), expected, "donchian")
