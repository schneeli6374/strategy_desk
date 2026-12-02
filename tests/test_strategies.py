"""Tests fuer die Strategie-Templates und ihre Registry (SPEC §4, §11 Kausalitaet).

Handbeispiele: kurze kuenstliche Serien. Fuer exakte Schwellen (Gleichheit,
<, <=, >=) werden Indikatorwerte direkt in den Cache des Bars-Objekts gelegt
(gleiche Keys wie indicators.*); die Templates lesen sie dann ueber indicators.
Zusaetzlich je Template ein Beispiel mit echt berechneten Indikatoren.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from strategy_desk import cli, data, engine, indicators, lab, strategies
from strategy_desk.data import Bars
from strategy_desk.strategies import Template, ema_cross
from strategy_desk.strategies.base import latch

NAMES = ["ema_cross", "donchian", "rsi_revert", "zscore_revert", "tsmom"]
NAN = float("nan")


def make_bars(close, high=None, low=None, tf="4h"):
    close = np.asarray(close, dtype=np.float64)
    high = close if high is None else np.asarray(high, dtype=np.float64)
    low = close if low is None else np.asarray(low, dtype=np.float64)
    idx = pd.date_range("2024-01-01", periods=len(close), freq=tf, tz="UTC", name="t")
    df = pd.DataFrame({"open": close, "high": high, "low": low, "close": close,
                       "volume": np.ones(len(close))}, index=idx)
    return Bars(df, "TEST", tf, "csv")


@pytest.fixture(scope="module")
def syn_df():
    return data.make_synthetic("4h", 420, seed=7, edge=0.5)


def syn_bars(df, k=None):
    sub = df if k is None else df.iloc[:k]
    return Bars(sub, "SYN", "4h", "synthetic")


def warmup(name, p):
    """Erster Index, an dem die Position != 0 sein darf (laut Vertrag)."""
    if name == "ema_cross":
        return ema_cross.slow_span(p["fast"], p["mult"]) - 1
    if name == "zscore_revert":
        return p["n"] - 1
    return p["n"]  # donchian, rsi_revert, tsmom


def inject(bars, key, values):
    arr = np.asarray(values, dtype=np.float64)
    assert arr.shape[0] == len(bars)
    arr.flags.writeable = False
    bars.cache[key] = arr


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def test_registry_names_and_get():
    assert strategies.names() == NAMES
    assert list(strategies.REGISTRY) == NAMES
    for name in NAMES:
        t = strategies.get(name)
        assert isinstance(t, Template) and t.name == name
        assert strategies.REGISTRY[name] is t


def test_registry_unknown_lists_names():
    with pytest.raises(ValueError) as exc:
        strategies.get("nope")
    msg = str(exc.value)
    assert "'nope'" in msg
    for name in NAMES:
        assert name in msg


def test_registry_duplicate_and_new_template(monkeypatch):
    with pytest.raises(ValueError, match="bereits registriert"):
        strategies.register(strategies.get("tsmom"))
    with pytest.raises(ValueError):
        strategies.register("tsmom")  # kein Template
    # neues Template in wenigen Zeilen (auf einer Kopie der Registry)
    monkeypatch.setattr(strategies, "REGISTRY", dict(strategies.REGISTRY))

    def positions(bars, params):
        return latch(np.where(np.isnan(indicators.sma(bars, params["n"])), 0.0, 1.0))

    t = strategies.register(Template(name="mini", axes={"n": (2, 3)}, defaults={"n": 2},
                                     positions=positions, edge="e", who_loses="w"))
    assert strategies.names() == NAMES + ["mini"] and strategies.get("mini") is t
    assert t.position_fn(make_bars([1.0, 2.0, 3.0]), {"n": 3}).tolist() == [0.0, 0.0, 1.0]
    with pytest.raises(ValueError):
        strategies.register(Template(name="mini", axes={}, defaults={}, positions=positions))


def test_template_definitions_complete():
    for name in NAMES:
        t = strategies.get(name)
        for text in (t.edge, t.who_loses, t.description):
            assert isinstance(text, str) and len(text) > 20
            text.encode("ascii")
        assert set(t.defaults) == set(t.axes)
        for key, vals in t.axes.items():
            assert isinstance(vals, tuple) and list(vals) == sorted(set(vals))
            assert t.defaults[key] in vals
        assert t.check_params({}) == t.defaults


def test_contract_axes_and_defaults():
    exp = {
        "ema_cross": ({"fast": (5, 8, 10, 13, 15, 20, 25, 30, 40, 50),
                       "mult": (1.5, 2.0, 2.5, 3.0, 4.0, 5.0)}, {"fast": 20, "mult": 2.5}),
        "donchian": ({"n": (10, 15, 20, 30, 40, 55, 70, 90, 120, 150)}, {"n": 55}),
        "rsi_revert": ({"n": (7, 10, 14, 20, 28), "thr": (15, 20, 25, 30, 35)}, {"n": 14, "thr": 30}),
        "zscore_revert": ({"n": (10, 20, 30, 50, 80, 120), "z": (1.0, 1.5, 2.0, 2.5, 3.0)},
                          {"n": 20, "z": 2.0}),
        "tsmom": ({"n": (5, 10, 20, 30, 50, 80, 120, 180, 250)}, {"n": 50}),
    }
    for name, (axes, defaults) in exp.items():
        t = strategies.get(name)
        assert t.axes == axes and list(t.axes) == list(axes)
        assert t.defaults == defaults


def test_template_constructor_validation():
    pos = lambda bars, p: np.zeros(len(bars))  # noqa: E731
    with pytest.raises(ValueError, match="aufsteigend"):
        Template(name="x", axes={"n": (3, 2)}, defaults={"n": 2}, positions=pos)
    with pytest.raises(ValueError, match="Standardwert fehlt"):
        Template(name="x", axes={"n": (2, 3)}, defaults={}, positions=pos)
    with pytest.raises(ValueError, match="ausserhalb"):
        Template(name="x", axes={"n": (2, 3)}, defaults={"n": 9}, positions=pos)
    with pytest.raises(ValueError, match="unbekannt"):
        Template(name="x", axes={"n": (2, 3)}, defaults={"n": 2, "m": 1}, positions=pos)
    with pytest.raises(ValueError):
        Template(name="", axes={}, defaults={}, positions=pos)
    with pytest.raises(ValueError):
        Template(name="x", axes={"n": (True, 2)}, defaults={"n": 2}, positions=pos)


# ---------------------------------------------------------------------------
# Gitter
# ---------------------------------------------------------------------------
def test_grid_rectangular():
    for name in NAMES:
        t = strategies.get(name)
        grid, shape = t.grid()
        assert shape == tuple(len(v) for v in t.axes.values())
        assert len(grid) == math.prod(shape)
        assert (grid, shape) == engine.param_grid(t.axes)
        keys = list(t.axes)
        for i, p in enumerate(grid):
            cell = np.unravel_index(i, shape)
            assert p == {k: t.axes[k][c] for k, c in zip(keys, cell)}
            assert t.check_params(p) == p
    assert strategies.get("ema_cross").grid()[1] == (10, 6)


def test_ema_cross_slow_always_greater_than_fast():
    grid, _shape = strategies.get("ema_cross").grid()
    for p in grid:
        slow = ema_cross.slow_span(p["fast"], p["mult"])
        assert slow == int(math.floor(p["fast"] * p["mult"] + 0.5))
        assert slow > p["fast"]
    assert ema_cross.slow_span(20, 2.5) == 50
    assert ema_cross.slow_span(5, 1.5) == 8      # 7.5 -> 8 (kaufmaennisch)
    assert ema_cross.slow_span(13, 1.5) == 20    # 19.5 -> 20
    with pytest.raises(ValueError):
        ema_cross.slow_span(5, 1.0)


# ---------------------------------------------------------------------------
# check_params
# ---------------------------------------------------------------------------
def test_check_params_defaults_and_types():
    t = strategies.get("ema_cross")
    assert t.check_params({}) == {"fast": 20, "mult": 2.5}
    assert t.check_params(None) == {"fast": 20, "mult": 2.5}
    p = t.check_params({"mult": 3, "fast": 10.0})
    assert p == {"fast": 10, "mult": 3.0} and list(p) == ["fast", "mult"]
    assert type(p["fast"]) is int and type(p["mult"]) is float
    assert t.check_params({"fast": np.int64(7), "mult": np.float64(1.75)}) == {"fast": 7, "mult": 1.75}
    # Grenzen gehoeren dazu, Zwischenwerte im Bereich sind erlaubt
    assert t.check_params({"fast": 5, "mult": 5.0}) == {"fast": 5, "mult": 5.0}
    assert t.check_params({"fast": 50, "mult": 1.5}) == {"fast": 50, "mult": 1.5}
    assert strategies.get("rsi_revert").check_params({"thr": 22}) == {"n": 14, "thr": 22}


@pytest.mark.parametrize("name,params,match", [
    ("ema_cross", {"slow": 50}, "unbekannter Parameter"),
    ("ema_cross", {"fast": 4}, "ausserhalb"),
    ("ema_cross", {"fast": 51}, "ausserhalb"),
    ("ema_cross", {"mult": 1.49}, "ausserhalb"),
    ("ema_cross", {"mult": 5.01}, "ausserhalb"),
    ("ema_cross", {"fast": 20.5}, "ganzzahlig"),
    ("ema_cross", {"fast": "20"}, "keine endliche"),
    ("ema_cross", {"mult": "x"}, "keine endliche"),
    ("ema_cross", {"fast": True}, "keine endliche"),
    ("ema_cross", {"mult": float("nan")}, "keine endliche"),
    ("ema_cross", {"mult": float("inf")}, "keine endliche"),
    ("donchian", {"n": 9}, "ausserhalb"),
    ("donchian", {"n": 151}, "ausserhalb"),
    ("rsi_revert", {"thr": 22.5}, "ganzzahlig"),
    ("rsi_revert", {"thr": 40}, "ausserhalb"),
    ("zscore_revert", {"z": 0.5}, "ausserhalb"),
    ("zscore_revert", {"n": 15.5}, "ganzzahlig"),
    ("tsmom", {"n": 4}, "ausserhalb"),
    ("tsmom", {"n": 251}, "ausserhalb"),
    ("tsmom", {"m": 1}, "unbekannter Parameter"),
])
def test_check_params_errors(name, params, match):
    t = strategies.get(name)
    with pytest.raises(ValueError, match=match):
        t.check_params(params)
    with pytest.raises(ValueError, match=match):
        t.position_fn(make_bars([1.0, 2.0]), params)


def test_check_params_not_a_mapping():
    with pytest.raises(ValueError):
        strategies.get("tsmom").check_params([("n", 5)])


# ---------------------------------------------------------------------------
# Allgemeine Eigenschaften der Positionen
# ---------------------------------------------------------------------------
def test_positions_dtype_length_values_and_cache(syn_df):
    bars = syn_bars(syn_df)
    for name in NAMES:
        t = strategies.get(name)
        pos = t.position_fn(bars, {})
        assert pos.dtype == np.float64 and pos.shape == (len(bars),)
        assert set(np.unique(pos).tolist()) <= {-1.0, 0.0, 1.0}
        assert not np.signbit(pos[pos == 0.0]).any()  # kein -0.0
        assert set(np.unique(pos).tolist()) == {-1.0, 0.0, 1.0}  # auf 420 Bars alle Zustaende
        again = t.position_fn(bars, {})
        assert again.tobytes() == pos.tobytes()  # deterministisch
    # Indikatoren liegen im Cache des Bars-Objekts
    for key in [("ema", 20), ("ema", 50), ("donchian_high", 55), ("donchian_low", 55), ("rsi", 14),
                ("sma", 20), ("rolling_std", 20, 1)]:
        assert key in bars.cache, key


def test_warmup_position_zero_full_grid(syn_df):
    bars = syn_bars(syn_df)
    for name in NAMES:
        t = strategies.get(name)
        grid, _ = t.grid()
        for p in grid:
            pos = t.position_fn(bars, p)
            w = warmup(name, p)
            assert not pos[:w].any(), (name, p)


@pytest.mark.parametrize("name,params,close", [
    ("ema_cross", {"fast": 5, "mult": 1.5}, np.arange(100.0, 130.0)),          # steigend
    ("donchian", {"n": 10}, np.arange(100.0, 130.0)),
    ("rsi_revert", {"n": 7, "thr": 30}, np.arange(130.0, 100.0, -1.0)),       # fallend -> RSI 0
    ("zscore_revert", {"n": 10, "z": 1.0}, np.arange(100.0, 130.0)),          # z = 1.49 > 1
    ("tsmom", {"n": 5}, np.arange(100.0, 130.0)),
])
def test_warmup_boundary_exact(name, params, close):
    """Erste Position genau am ersten gueltigen Indikator-Index, davor 0."""
    t = strategies.get(name)
    pos = t.position_fn(make_bars(close), params)
    w = warmup(name, params)
    assert not pos[:w].any()
    assert pos[w] != 0.0
    expected = -1.0 if name == "zscore_revert" else 1.0
    assert pos[w] == expected


def _causality_params():
    out = []
    for name in NAMES:
        t = strategies.get(name)
        lo = {k: v[0] for k, v in t.axes.items()}
        hi = {k: v[-1] for k, v in t.axes.items()}
        mid = {k: v[len(v) // 2] for k, v in t.axes.items()}
        for p in (lo, dict(t.defaults), mid, hi):
            if (name, p) not in out:
                out.append((name, p))
    return out


@pytest.mark.parametrize("name,params", _causality_params())
def test_causality_prefix(syn_df, name, params):
    """SPEC §11: Positionen auf bars[:k] == erste k Positionen der vollen Serie."""
    t = strategies.get(name)
    full = t.position_fn(syn_bars(syn_df), params)
    w = warmup(name, params)
    n = len(syn_df)
    ks = set(range(1, 6)) | set(range(max(1, w - 4), min(n, w + 30))) | {n // 2, n - 1, n}
    for k in sorted(ks):
        part = t.position_fn(syn_bars(syn_df, k), params)
        assert part.shape == (k,)
        assert np.array_equal(part, full[:k]), (name, params, k)


def test_causality_future_change_does_not_matter(syn_df):
    """Aendert man nur Daten ab Bar j, bleiben die Positionen vor j gleich."""
    j = 300
    df2 = syn_df.copy()
    df2.iloc[j:, :4] = df2.iloc[j:, :4].to_numpy() * 1.3
    for name in NAMES:
        t = strategies.get(name)
        a = t.position_fn(syn_bars(syn_df), {})
        b = t.position_fn(Bars(df2, "SYN", "4h", "synthetic"), {})
        assert np.array_equal(a[:j], b[:j]), name


def test_latch():
    assert latch(np.array([NAN, 1, NAN, 0, NAN, -1, NAN])).tolist() == [0, 1, 1, 0, 0, -1, -1]
    assert latch(np.array([])).tolist() == []
    assert latch(np.array([NAN, NAN])).tolist() == [0.0, 0.0]


# ---------------------------------------------------------------------------
# Handbeispiele je Template
# ---------------------------------------------------------------------------
def test_ema_cross_hand_injected():
    # fast=5, mult=1.5 -> slow=8 -> es NaN fuer t < 7
    bars = make_bars(np.full(12, 100.0))
    ef = [NAN] * 4 + [5, 5, 5] + [1, 2, 2, 1, 1]
    es = [NAN] * 7 + [1, 1, 2, 2, 1]
    inject(bars, ("ema", 5), ef)
    inject(bars, ("ema", 8), es)
    pos = strategies.get("ema_cross").position_fn(bars, {"fast": 5, "mult": 1.5})
    # t7 gleich -> pos[t-1] = 0; t8 ef>es -> +1; t9 gleich -> halten; t10 ef<es -> -1; t11 gleich
    assert pos.tolist() == [0] * 7 + [0, 1, 1, -1, -1]


def test_ema_cross_hand_real():
    close = [100.0] * 12 + [120.0] * 6 + [80.0] * 8
    t = strategies.get("ema_cross")
    pos = t.position_fn(make_bars(close), {"fast": 5, "mult": 1.5})
    ef = indicators.ema_arr(close, 5)
    es = indicators.ema_arr(close, 8)
    exp, prev = [], 0.0
    for i in range(len(close)):
        if np.isnan(es[i]):
            prev = 0.0
        elif ef[i] > es[i]:
            prev = 1.0
        elif ef[i] < es[i]:
            prev = -1.0
        exp.append(prev)
    assert pos.tolist() == exp
    assert not pos[:7].any() and pos[12] == 1.0 and pos[-1] == -1.0  # nach Sprung hoch long, dann short


def test_donchian_hand():
    close = list(np.arange(100.0, 110.0)) + [110.0, 105.0, 100.0, 100.0, 110.0, 111.0]
    t = strategies.get("donchian")
    pos = t.position_fn(make_bars(close), {"n": 10})
    # t10: 110 > hi 109 -> +1; t11: halten; t12: 100 < lo 102 -> -1;
    # t13: 100 == lo 100 -> halten; t14: 110 == hi 110 -> halten; t15: 111 > 110 -> +1
    assert pos.tolist() == [0] * 10 + [1, 1, -1, -1, -1, 1]
    # Ausbruch zaehlt gegen high/low, nicht gegen close
    c = np.asarray(close)
    pos2 = t.position_fn(make_bars(c, high=c + 5.0, low=c - 5.0), {"n": 10})
    # t10: hi = max(high[0..9]) = 114 -> 110 nicht > 114; lo = 95 -> halten (0)
    assert pos2[10] == 0.0
    assert not pos2.any()


def test_donchian_hand_injected():
    bars = make_bars(np.array([5.0] * 10 + [5, 7, 5, 3, 5, 4, 5], dtype=float))
    hi = [NAN] * 10 + [6.0] * 7
    lo = [NAN] * 10 + [4.0] * 7
    inject(bars, ("donchian_high", 10), hi)
    inject(bars, ("donchian_low", 10), lo)
    pos = strategies.get("donchian").position_fn(bars, {"n": 10})
    # close: 5 (0), 7>6 (+1), 5 (halten), 3<4 (-1), 5 (halten), 4==lo (halten), 5
    assert pos.tolist() == [0] * 10 + [0, 1, 1, -1, -1, -1, -1]


def test_rsi_revert_hand_injected():
    r = [NAN] * 7 + [25, 40, 50, 30, 29.9, 70, 70.1, 60, 50.0, 50.1, 75, 20, 80]
    bars = make_bars(np.full(len(r), 100.0))
    inject(bars, ("rsi", 7), r)
    pos = strategies.get("rsi_revert").position_fn(bars, {"n": 7, "thr": 30})
    exp = [0] * 7 + [
        1,    # 25 < 30 -> long
        1,    # 40: halten
        0,    # 50 >= 50 -> Exit long (und 50 <= 50 -> kein short)
        0,    # 30 nicht < 30
        1,    # 29.9 < 30
        0,    # 70 >= 50 -> Exit long; 70 nicht > 70
        -1,   # 70.1 > 70 -> short
        -1,   # 60: halten
        0,    # 50 <= 50 -> Exit short
        0,    # 50.1: kein Zustand
        -1,   # 75 > 70
        1,    # 20: Exit short (<= 50) und long (< 30)
        -1,   # 80: Exit long (>= 50) und short (> 70)
    ]
    assert pos.tolist() == exp


def test_rsi_revert_hand_real():
    t = strategies.get("rsi_revert")
    close = list(np.arange(115.0, 100.0, -1.0)) + [101.0, 102.0, 103.0]
    pos = t.position_fn(make_bars(close), {"n": 7, "thr": 30})
    r = indicators.rsi_arr(close, 7)
    # fallend: RSI = 0 -> long ab Index 7; nach dem Anstieg RSI >= 50? -> pruefen per Referenz
    L = S = 0
    exp = []
    for v in r:
        if np.isnan(v):
            L = S = 0
        else:
            L = 1 if v < 30 else (0 if v >= 50 else L)
            S = 1 if v > 70 else (0 if v <= 50 else S)
        exp.append(float(L - S))
    assert pos.tolist() == exp
    assert pos[:7].tolist() == [0] * 7 and pos[7:15].tolist() == [1] * 8


def test_zscore_revert_hand_injected():
    n = 20
    close = [100.0] * 9 + [97.9, 99, 100, 98, 102, 102.5, 101, 101, 101, 97, 103]
    assert len(close) == n
    bars = make_bars(close)
    inject(bars, ("sma", 10), [NAN] * 9 + [100.0] * 11)
    std = [NAN] * 9 + [1.0] * 11
    std[16] = 0.0
    inject(bars, ("rolling_std", 10, 1), std)
    pos = strategies.get("zscore_revert").position_fn(bars, {"n": 10, "z": 2.0})
    exp = [0] * 9 + [
        1,    # zs -2.1 < -2 -> long
        1,    # -1: halten
        0,    # 0 >= 0 -> Exit long (und 0 <= 0 -> kein short)
        0,    # -2.0 nicht < -2
        0,    # +2.0 nicht > 2
        -1,   # 2.5 > 2 -> short
        -1,   # 1: halten
        0,    # std == 0 -> zs NaN -> Zustand 0
        0,    # 1: kein Zustand mehr (zurueckgesetzt)
        1,    # -3 -> long
        -1,   # +3: Exit long (>= 0) und short (> 2)
    ]
    assert pos.tolist() == exp


def test_zscore_revert_hand_real():
    t = strategies.get("zscore_revert")
    # Ausreisser d im sonst konstanten Fenster: zs = sign(d) * (n-1)/sqrt(n) = -2.846 bei n=10
    close = [100.0] * 9 + [90.0, 100.0, 100.0]
    pos = t.position_fn(make_bars(close), {"n": 10, "z": 2.5})
    assert pos.tolist() == [0] * 9 + [1, 0, 0]
    # konstante Preise -> std 0 -> nie ein Signal
    assert not t.position_fn(make_bars([100.0] * 30), {"n": 10, "z": 1.0}).any()
    # Ausreisser nach oben -> short
    pos = t.position_fn(make_bars([100.0] * 9 + [110.0, 105.0]), {"n": 10, "z": 2.5})
    assert pos.tolist() == [0] * 9 + [-1, -1]


def test_tsmom_hand():
    close = [10, 11, 12, 13, 14, 15, 9, 13, 13, 20]
    t = strategies.get("tsmom")
    pos = t.position_fn(make_bars(close), {"n": 5})
    # t5: 15 > 10; t6: 9 < 11; t7: 13 > 12; t8: 13 == 13 -> 0; t9: 20 > 14
    assert pos.tolist() == [0] * 5 + [1, -1, 1, 0, 1]
    # weniger Bars als n -> nur 0
    assert t.position_fn(make_bars(close[:4]), {"n": 5}).tolist() == [0] * 4
    assert t.position_fn(make_bars(close[:5]), {"n": 5}).tolist() == [0] * 5


# ---------------------------------------------------------------------------
# lab / CLI
# ---------------------------------------------------------------------------
def test_lab_get_position_fn_uses_templates():
    assert lab.get_position_fn("hold") is lab.hold_positions
    bars = make_bars(np.arange(100.0, 130.0))
    for name in NAMES:
        assert lab.get_position_fn(name)(bars, {}).tolist() == \
            strategies.get(name).position_fn(bars, {}).tolist()
    with pytest.raises(ValueError) as exc:
        lab.get_position_fn("nope")
    for name in ["hold"] + NAMES:
        assert name in str(exc.value)


@pytest.fixture(scope="module")
def cli_root(tmp_path_factory):
    return tmp_path_factory.mktemp("cli_root")


@pytest.mark.parametrize("name,params,shown", [
    ("ema_cross", ["fast=20", "mult=3"], "fast=20 mult=3.0"),
    ("ema_cross", [], "fast=20 mult=2.5"),
    ("donchian", ["n=55"], "n=55"),
    ("rsi_revert", ["thr=25"], "n=14 thr=25"),
    ("zscore_revert", ["n=30"], "n=30 z=2.0"),
    ("tsmom", ["n=50"], "n=50"),
])
def test_cli_backtest_each_template_synthetic(cli_root, capsys, name, params, shown):
    argv = ["backtest", "--source", "synthetic", "--synthetic", "0.5", "--strategy", name,
            "--root", str(cli_root)]
    if params:
        argv += ["--params"] + params
    assert cli.main(argv) == 0
    cap = capsys.readouterr()
    (cap.out + cap.err).encode("ascii")
    assert "Strategie            %s" % name in cap.out
    assert "Params               %s\n" % shown in cap.out
    assert "Profit Factor" in cap.out and "ignoriert" not in cap.out


def test_cli_backtest_unknown_strategy_and_bad_params(cli_root, capsys):
    assert cli.main(["backtest", "--source", "synthetic", "--strategy", "nope",
                     "--root", str(cli_root)]) == 1
    cap = capsys.readouterr()
    assert "Strategie 'nope' unbekannt" in cap.err and "Traceback" not in cap.err
    for name in ["hold"] + NAMES:
        assert name in cap.err
    assert cli.main(["backtest", "--source", "synthetic", "--strategy", "tsmom", "--params", "n=3",
                     "--root", str(cli_root)]) == 1
    cap = capsys.readouterr()
    assert "ausserhalb" in cap.err and "[5, 250]" in cap.err
