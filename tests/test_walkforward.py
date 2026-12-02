"""Tests fuer walkforward.py (SPEC §6 Gate 3, §11: Folds ueberlappen nicht, OOS nie zur Wahl derselben Fold)."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd
import pytest

from strategy_desk import engine, metrics, permute, split, strategies, sweep, walkforward
from strategy_desk.config import Config, GateConfig
from strategy_desk.data import Bars, make_synthetic
from strategy_desk.net import DataError
from strategy_desk.split import InsufficientData
from strategy_desk.strategies import Template
from strategy_desk.walkforward import Fold, WFResult, fold_bounds, gate3, gate3_check, run_walkforward

# Kleine Testwelt: 4h-Bars, Trainingsfenster 60 Tage (360 Bars), Schritt 10 Tage (60 Bars)
N = 900
TRAIN = 60
STEP = 10
D0 = TRAIN * 6           # 360 = erster Walk-forward-Bar bei train_days = 60
TEMPLATES = list(strategies.names())
OHLC = ["open", "high", "low", "close"]


# ---------------------------------------------------------------------------
# Hilfen
# ---------------------------------------------------------------------------
def _cfg(objective="pf", train=TRAIN, step=STEP):
    cfg = Config()
    cfg.train_days = train
    cfg.gates.wf_step_days = step
    cfg.gates.wf_min_days = 30
    cfg.engine.objective = objective
    return cfg.validate()


def _bars(n=N, seed=1, edge=0.5):
    return Bars(make_synthetic("4h", n, seed, edge), "SYN", "4h", "synthetic")


def _times(n, start="2024-01-01"):
    return pd.date_range(start, periods=n, freq="4h", tz="UTC")


def _with_df(bars, df):
    return Bars(df, bars.symbol, bars.tf, bars.source)


def _replace_from(bars, start, seed):
    """Alle Bars >= start beliebig veraendern: OHLC (und Volumen) aus einer ANDEREN Serie, skaliert."""
    df = bars.df.copy(deep=True)
    rng = np.random.default_rng(seed)
    m = len(df) - start
    other = make_synthetic("4h", m, 1000 + seed, edge=float(rng.uniform(0.0, 2.0)))
    scale = float(np.exp(rng.uniform(-1.0, 1.0)))
    for col in OHLC:
        df.iloc[start:, df.columns.get_loc(col)] = other[col].to_numpy() * scale
    df.iloc[start:, df.columns.get_loc("volume")] = other["volume"].to_numpy()[::-1]
    return _with_df(bars, df)


def _set_close(bars, t, new_close):
    """Nur close[t] aendern (high/low konsistent nachziehen)."""
    df = bars.df.copy(deep=True)
    j = df.columns.get_loc
    o = float(df.iloc[t, j("open")])
    df.iloc[t, j("close")] = new_close
    df.iloc[t, j("high")] = max(float(df.iloc[t, j("high")]), new_close, o)
    df.iloc[t, j("low")] = min(float(df.iloc[t, j("low")]), new_close, o)
    return _with_df(bars, df)


def _matrix(bars, name, cfg):
    tpl = strategies.get(name)
    grid, shape = tpl.grid()
    R, P = engine.returns_matrix(bars, tpl.position_fn, grid, cfg.engine, return_positions=True)
    return R, P, grid, shape


def _fold_key(f):
    return (f.k, f.a, f.b, f.e, f.chosen_idx, tuple(sorted(f.params.items())), f.plateau_ok, f.value_train,
            f.n_train_returns)


def _stats(pf=1.3, sharpe=1.0, total_return=0.05, frac=0.6, n_folds=10):
    return {"pf": pf, "sharpe": sharpe, "total_return": total_return, "profitable_folds_frac": frac,
            "n_folds": n_folds}


def _const_positions(bars, params):
    return np.full(len(bars), float(params["s"]))


# Modulebene: Template mit Dauerposition +1 (s=1) bzw. -1 (s=-1) -> Wechsel an Fold-Grenzen erzwingbar
CONST = Template(name="const_test", axes={"s": (-1, 1)}, defaults={"s": 1}, positions=_const_positions)


def _trend_reversal_bars(n=N, turn=520, seed=7):
    """Kurs steigt bis Bar `turn`, faellt danach (mit Rauschen) - die Wahl kippt irgendwann auf short."""
    rng = np.random.default_rng(seed)
    drift = np.where(np.arange(n) < turn, 0.004, -0.004)
    lr = drift + rng.normal(0.0, 0.002, n)
    close = 100.0 * np.exp(np.cumsum(lr))
    open_ = np.r_[100.0, close[:-1]]
    df = pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * 1.001,
                       "low": np.minimum(open_, close) * 0.999, "close": close,
                       "volume": np.ones(n)}, index=pd.DatetimeIndex(_times(n), name="t"))
    return Bars(df, "REV", "4h", "synthetic")


# ---------------------------------------------------------------------------
# Datentypen
# ---------------------------------------------------------------------------
def test_dataclass_fields_as_contract():
    assert [f.name for f in dataclasses.fields(Fold)] == [
        "k", "a", "b", "e", "train_start_time", "train_end_time", "oos_start_time", "oos_end_time",
        "n_train_returns", "n_oos", "params", "chosen_idx", "plateau_ok", "value_train", "oos_return",
        "oos_log_return", "oos_pf", "oos_sharpe", "n_trades", "profitable"]
    assert [f.name for f in dataclasses.fields(WFResult)] == [
        "template", "objective", "D", "folds", "dropped_last", "oos_returns", "oos_positions", "oos_times",
        "stats", "value", "oos_days", "seconds"]


# ---------------------------------------------------------------------------
# fold_bounds
# ---------------------------------------------------------------------------
def test_fold_bounds_regular_grid_exact():
    folds, dropped = fold_bounds(_times(N), D0, TRAIN, STEP, 1.0 / 3.0, 4.0)
    assert not dropped
    assert folds == [(D0 + 60 * k - 360, D0 + 60 * k, D0 + 60 * (k + 1)) for k in range(9)]


def test_fold_bounds_no_overlap_no_gap_step_and_train_window():
    times = _times(N)
    folds, dropped = fold_bounds(times, D0, TRAIN, STEP, 1.0 / 3.0, 4.0)
    step, train = pd.Timedelta(days=STEP), pd.Timedelta(days=TRAIN)
    assert folds[0][1] == D0 and folds[-1][2] == N
    for k, (a, b, e) in enumerate(folds):
        assert b < e
        if k + 1 < len(folds):
            assert folds[k + 1][1] == e          # b_{k+1} = e_k: keine Luecke, keine Ueberlappung
            assert times[e] - times[b] == step   # Schrittlaenge
        assert times[a] >= times[b] - train and (a == 0 or times[a - 1] < times[b] - train)
        assert b - 1 - a >= 2
    oos = [t for a, b, e in folds for t in range(b, e)]
    assert oos == list(range(D0, N))             # jeder OOS-Bar genau einmal
    assert sum(e - b for _, b, e in folds) == N - D0


def test_fold_bounds_train_window_rolls():
    # Entwicklungsfenster laenger als train_days -> a_0 > 0, Fenster rollt mit
    folds, _ = fold_bounds(_times(N), 500, TRAIN, STEP, 1.0 / 3.0, 4.0)
    assert [a for a, _, _ in folds][:3] == [140, 200, 260]
    assert all(b - 1 - a == 359 for a, b, _ in folds)


def test_fold_bounds_with_time_gaps():
    # Luecke von 3 Tagen im Walk-forward-Bereich: Grenzen bleiben zeitbasiert und luecken-/ueberlappungsfrei
    t = _times(N + 18)
    times = t.delete(range(450, 468))   # 18 Bars = 3 Tage fehlen
    folds, _ = fold_bounds(times, D0, TRAIN, STEP, 1.0 / 3.0, 4.0)
    step = pd.Timedelta(days=STEP)
    for k, (a, b, e) in enumerate(folds):
        if e < len(times):
            assert times[e] >= times[b] + step and times[e - 1] < times[b] + step
        if k + 1 < len(folds):
            assert folds[k + 1][1] == e
    assert folds[1] == (D0 + 60 - 360, D0 + 60, D0 + 60 + 42)   # Fold 1 hat nur 42 Bars (Luecke)
    assert sum(e - b for _, b, e in folds) == folds[-1][2] - D0


@pytest.mark.parametrize("step,n_last,kept", [
    (10, 20, True),    # letzte Fold genau 1/3 Schritt (20 x 4h = 80 h = 10/3 Tage) -> behalten
    (10, 19, False),   # eine Bar weniger -> verwerfen
    (30, 60, True),    # SPEC-Standard 30 Tage: genau 10 Tage -> behalten
    (30, 59, False),
    (30, 180, True),   # volle letzte Fold
])
def test_fold_bounds_last_fold_one_third_rule(step, n_last, kept):
    per = step * 6
    n = D0 + 3 * per + n_last
    folds, dropped = fold_bounds(_times(n), D0, TRAIN, step, 1.0 / 3.0, 4.0)
    assert dropped == (not kept)
    assert len(folds) == (4 if kept else 3)
    assert folds[-1][2] == (n if kept else D0 + 3 * per)
    assert sum(e - b for _, b, e in folds) == folds[-1][2] - D0


def test_fold_bounds_last_fold_rule_uses_config_fraction():
    n = D0 + 60 + 30          # letzte Fold 30 Bars = 5 Tage = 1/2 Schritt
    assert fold_bounds(_times(n), D0, TRAIN, 10, 0.5, 4.0)[1] is False
    assert fold_bounds(_times(n - 1), D0, TRAIN, 10, 0.5, 4.0)[1] is True


def test_fold_bounds_insufficient_and_errors():
    times = _times(N)
    with pytest.raises(InsufficientData, match="^insufficient_data:"):
        fold_bounds(times, N, TRAIN, STEP, 1.0 / 3.0, 4.0)            # kein WF-Bar
    with pytest.raises(InsufficientData, match="keine Walk-forward-Fold"):
        fold_bounds(times[:D0 + 19], D0, TRAIN, STEP, 1.0 / 3.0, 4.0)  # einzige Fold zu kurz
    with pytest.raises(InsufficientData, match="Trainings-Returns"):
        fold_bounds(times, D0, 0.4, STEP, 1.0 / 3.0, 4.0)              # a = b - 2 -> 1 Return
    assert fold_bounds(times, D0, 0.5, STEP, 1.0 / 3.0, 4.0)[0][0] == (D0 - 3, D0, D0 + 60)  # 2 Returns ok
    with pytest.raises(DataError):
        fold_bounds(times, 1, TRAIN, STEP, 1.0 / 3.0, 4.0)             # 0 Trainings-Returns
    for bad in [dict(D=0), dict(step_days=0), dict(step_days=-1.0), dict(train_days=float("nan")),
                dict(last_min_frac=1.5), dict(last_min_frac=0), dict(bar_hours=True), dict(D=2.0)]:
        kw = dict(times=times, D=D0, train_days=TRAIN, step_days=STEP, last_min_frac=1.0 / 3.0, bar_hours=4.0)
        kw.update(bad)
        with pytest.raises(ValueError):
            fold_bounds(**kw)
    with pytest.raises(DataError):
        fold_bounds(times[::-1], D0, TRAIN, STEP, 1.0 / 3.0, 4.0)


# ---------------------------------------------------------------------------
# run_walkforward: Struktur, Kennzahlen, Determinismus
# ---------------------------------------------------------------------------
def test_run_walkforward_structure_and_stats():
    cfg = _cfg()
    full = _bars(seed=2)
    R, P, grid, shape = _matrix(full, "ema_cross", cfg)
    wf = run_walkforward(full, D0, "ema_cross", cfg)
    times = full.times
    assert wf.template == "ema_cross" and wf.objective == "pf" and wf.D == D0 and not wf.dropped_last
    assert [(f.a, f.b, f.e) for f in wf.folds] == fold_bounds(times, D0, TRAIN, STEP, 1.0 / 3.0, 4.0)[0]
    e_last = wf.folds[-1].e
    assert len(wf.oos_returns) == len(wf.oos_positions) == len(wf.oos_times) == e_last - D0 \
        == sum(f.n_oos for f in wf.folds)
    assert wf.oos_times.equals(times[D0:e_last])
    assert wf.oos_days == pytest.approx((times[e_last - 1] - times[D0] + pd.Timedelta(hours=4)) / pd.Timedelta(days=1))
    assert wf.oos_days == 90.0
    off = D0
    for k, f in enumerate(wf.folds):
        assert f.k == k
        assert (f.train_start_time, f.train_end_time, f.oos_start_time, f.oos_end_time) == \
            (times[f.a], times[f.b - 1], times[f.b], times[f.e - 1])
        assert f.n_train_returns == f.b - 1 - f.a and f.n_oos == f.e - f.b
        sw = sweep.sweep_matrix(R[:, f.a:f.b - 1], grid, shape, "pf", full.bars_per_year, cfg.engine, cfg.sweep)
        assert f.chosen_idx == sw.chosen_idx and f.params == sw.chosen_params == grid[f.chosen_idx]
        assert f.value_train == sw.value_at and f.plateau_ok == sw.plateau_ok
        fr = wf.oos_returns[f.b - off:f.e - off]
        assert f.oos_log_return == metrics.total_log_return(fr)
        assert f.oos_return == metrics.total_return(fr) == float(np.expm1(f.oos_log_return))
        assert f.oos_return == pytest.approx(math.expm1(f.oos_log_return), rel=1e-15)
        assert f.oos_pf == metrics.profit_factor(fr, cfg.engine.pf_cap)
        assert f.oos_sharpe == metrics.sharpe(fr, full.bars_per_year)
        assert f.profitable == (f.oos_log_return > 0)
    ref = metrics.perf_stats(wf.oos_returns, wf.oos_positions, full.bars_per_year, cfg.engine.pf_cap)
    for key, val in ref.items():
        assert wf.stats[key] == val
    assert set(wf.stats) == set(ref) | {"profitable_folds_frac", "n_folds"}
    assert wf.stats["n_folds"] == len(wf.folds)
    assert wf.stats["profitable_folds_frac"] == sum(f.profitable for f in wf.folds) / len(wf.folds)
    assert sum(f.n_trades for f in wf.folds) == wf.stats["n_trades"]   # keine Doppelzaehlung an Grenzen
    assert wf.value == metrics.metric(wf.oos_returns, "pf", full.bars_per_year, cfg.engine.pf_cap)
    assert wf.seconds >= 0.0


def test_oos_returns_are_unit_returns_of_composed_positions():
    cfg = _cfg()
    full = _bars(seed=3)
    R, P, grid, _ = _matrix(full, "rsi_revert", cfg)
    wf = run_walkforward(full, D0, "rsi_revert", cfg)
    pos_s = np.zeros(N)
    for f in wf.folds:
        pos_s[f.b - 1:f.e - 1] = P[f.chosen_idx, f.b - 1:f.e - 1]
    r_s = engine.unit_returns(full.close, pos_s, cfg.engine, "4h")
    e_last = wf.folds[-1].e
    assert np.array_equal(wf.oos_returns, r_s[D0 - 1:e_last - 1])
    assert np.array_equal(wf.oos_positions, pos_s[D0 - 1:e_last - 1])
    # Unterschied zur naiven Verkettung der Zeilen R[c_k, b_k-1:e_k-1] nur an den Fold-Anfaengen (Kosten)
    naive = np.concatenate([R[f.chosen_idx, f.b - 1:f.e - 1] for f in wf.folds])
    cost = cfg.engine.cost_per_side
    start_fold = {f.b - D0: f for f in wf.folds}     # Index in der OOS-Reihe -> Fold, die dort beginnt
    for i in range(len(naive)):
        t = D0 - 1 + i
        if i in start_fold:
            p = pos_s[t]
            own_prev = P[start_fold[i].chosen_idx, t - 1]   # was die Zeile selbst vorher hielt
            comp_prev = pos_s[t - 1]                         # was tatsaechlich gehalten wurde (0 vor Fold 0)
            diff = (abs(p - own_prev) - abs(p - comp_prev)) * cost
            assert wf.oos_returns[i] - naive[i] == pytest.approx(diff, abs=1e-15)
        else:
            assert wf.oos_returns[i] == naive[i]
    assert pos_s[D0 - 2] == 0.0                         # vor b_0 - 1 flat


def test_costs_at_fold_boundaries_explicit():
    cfg = _cfg()
    cfg.engine.funding_bp_8h = 1.0
    full = _trend_reversal_bars()
    wf = run_walkforward(full, D0, CONST, cfg)
    s = [f.params["s"] for f in wf.folds]
    assert s[0] == 1 and s[-1] == -1                  # die Wahl kippt von long auf short
    lr = engine.log_returns(full.close)
    cost, fund = cfg.engine.cost_per_side, cfg.engine.funding_per_bar("4h")
    # Einstieg an b_0 - 1 aus flat: genau 1 Seite Kosten
    assert wf.oos_returns[0] == pytest.approx(1.0 * lr[D0 - 1] - cost - fund, abs=1e-15)
    flips = 0
    for prev, f in zip(wf.folds, wf.folds[1:]):
        i = f.b - D0
        p_new, p_old = float(f.params["s"]), float(prev.params["s"])
        expect = p_new * lr[f.b - 1] - abs(p_new - p_old) * cost - p_new * fund
        assert wf.oos_returns[i] == pytest.approx(expect, abs=1e-15)
        flips += p_new != p_old
    assert flips >= 1                                 # mindestens ein Flip = 2 Seiten
    assert wf.stats["n_trades"] == 1 + flips
    assert sum(f.n_trades for f in wf.folds) == 1 + flips


def test_run_walkforward_deterministic_and_value_bitwise():
    cfg = _cfg()
    full = _bars(seed=4)
    for name in ("ema_cross", "tsmom"):
        R, P, _, _ = _matrix(full, name, cfg)
        w1 = run_walkforward(full, D0, name, cfg)
        w2 = run_walkforward(_bars(seed=4), D0, strategies.get(name), cfg)
        w3 = run_walkforward(full, D0, name, cfg, R=R, P=P)
        for w in (w2, w3):
            assert [_fold_key(f) for f in w.folds] == [_fold_key(f) for f in w1.folds]
            assert [dataclasses.astuple(f) for f in w.folds] == [dataclasses.astuple(f) for f in w1.folds]
            assert np.array_equal(w.oos_returns, w1.oos_returns)
            assert np.array_equal(w.oos_positions, w1.oos_positions)
            assert w.stats == w1.stats and w.value == w1.value and w.oos_days == w1.oos_days
        v = walkforward.walkforward_value(full, D0, name, cfg)
        assert v == w1.value                          # bitgleich
        assert walkforward.walkforward_value(full, D0, name, cfg, R=R, P=P) == w1.value


def test_returns_matrix_computed_once(monkeypatch):
    cfg = _cfg()
    full = _bars(seed=5)
    R, P, _, _ = _matrix(full, "donchian", cfg)
    calls = []
    orig = engine.returns_matrix

    def spy(*a, **kw):
        calls.append(kw.get("return_positions"))
        return orig(*a, **kw)

    monkeypatch.setattr(engine, "returns_matrix", spy)
    run_walkforward(full, D0, "donchian", cfg)
    assert calls == [True]                            # R und P einmal je Serie
    walkforward.walkforward_value(full, D0, "donchian", cfg)
    assert calls == [True, True]
    run_walkforward(full, D0, "donchian", cfg, R=R, P=P)
    assert len(calls) == 2                            # vorberechnet: keine Neuberechnung


def test_run_walkforward_input_errors():
    cfg = _cfg()
    full = _bars(seed=5)
    R, P, _, _ = _matrix(full, "tsmom", cfg)
    with pytest.raises(ValueError, match="nur gemeinsam"):
        run_walkforward(full, D0, "tsmom", cfg, R=R)
    with pytest.raises(ValueError, match="passen nicht"):
        run_walkforward(full, D0, "tsmom", cfg, R=R[:, :-1], P=P[:, :-1])
    with pytest.raises(ValueError):
        run_walkforward(full, D0, "gibt_es_nicht", cfg)
    with pytest.raises(InsufficientData):
        run_walkforward(full, N, "tsmom", cfg)


def test_objective_sharpe():
    cfg = _cfg("sharpe")
    full = _bars(seed=6)
    R, P, grid, shape = _matrix(full, "zscore_revert", cfg)
    wf = run_walkforward(full, D0, "zscore_revert", cfg)
    assert wf.objective == "sharpe"
    assert wf.value == metrics.metric(wf.oos_returns, "sharpe", full.bars_per_year) == wf.stats["sharpe"]
    f = wf.folds[2]
    sw = sweep.sweep_matrix(R[:, f.a:f.b - 1], grid, shape, "sharpe", full.bars_per_year, cfg.engine, cfg.sweep)
    assert f.chosen_idx == sw.chosen_idx and f.value_train == sw.value_at


def test_dropped_last_fold_not_in_oos():
    cfg = _cfg()
    full = _bars(n=D0 + 3 * 60 + 10, seed=8)      # letzte Fold 10 Bars < 20 -> verwerfen
    wf = run_walkforward(full, D0, "tsmom", cfg)
    assert wf.dropped_last and len(wf.folds) == 3
    assert len(wf.oos_returns) == 180 and wf.oos_times[-1] == full.times[D0 + 179]
    assert wf.oos_days == 30.0
    assert "verworfen" in walkforward.format_folds(wf)


# ---------------------------------------------------------------------------
# OOS-Trennung (SPEC §11): Wahl der Fold k haengt nur von Bars <= b_k - 1 ab
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", TEMPLATES)
def test_choice_of_fold_k_ignores_all_bars_from_b_k(name):
    cfg = _cfg()
    changed_later = 0
    for seed in (1, 2, 3):
        full = _bars(seed=seed, edge=0.5 if seed != 2 else None)
        R, _, _, _ = _matrix(full, name, cfg)
        wf = run_walkforward(full, D0, name, cfg)
        for f in wf.folds:
            mod = _replace_from(full, f.b, seed * 100 + f.k)
            assert (mod.close[f.b:] != full.close[f.b:]).all()           # wirklich alles ab b_k anders
            assert np.array_equal(mod.close[:f.b], full.close[:f.b])
            wf2 = run_walkforward(mod, D0, name, cfg)
            assert [(g.a, g.b, g.e) for g in wf2.folds] == [(g.a, g.b, g.e) for g in wf.folds]
            # Folds 0..k: identische Wahl (bitgleich), denn ihr Training endet bei b_j - 1 <= b_k - 1
            for j in range(f.k + 1):
                assert _fold_key(wf2.folds[j]) == _fold_key(wf.folds[j]), (name, seed, f.k, j)
            # Ursache: Trainings-Returns R[:, a_k : b_k - 1] bitgleich
            R2, _, _, _ = _matrix(mod, name, cfg)
            assert np.array_equal(R2[:, f.a:f.b - 1], R[:, f.a:f.b - 1])
            # OOS-Returns vor b_k - 1 unveraendert (r_s[t] kennt nur Bars <= t+1 <= b_k - 1)
            assert np.array_equal(wf2.oos_returns[:f.b - D0], wf.oos_returns[:f.b - D0])
            changed_later += any(_fold_key(g2) != _fold_key(g) for g2, g in zip(wf2.folds[f.k + 1:], wf.folds[f.k + 1:])) \
                or not np.array_equal(wf2.oos_returns, wf.oos_returns)
    assert changed_later > 0                          # die Veraenderung wirkt (Test nicht trivial)


@pytest.mark.parametrize("name", TEMPLATES)
def test_choice_reacts_to_bar_b_k_minus_1(name):
    """Gegenprobe: Bar b_k - 1 (Entscheidungsbar) geht in die Wahl ein - eine Aenderung dort kann sie kippen."""
    cfg = _cfg()
    reacted = 0
    for seed in (1, 3):
        full = _bars(seed=seed)
        _, P, _, _ = _matrix(full, name, cfg)
        wf = run_walkforward(full, D0, name, cfg)
        c = full.close
        for f in wf.folds:
            s = P[f.chosen_idx, f.b - 2] or 1.0        # Position der gewaehlten Zeile in r[b_k - 2]
            mod = _set_close(full, f.b - 1, float(c[f.b - 2] * np.exp(-0.5 * s)))   # Kurs gegen sie
            wf2 = run_walkforward(mod, D0, name, cfg)
            for j in range(f.k):                       # fruehere Folds sehen Bar b_k - 1 nicht
                assert _fold_key(wf2.folds[j]) == _fold_key(wf.folds[j])
            reacted += wf2.folds[f.k].chosen_idx != f.chosen_idx
    assert reacted >= 1, name


def test_leaky_window_would_be_detected():
    """Kontrolle der Testmethode: ein Fenster R[:, a:b] (inkl. r[b-1], kennt close[b]) reagiert auf Bar b_k."""
    cfg = _cfg()
    full = _bars(seed=1)
    R, P, grid, shape = _matrix(full, "ema_cross", cfg)
    wf = run_walkforward(full, D0, "ema_cross", cfg)
    leaks = 0
    for f in wf.folds:
        sw = sweep.sweep_matrix(R[:, f.a:f.b], grid, shape, "pf", full.bars_per_year, cfg.engine, cfg.sweep)
        s = P[sw.chosen_idx, f.b - 1] or 1.0
        mod = _set_close(full, f.b, float(full.close[f.b - 1] * np.exp(-0.5 * s)))
        R2, _, _, _ = _matrix(mod, "ema_cross", cfg)
        sw2 = sweep.sweep_matrix(R2[:, f.a:f.b], grid, shape, "pf", full.bars_per_year, cfg.engine, cfg.sweep)
        leaks += sw2.chosen_idx != sw.chosen_idx
        # das echte Walk-forward-Fenster ignoriert dieselbe Aenderung
        assert run_walkforward(mod, D0, "ema_cross", cfg).folds[f.k].chosen_idx == f.chosen_idx
    assert leaks >= 1


def test_gate4_permutation_keeps_fold0_choice():
    """Gate-4-Permutation ab D: Bars < D echt -> Wahl von Fold 0 identisch, spaetere Folds duerfen abweichen."""
    cfg = _cfg()
    full = _bars(seed=2)
    wf = run_walkforward(full, D0, "tsmom", cfg)
    for i in range(3):
        perm = permute.permute_bars(full, D0, permute.perm_seed(cfg.gates.seed4, i))
        w = run_walkforward(perm, D0, "tsmom", cfg)
        assert _fold_key(w.folds[0]) == _fold_key(wf.folds[0])
        assert walkforward.walkforward_value(perm, D0, "tsmom", cfg) == w.value


# ---------------------------------------------------------------------------
# Fold 0 vs. Gate 1/2 (Entwicklungsfenster)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["ema_cross", "donchian", "zscore_revert"])
def test_fold0_training_equals_dev_returns(name):
    cfg = _cfg()
    full = _bars(seed=9)
    sp = split.split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
    D = sp.dev_end
    assert D == D0
    dev = split.dev_bars(full, sp)
    Rf, Pf, grid, shape = _matrix(full, name, cfg)
    Rd, Pd, _, _ = _matrix(dev, name, cfg)
    wf = run_walkforward(full, D, name, cfg)
    f0 = wf.folds[0]
    assert f0.a == 0 and f0.b == D and f0.n_train_returns == D - 1
    assert np.array_equal(Rf[:, 0:D - 1], Rd[:, 0:D - 1])        # bitgleich
    assert np.array_equal(Pf[:, :D], Pd)
    # r_dev[D-1] (nur Gate 1/2) = reine Kosten eines Positionswechsels an Bar D-1 (lr = 0, kein Funding)
    turn = np.abs(Pd[:, D - 1] - Pd[:, D - 2])
    assert np.array_equal(Rd[:, D - 1], 0.0 - turn * cfg.engine.cost_per_side + 0.0)
    sw = sweep.sweep_matrix(Rd[:, 0:D - 1], grid, shape, "pf", dev.bars_per_year, cfg.engine, cfg.sweep)
    assert f0.chosen_idx == sw.chosen_idx and f0.value_train == sw.value_at


# ---------------------------------------------------------------------------
# Gate 3
# ---------------------------------------------------------------------------
def test_gate3_check_pass_and_reasons_order():
    g = GateConfig()
    assert gate3_check(_stats(), g) == (True, [])
    ok, reasons = gate3_check(_stats(pf=1.04, sharpe=0.31, total_return=-0.032, frac=0.41, n_folds=100), g)
    assert not ok
    assert reasons == ["WF-PF 1.04 < 1.10", "WF-Sharpe 0.31 < 0.50", "WF-Gesamtreturn -3.2 % <= 0",
                       "nur 41 % profitable Folds < 50 % (41 von 100)"]
    assert gate3_check(_stats(frac=5 / 12, n_folds=12), g)[1] == ["nur 42 % profitable Folds < 50 % (5 von 12)"]


def test_gate3_check_boundaries():
    g = GateConfig()
    # genau auf der Schwelle: bestanden (>=); Gesamtreturn muss echt > 0 sein
    assert gate3_check(_stats(pf=1.10, sharpe=0.5, frac=0.5, total_return=1e-12), g) == (True, [])
    assert gate3_check(_stats(total_return=0.0), g) == (False, ["WF-Gesamtreturn 0.0 % <= 0"])
    assert gate3_check(_stats(total_return=-0.0), g) == (False, ["WF-Gesamtreturn 0.0 % <= 0"])
    assert gate3_check(_stats(total_return=-1e-6), g)[1] == ["WF-Gesamtreturn -0.0001 % <= 0"]
    # knapp darunter: Zahlen runden nie auf denselben Text
    assert gate3_check(_stats(pf=1.0999), g)[1] == ["WF-PF 1.0999 < 1.1000"]
    assert gate3_check(_stats(sharpe=0.4999), g)[1] == ["WF-Sharpe 0.4999 < 0.5000"]
    assert gate3_check(_stats(frac=0.496, n_folds=250), g)[1] == ["nur 49.6 % profitable Folds < 50.0 % (124 von 250)"]
    # Schwellen aus der Config
    g2 = GateConfig(g3_min_pf=1.5, g3_min_sharpe=2.0, g3_min_profitable_folds=0.7)
    ok, reasons = gate3_check(_stats(pf=1.3, sharpe=1.0, frac=0.6), g2)
    assert not ok and reasons == ["WF-PF 1.30 < 1.50", "WF-Sharpe 1.00 < 2.00",
                                  "nur 60 % profitable Folds < 70 % (6 von 10)"]
    with pytest.raises(ValueError):
        gate3_check(_stats(pf=float("nan")), g)
    for r in reasons:
        assert r.isascii()


@pytest.mark.parametrize("edge,seed", [(1.0, 11), (None, 12)])
def test_gate3_end_to_end(edge, seed):
    cfg = _cfg()
    full = _bars(n=1500, seed=seed, edge=edge)
    sp = split.split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
    res = gate3(full, sp, "tsmom", cfg)
    wf = res.wf
    assert res.gate == 3 and res.name == "Walk-forward" and isinstance(wf, WFResult)
    assert res.chosen_params == wf.folds[-1].params
    assert res.sweep is not None and res.sweep.chosen_params == wf.folds[-1].params
    ok, reasons = gate3_check(wf.stats, cfg.gates)
    assert res.passed == ok and res.reason == "; ".join(reasons)
    for key in ("pf", "sharpe", "total_return", "total_log_return", "max_drawdown", "mean", "std", "n_trades",
                "n_bars", "profitable_folds_frac", "n_folds"):
        assert res.metrics[key] == wf.stats[key]
    assert res.metrics["value"] == wf.value and res.metrics["objective"] == "pf"
    assert res.metrics["oos_days"] == wf.oos_days
    assert (res.metrics["g3_min_pf"], res.metrics["g3_min_sharpe"], res.metrics["g3_min_profitable_folds"]) == \
        (1.10, 0.5, 0.5)
    assert res.p_value is None and res.perm_values is None and res.seconds >= 0.0
    ref = run_walkforward(full, sp.dev_end, "tsmom", cfg)
    assert np.array_equal(ref.oos_returns, wf.oos_returns) and ref.value == wf.value
    if edge is not None:
        assert res.passed, res.reason               # starker eingepflanzter Trend: Trendfolger besteht
    assert res.reason.isascii()


def test_gate3_rejects_foreign_split():
    cfg = _cfg()
    full = _bars(seed=1)
    other = _bars(n=N + 6, seed=1)
    sp = split.split_dev_wf(other, cfg.train_days, cfg.gates.wf_min_days)
    with pytest.raises(ValueError, match="Split"):
        gate3(full, sp, "tsmom", cfg)


# ---------------------------------------------------------------------------
# format_folds
# ---------------------------------------------------------------------------
def test_format_folds_ascii_table():
    cfg = _cfg()
    wf = run_walkforward(_bars(seed=3), D0, "ema_cross", cfg)
    text = walkforward.format_folds(wf)
    assert text.isascii()
    lines = text.splitlines()
    assert lines[0].split()[:4] == ["k", "OOS", "von", "OOS"] and "profitabel" in lines[0]
    assert len(lines) == 2 + len(wf.folds)
    f = wf.folds[4]
    row = lines[2 + 4]
    assert f.oos_start_time.strftime("%Y-%m-%d %H:%M") in row and f.oos_end_time.strftime("%Y-%m-%d %H:%M") in row
    assert ("fast=%d" % f.params["fast"]) in row and ("%+.2f %%" % (100 * f.oos_return)) in row
    assert ("%.2f" % f.oos_pf) in row and row.rstrip().endswith("ja" if f.profitable else "nein")
    short = walkforward.format_folds(wf, max_rows=4)
    assert len(short.splitlines()) == 2 + 4 + 1 and "(5 Folds ausgelassen)" in short
    with pytest.raises(ValueError):
        walkforward.format_folds(wf, max_rows=1)
