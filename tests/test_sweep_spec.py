"""Black-Box-Tests fuer sweep.py (SPEC §5; Vertrag Phase 3), nur aus der Spezifikation.

smooth_grid an Hand-Gittern mit von Hand gerechneten Werten, plateau_choice an
konstruierten Metrik-Gittern, sweep_matrix gegen metrics.metric_vector /
profit_factor, sweep() gegen engine.returns_matrix + sweep_matrix (start/end schneiden
nur den Bewertungsbereich).
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from strategy_desk import engine, metrics
from strategy_desk.config import EngineConfig, SweepConfig
from strategy_desk.data import Bars, DataError, make_synthetic

pytestmark = pytest.mark.filterwarnings("error")

RTOL = 1e-12
CFG = SweepConfig()  # min_frac_pf_gt_1 = 0.5, min_plateau_ratio = 0.6
SPIKE_TEXT = "einzelne glueckliche Spitze"
RESULT_KEYS = {"idx", "cell", "smoothed", "peak", "smoothed_at", "value_at", "ratio",
               "frac_pf_gt_1", "ok", "reasons", "base"}


def _sweep():
    return pytest.importorskip("strategy_desk.sweep")


def _strategies():
    return pytest.importorskip("strategy_desk.strategies")


def _bars(n=1500, seed=1, edge=0.5, tf="4h"):
    return Bars(make_synthetic(tf, n, seed, edge), "BTC", tf, "synthetic")


def ref_smooth(G):
    """Referenz: je Achse nacheinander 3-Nachbarn-Mittel mit Edge-Padding."""
    out = np.asarray(G, dtype=np.float64).copy()
    for ax in range(out.ndim):
        if out.shape[ax] == 1:
            continue
        x = np.moveaxis(out, ax, 0)
        p = np.concatenate([x[:1], x, x[-1:]], axis=0)
        s = (p[:-2] + p[1:-1] + p[2:]) / 3.0
        out = np.moveaxis(s, 0, ax).copy()
    return out


def _close(a, b):
    np.testing.assert_allclose(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64),
                               rtol=RTOL, atol=1e-14)


# ---------------------------------------------------------------------------
# smooth_grid
# ---------------------------------------------------------------------------
def test_smooth_1d_three_values_by_hand():
    sw = _sweep()
    a, b, c = 1.0, 2.0, 6.0
    # [a,b,c] -> [(2a+b)/3, (a+b+c)/3, (b+2c)/3] = [4/3, 3, 14/3]
    _close(sw.smooth_grid(np.array([a, b, c])), [(2 * a + b) / 3, (a + b + c) / 3, (b + 2 * c) / 3])
    _close(sw.smooth_grid(np.array([a, b, c])), [4 / 3, 3.0, 14 / 3])


def test_smooth_1d_longer_and_two_values():
    sw = _sweep()
    x = np.array([0.0, 3.0, 6.0, 0.0, 3.0])
    # i0: (0+0+3)/3=1 ; i1: (0+3+6)/3=3 ; i2: (3+6+0)/3=3 ; i3: (6+0+3)/3=3 ; i4: (0+3+3)/3=2
    _close(sw.smooth_grid(x), [1.0, 3.0, 3.0, 3.0, 2.0])
    # Laenge 2: [(2a+b)/3, (a+2b)/3]
    _close(sw.smooth_grid(np.array([3.0, 9.0])), [5.0, 7.0])


def test_smooth_2d_by_hand():
    sw = _sweep()
    G = np.array([[0.0, 3.0], [6.0, 9.0]])
    # Achse 0: Spalte [0,6] -> [2,4]; Spalte [3,9] -> [5,7]  => [[2,5],[4,7]]
    # Achse 1: [2,5] -> [3,4]; [4,7] -> [5,6]              => [[3,4],[5,6]]
    _close(sw.smooth_grid(G), [[3.0, 4.0], [5.0, 6.0]])


def test_smooth_2d_separable():
    sw = _sweep()
    u = np.array([1.0, 4.0, 2.0, 8.0])
    v = np.array([3.0, 0.0, 5.0])
    Su = np.array([(2 * 1 + 4) / 3, (1 + 4 + 2) / 3, (4 + 2 + 8) / 3, (2 + 2 * 8) / 3])
    Sv = np.array([(2 * 3 + 0) / 3, (3 + 0 + 5) / 3, (0 + 2 * 5) / 3])
    _close(sw.smooth_grid(np.outer(u, v)), np.outer(Su, Sv))
    _close(sw.smooth_grid(u), Su)
    _close(sw.smooth_grid(v), Sv)


def test_smooth_axis_length_one_unchanged():
    sw = _sweep()
    _close(sw.smooth_grid(np.array([5.0])), [5.0])
    _close(sw.smooth_grid(np.array([[1.0, 2.0, 6.0]])), [[4 / 3, 3.0, 14 / 3]])        # (1, 3)
    _close(sw.smooth_grid(np.array([[1.0], [2.0], [6.0]])), [[4 / 3], [3.0], [14 / 3]])  # (3, 1)
    _close(sw.smooth_grid(np.array([[7.5]])), [[7.5]])


def test_smooth_random_3d_matches_reference_and_keeps_input():
    sw = _sweep()
    rng = np.random.default_rng(3)
    for shape in [(4, 3, 5), (2, 1, 6), (1, 1, 1), (10,), (6, 5)]:
        G = rng.normal(1.0, 0.3, size=shape)
        G0 = G.copy()
        S = sw.smooth_grid(G)
        assert np.asarray(S).shape == shape
        _close(S, ref_smooth(G))
        assert np.array_equal(G, G0)  # Eingabe unveraendert


def test_smooth_constant_grid_stays_constant():
    sw = _sweep()
    _close(sw.smooth_grid(np.full((3, 4), 1.25)), np.full((3, 4), 1.25))


def test_smooth_nan_raises():
    sw = _sweep()
    with pytest.raises(ValueError):
        sw.smooth_grid(np.array([1.0, np.nan, 2.0]))
    with pytest.raises(ValueError):
        sw.smooth_grid(np.array([[1.0, 2.0], [3.0, np.nan]]))


# ---------------------------------------------------------------------------
# plateau_choice
# ---------------------------------------------------------------------------
def _check_common(res, metric_grid, objective):
    assert RESULT_KEYS <= set(res)
    sm = ref_smooth(metric_grid)
    _close(res["smoothed"], sm)
    idx = int(np.argmax(sm.ravel()))
    assert int(res["idx"]) == idx
    assert tuple(int(i) for i in res["cell"]) == tuple(int(i) for i in np.unravel_index(idx, sm.shape))
    assert res["peak"] == pytest.approx(float(np.max(metric_grid)), rel=RTOL)
    assert res["smoothed_at"] == pytest.approx(float(sm.ravel()[idx]), rel=RTOL)
    assert res["value_at"] == pytest.approx(float(np.asarray(metric_grid).ravel()[idx]), rel=RTOL)
    assert res["base"] == (1.0 if objective == "pf" else 0.0)
    assert isinstance(res["reasons"], list)
    for r in res["reasons"]:
        assert isinstance(r, str) and r.isascii()
    assert isinstance(res["ok"], (bool, np.bool_))


def test_plateau_broad_ok():
    sw = _sweep()
    mg = np.array([1.25, 1.30, 1.32, 1.35, 1.33, 1.31, 1.30, 1.28, 1.26, 1.25])
    pf = mg.copy()
    res = sw.plateau_choice(mg, pf, "pf", CFG)
    _check_common(res, mg, "pf")
    sm = ref_smooth(mg)
    idx = int(np.argmax(sm))
    exp_ratio = (sm[idx] - 1.0) / (1.35 - 1.0)
    assert res["ratio"] == pytest.approx(exp_ratio, rel=RTOL)
    assert res["ratio"] > 0.9
    assert res["frac_pf_gt_1"] == pytest.approx(1.0)
    assert bool(res["ok"]) is True
    assert not any(SPIKE_TEXT in r for r in res["reasons"])


def test_plateau_isolated_spike_rejected_and_tie_first_index():
    sw = _sweep()
    mg = np.array([1.0, 1.0, 1.0, 3.0, 1.0, 1.0, 1.0])
    pf = np.full(7, 1.5)
    res = sw.plateau_choice(mg, pf, "pf", CFG)
    _check_common(res, mg, "pf")
    # geglaettet: [1, 1, 5/3, 5/3, 5/3, 1, 1] -> Gleichstand -> erster Index 2 (nicht die Spitze 3)
    assert int(res["idx"]) == 2 and tuple(res["cell"]) == (2,)
    assert res["value_at"] == 1.0 and res["peak"] == 3.0
    assert res["smoothed_at"] == pytest.approx(5 / 3, rel=RTOL)
    assert res["ratio"] == pytest.approx((5 / 3 - 1) / (3 - 1), rel=RTOL)  # 1/3 < 0.6
    assert res["frac_pf_gt_1"] == pytest.approx(1.0)
    assert bool(res["ok"]) is False
    assert any(SPIKE_TEXT in r for r in res["reasons"])


def test_plateau_isolated_spike_2d():
    sw = _sweep()
    mg = np.full((5, 5), 1.0)
    mg[2, 3] = 4.0
    pf = np.full((5, 5), 1.05)
    res = sw.plateau_choice(mg, pf, "pf", CFG)
    _check_common(res, mg, "pf")
    # geglaettet: 4/3 in der 3x3-Nachbarschaft von (2, 3) (ganzzahlige Summen -> exakter
    # Gleichstand) -> erster Index in C-Order = (1, 2); ratio = (4/3 - 1) / (4 - 1) = 1/9
    assert tuple(int(i) for i in res["cell"]) == (1, 2) and int(res["idx"]) == 7
    assert res["ratio"] == pytest.approx(1 / 9, rel=1e-12)
    assert bool(res["ok"]) is False
    assert any(SPIKE_TEXT in r for r in res["reasons"])


def test_plateau_too_few_profitable_cells():
    sw = _sweep()
    mg = np.array([1.25, 1.3, 1.35, 1.3, 1.25, 1.2])         # breites Plateau (ratio ~ 0.9)
    pf = np.array([1.2, 1.0, 0.9, 1.1, 0.8, 1.0])            # PF > 1 strikt: 2 von 6
    res = sw.plateau_choice(mg, pf, "pf", CFG)
    _check_common(res, mg, "pf")
    assert res["frac_pf_gt_1"] == pytest.approx(2 / 6)
    assert res["ratio"] >= 0.6
    assert bool(res["ok"]) is False
    assert len(res["reasons"]) >= 1
    assert not any(SPIKE_TEXT in r for r in res["reasons"])


def test_plateau_frac_exactly_half_is_enough():
    sw = _sweep()
    mg = np.array([1.3, 1.3, 1.3, 1.3])
    pf = np.array([1.1, 1.0, 1.2, 0.5])                      # genau 50 % > 1
    res = sw.plateau_choice(mg, pf, "pf", CFG)
    assert res["frac_pf_gt_1"] == pytest.approx(0.5)
    assert bool(res["ok"]) is True


def test_plateau_frac_uses_pf_grid_not_metric_for_sharpe():
    sw = _sweep()
    mg = np.array([1.0, 1.1, 1.2, 1.1, 1.0])                 # Sharpe, breit
    pf = np.array([0.9, 0.95, 1.05, 0.99, 0.9])              # nur 1 von 5 mit PF > 1
    res = sw.plateau_choice(mg, pf, "sharpe", CFG)
    _check_common(res, mg, "sharpe")
    assert res["frac_pf_gt_1"] == pytest.approx(0.2)
    assert bool(res["ok"]) is False


def test_plateau_peak_not_above_base_ratio_none():
    sw = _sweep()
    for mg in (np.array([0.8, 0.9, 1.0, 0.95]), np.full(4, 1.0)):
        res = sw.plateau_choice(mg, np.full(4, 1.5), "pf", CFG)
        _check_common(res, mg, "pf")
        assert res["ratio"] is None
        assert bool(res["ok"]) is False
        assert len(res["reasons"]) >= 1
    # sharpe: alles <= 0
    mg = np.array([-0.5, -0.1, 0.0])
    res = sw.plateau_choice(mg, np.full(3, 1.5), "sharpe", CFG)
    assert res["ratio"] is None and bool(res["ok"]) is False


def test_plateau_sharpe_base_zero():
    sw = _sweep()
    mg = np.array([0.5, 1.0, 1.0, 1.0, 0.5])
    pf = np.full(5, 1.2)
    res = sw.plateau_choice(mg, pf, "sharpe", CFG)
    _check_common(res, mg, "sharpe")
    # geglaettet: [2/3, 2.5/3, 1, 2.5/3, 2/3] -> idx 2, smoothed 1.0, peak 1.0 -> ratio (1-0)/(1-0)
    assert int(res["idx"]) == 2
    assert res["base"] == 0.0
    assert res["ratio"] == pytest.approx(1.0, rel=RTOL)
    assert bool(res["ok"]) is True
    # dieselben Zahlen als PF: Spitze 1.0 <= Basis 1.0 -> ratio None
    res_pf = sw.plateau_choice(mg, pf, "pf", CFG)
    assert res_pf["base"] == 1.0 and res_pf["ratio"] is None and bool(res_pf["ok"]) is False


def test_plateau_sharpe_ratio_value():
    sw = _sweep()
    mg = np.array([0.0, 0.3, 3.0, 0.3, 0.0])
    res = sw.plateau_choice(mg, np.full(5, 1.2), "sharpe", CFG)
    # geglaettet: [0.1, 1.1, 1.2, 1.1, 0.1] -> idx 2, ratio 1.2 / 3.0 = 0.4
    assert int(res["idx"]) == 2
    assert res["ratio"] == pytest.approx(0.4, rel=1e-12)
    assert bool(res["ok"]) is False
    assert any(SPIKE_TEXT in r for r in res["reasons"])


def test_plateau_tie_first_flat_index_2d():
    sw = _sweep()
    mg = np.full((3, 4), 1.4)                                 # alles gleich -> erster Index 0
    res = sw.plateau_choice(mg, np.full((3, 4), 1.4), "pf", CFG)
    assert int(res["idx"]) == 0 and tuple(res["cell"]) == (0, 0)
    assert bool(res["ok"]) is True
    assert res["ratio"] == pytest.approx(1.0, rel=RTOL)


def test_plateau_cfg_thresholds_are_used():
    sw = _sweep()
    mg = np.array([1.0, 1.0, 1.0, 3.0, 1.0, 1.0, 1.0])       # ratio 1/3
    pf = np.full(7, 1.5)
    assert bool(sw.plateau_choice(mg, pf, "pf", SweepConfig(min_plateau_ratio=0.3))["ok"]) is True
    assert bool(sw.plateau_choice(mg, pf, "pf", SweepConfig(min_plateau_ratio=0.34))["ok"]) is False
    pf2 = np.array([1.5, 1.5, 1.5, 0.5, 0.5, 0.5, 0.5])       # 3/7
    mg2 = np.full(7, 1.3)
    assert bool(sw.plateau_choice(mg2, pf2, "pf", SweepConfig(min_frac_pf_gt_1=0.4))["ok"]) is True
    assert bool(sw.plateau_choice(mg2, pf2, "pf", SweepConfig())["ok"]) is False


# ---------------------------------------------------------------------------
# sweep_matrix
# ---------------------------------------------------------------------------
def _hand_R(K=6, m=80, seed=5):
    rng = np.random.default_rng(seed)
    R = rng.normal(0.0002, 0.01, size=(K, m))
    R[1] = np.abs(R[1])           # keine Verluste -> PF gedeckelt
    R[4, :] = 0.0                 # keine Aktivitaet
    return R


@pytest.mark.parametrize("objective", ["pf", "sharpe"])
def test_sweep_matrix_matches_metrics(objective):
    sw = _sweep()
    grid, shape = engine.param_grid({"a": (1, 2), "b": (10, 20, 30)})
    R = _hand_R()
    ecfg = EngineConfig(pf_cap=5.0, objective="pf")
    bpy = 2190.0
    res = sw.sweep_matrix(R, grid, shape, objective, bpy, ecfg, CFG, template_name="hand")
    exp_metric = metrics.metric_vector(R, objective, bpy, 5.0)
    exp_pf = metrics.profit_factor(R, 5.0)
    assert res.template == "hand"
    assert res.objective == objective
    assert list(res.grid) == grid and tuple(res.shape) == shape
    _close(res.metric, exp_metric)
    _close(res.metric_grid, exp_metric.reshape(shape))
    _close(res.pf_grid, exp_pf.reshape(shape))
    assert np.asarray(res.pf_grid)[0, 1] == 5.0  # Zeile 1 ohne Verluste -> Deckel 5.0
    sm = ref_smooth(exp_metric.reshape(shape))
    _close(res.smoothed, sm)
    idx = int(np.argmax(sm.ravel()))
    assert int(res.chosen_idx) == idx
    assert res.chosen_params == grid[idx]
    # identisch zu plateau_choice
    pc = sw.plateau_choice(exp_metric.reshape(shape), exp_pf.reshape(shape), objective, CFG)
    assert int(pc["idx"]) == idx
    assert res.value_at == pytest.approx(pc["value_at"], rel=RTOL)
    assert res.smoothed_at == pytest.approx(pc["smoothed_at"], rel=RTOL)
    assert res.peak == pytest.approx(pc["peak"], rel=RTOL)
    assert (res.ratio is None) == (pc["ratio"] is None)
    if res.ratio is not None:
        assert res.ratio == pytest.approx(pc["ratio"], rel=RTOL)
    assert res.frac_pf_gt_1 == pytest.approx(pc["frac_pf_gt_1"])
    assert bool(res.plateau_ok) == bool(pc["ok"])
    assert list(res.reasons) == list(pc["reasons"])


def test_sweep_matrix_known_choice():
    """Konstruierte Zeilen: Zeile k hat Gewinne g_k und Verluste 1 -> PF = g_k (bekannt)."""
    sw = _sweep()
    grid, shape = engine.param_grid({"x": (1, 2, 3, 4, 5)})
    pfs = [1.1, 1.5, 1.6, 1.5, 0.9]
    m = 10
    R = np.zeros((5, m))
    for k, g in enumerate(pfs):
        R[k, 0] = g * 0.01
        R[k, 1] = -0.01
    res = sw.sweep_matrix(R, grid, shape, "pf", 2190.0, EngineConfig(), CFG)
    _close(res.metric, pfs)
    # geglaettet: [(2*1.1+1.5)/3, (1.1+1.5+1.6)/3, (1.5+1.6+1.5)/3, (1.6+1.5+0.9)/3, (1.5+2*0.9)/3]
    assert int(res.chosen_idx) == 2 and res.chosen_params == {"x": 3}
    assert res.frac_pf_gt_1 == pytest.approx(0.8)
    assert res.peak == pytest.approx(1.6)
    assert res.ratio == pytest.approx(((1.5 + 1.6 + 1.5) / 3 - 1) / 0.6, rel=1e-9)
    assert bool(res.plateau_ok) is True


# ---------------------------------------------------------------------------
# sweep() auf synthetischen Daten mit echten Templates
# ---------------------------------------------------------------------------
def _same_result(a, b, exact=True):
    cmp = (lambda x, y: np.testing.assert_array_equal(np.asarray(x), np.asarray(y))) if exact else _close
    cmp(a.metric, b.metric)
    cmp(a.metric_grid, b.metric_grid)
    cmp(a.pf_grid, b.pf_grid)
    cmp(a.smoothed, b.smoothed)
    assert int(a.chosen_idx) == int(b.chosen_idx)
    assert a.chosen_params == b.chosen_params
    assert list(a.grid) == list(b.grid) and tuple(a.shape) == tuple(b.shape)
    assert bool(a.plateau_ok) == bool(b.plateau_ok)
    assert list(a.reasons) == list(b.reasons)
    for f in ("value_at", "smoothed_at", "peak", "frac_pf_gt_1"):
        if exact:
            assert getattr(a, f) == getattr(b, f), f
        else:
            assert getattr(a, f) == pytest.approx(getattr(b, f), rel=RTOL), f
    assert (a.ratio is None) == (b.ratio is None)
    if a.ratio is not None:
        assert a.ratio == pytest.approx(b.ratio, rel=0 if exact else RTOL)


@pytest.mark.parametrize("name", ["tsmom", "donchian"])
def test_sweep_deterministic(name):
    sw = _sweep()
    t = _strategies().get(name)
    df = make_synthetic("4h", 1500, 11, 0.5)
    ecfg = EngineConfig()
    r1 = sw.sweep(Bars(df.copy(), "BTC", "4h", "synthetic"), t, ecfg, CFG)
    r2 = sw.sweep(Bars(df.copy(), "BTC", "4h", "synthetic"), t, ecfg, CFG)
    b = Bars(df.copy(), "BTC", "4h", "synthetic")
    r3 = sw.sweep(b, t, ecfg, CFG)
    r4 = sw.sweep(b, name, ecfg, CFG)  # Template per Name, Cache schon warm
    for r in (r2, r3, r4):
        _same_result(r1, r)
    assert r1.template == name
    assert r1.objective == "pf"
    g, s = t.grid()
    assert list(r1.grid) == g and tuple(r1.shape) == tuple(s)
    assert r1.chosen_params == g[int(r1.chosen_idx)]


@pytest.mark.parametrize("name,start,end", [("tsmom", 0, None), ("tsmom", 300, 1200),
                                            ("donchian", 500, None), ("tsmom", 0, 700),
                                            ("donchian", 1000, 1500)])
def test_sweep_equals_sweep_matrix_on_sliced_full_R(name, start, end):
    sw = _sweep()
    t = _strategies().get(name)
    bars = _bars(seed=21)
    ecfg = EngineConfig(pf_cap=20.0)
    grid, shape = t.grid()
    R = engine.returns_matrix(_bars(seed=21), t.position_fn, grid, ecfg)  # volle Serie
    exp = sw.sweep_matrix(R[:, start:end], grid, shape, "pf", bars.bars_per_year, ecfg, CFG,
                          template_name=name)
    res = sw.sweep(bars, t, ecfg, CFG, start=start, end=end)
    _same_result(res, exp, exact=False)
    assert res.start == start
    assert res.end == end or (end is None and res.end in (None, len(bars)))
    # direkt gegen metrics
    _close(res.metric, metrics.metric_vector(R[:, start:end], "pf", bars.bars_per_year, 20.0))


def test_sweep_window_changes_values_and_uses_full_history():
    """Anderes Fenster -> andere Werte; das Fenster wird auf der VOLLEN Serie bewertet
    (Positionen mit Vorlauf), nicht auf einer neu gestarteten Teilserie."""
    sw = _sweep()
    t = _strategies().get("tsmom")
    df = make_synthetic("4h", 1500, 21, 0.5)
    bars = Bars(df, "BTC", "4h", "synthetic")
    ecfg = EngineConfig()
    a = sw.sweep(bars, t, ecfg, CFG, start=0, end=750)
    b = sw.sweep(bars, t, ecfg, CFG, start=750, end=None)
    assert not np.allclose(np.asarray(a.metric), np.asarray(b.metric))
    # Teilserie ab 750 neu gestartet waere anders (Warm-up -> Position 0 am Anfang)
    sub = Bars(df.iloc[750:].copy(), "BTC", "4h", "synthetic")
    c = sw.sweep(sub, t, ecfg, CFG)
    assert not np.allclose(np.asarray(b.metric), np.asarray(c.metric))


def test_sweep_objective_default_from_engine_cfg():
    sw = _sweep()
    t = _strategies().get("tsmom")
    bars = _bars(seed=4)
    r_cfg = sw.sweep(bars, t, EngineConfig(objective="sharpe"), CFG)
    r_arg = sw.sweep(bars, t, EngineConfig(objective="pf"), CFG, objective="sharpe")
    assert r_cfg.objective == "sharpe" and r_arg.objective == "sharpe"
    _same_result(r_cfg, r_arg, exact=False)
    R = engine.returns_matrix(bars, t.position_fn, t.grid()[0], EngineConfig())
    _close(r_cfg.metric, metrics.metric_vector(R, "sharpe", bars.bars_per_year, 20.0))
    # pf_grid ist immer PF
    _close(np.asarray(r_cfg.pf_grid).ravel(), metrics.profit_factor(R, 20.0))


def test_sweep_too_few_bars_raises_data_error():
    sw = _sweep()
    t = _strategies().get("tsmom")
    bars = _bars(n=600, seed=6)
    with pytest.raises(DataError):
        sw.sweep(bars, t, EngineConfig(), CFG, start=100, end=101)
    with pytest.raises(DataError):
        sw.sweep(bars, t, EngineConfig(), CFG, start=599)
    with pytest.raises(DataError):
        sw.sweep(bars, t, EngineConfig(), CFG, start=300, end=300)
    # genau 2 Bars sind erlaubt
    res = sw.sweep(bars, t, EngineConfig(), CFG, start=100, end=102)
    assert np.asarray(res.metric).shape == (len(t.grid()[0]),)


def test_format_sweep_ascii_smoke():
    sw = _sweep()
    t = _strategies().get("rsi_revert")  # 2 Achsen -> Matrix
    res = sw.sweep(_bars(n=1000, seed=8), t, EngineConfig(), CFG)
    txt = sw.format_sweep(res)
    assert isinstance(txt, str) and txt.isascii() and txt.strip()
    assert "[" in txt and "]" in txt and "*" in txt
    res1 = sw.sweep(_bars(n=1000, seed=8), "tsmom", EngineConfig(), CFG)  # 1 Achse
    txt1 = sw.format_sweep(res1)
    assert isinstance(txt1, str) and txt1.isascii()
