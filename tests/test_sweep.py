"""Tests fuer sweep.py (SPEC §5): Glaettung, Plateau-Wahl, sweep_matrix, sweep, Ausgabe."""
from __future__ import annotations

import numpy as np
import pytest

from strategy_desk import engine, metrics
from strategy_desk.config import EngineConfig, SweepConfig
from strategy_desk.data import Bars, make_synthetic
from strategy_desk.net import DataError
from strategy_desk.sweep import (
    SweepResult,
    format_sweep,
    plateau_choice,
    smooth_grid,
    sweep,
    sweep_matrix,
)

BPY_4H = 2190.0


# ---------------------------------------------------------------------------
# Hilfen
# ---------------------------------------------------------------------------
class MiniTemplate:
    """Mini-Template nur fuer die Tests: Vorzeichen des n-Bar-Returns mal side."""

    name = "mini_mom"

    def __init__(self, axes=None):
        self.axes = axes or {"n": (5, 10, 20, 40), "side": (1, -1)}

    def grid(self):
        return engine.param_grid(self.axes)

    def position_fn(self, bars, params):
        c = bars.close
        n = int(params["n"])
        out = np.zeros(len(c), dtype=np.float64)
        if n < len(c):
            out[n:] = np.sign(c[n:] - c[:-n])
        return out * float(params.get("side", 1)) + 0.0


def _bars(n=1500, seed=3, edge=0.5):
    return Bars(make_synthetic("4h", n, seed, edge), "SYN", "4h", "synthetic")


def _table(txt):
    """Tabellenzeilen der Ausgabe (eingerueckt, ohne Gruende-Liste)."""
    return [l for l in txt.splitlines() if l.startswith("  ") and not l.startswith("  - ")]


def _ref_smooth(G):
    """Referenz mit Python-Schleifen (gleiche Rechenreihenfolge wie die Vorgabe)."""
    x = np.array(G, dtype=np.float64)
    for ax in range(x.ndim):
        n = x.shape[ax]
        if n == 1:
            continue
        y = np.empty_like(x)
        for i in range(n):
            lo, hi = max(i - 1, 0), min(i + 1, n - 1)
            a = np.take(x, lo, axis=ax)
            b = np.take(x, i, axis=ax)
            c = np.take(x, hi, axis=ax)
            idx = [slice(None)] * x.ndim
            idx[ax] = i
            y[tuple(idx)] = (a + b + c) / 3.0
        x = y
    return x


CFG = SweepConfig()


# ---------------------------------------------------------------------------
# smooth_grid
# ---------------------------------------------------------------------------
def test_smooth_1d_hand():
    np.testing.assert_array_equal(smooth_grid([0.0, 3.0, 6.0]), [1.0, 3.0, 5.0])
    np.testing.assert_array_equal(smooth_grid([1.0, 4.0]), [2.0, 3.0])  # Rand: Edge-Padding
    np.testing.assert_array_equal(smooth_grid([7.5]), [7.5])             # Laenge 1 unveraendert


def test_smooth_2d_hand():
    G = np.zeros((3, 3))
    G[1, 1] = 9.0
    np.testing.assert_array_equal(smooth_grid(G), np.ones((3, 3)))
    G2 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    exp = np.array([[7.0, 9.0, 11.0], [10.0, 12.0, 14.0]]) / 3.0
    np.testing.assert_allclose(smooth_grid(G2), exp, rtol=0, atol=1e-12)


def test_smooth_length_one_axes():
    G = np.array([[0.0, 3.0, 6.0]])                     # Achse 0 hat Laenge 1
    np.testing.assert_array_equal(smooth_grid(G), [[1.0, 3.0, 5.0]])
    np.testing.assert_array_equal(smooth_grid(G.T), [[1.0], [3.0], [5.0]])
    np.testing.assert_array_equal(smooth_grid([[2.5]]), [[2.5]])
    np.testing.assert_array_equal(smooth_grid(np.float64(4.0)), 4.0)  # keine Achsen


def test_smooth_matches_reference_and_is_deterministic():
    rng = np.random.default_rng(11)
    for shape in [(7,), (4, 5), (3, 1, 4), (2, 3, 2, 5), (1, 6)]:
        G = rng.normal(size=shape)
        before = G.copy()
        s = smooth_grid(G)
        np.testing.assert_array_equal(s, _ref_smooth(G))
        np.testing.assert_array_equal(s, smooth_grid(G))
        np.testing.assert_array_equal(G, before)          # Eingabe unveraendert
        assert s.shape == G.shape and s.dtype == np.float64


def test_smooth_errors():
    with pytest.raises(ValueError, match="NaN"):
        smooth_grid([1.0, np.nan, 2.0])
    with pytest.raises(ValueError, match="NaN"):
        smooth_grid([[1.0, np.inf]])
    with pytest.raises(ValueError, match="leer"):
        smooth_grid(np.zeros((0, 3)))
    with pytest.raises(ValueError):
        smooth_grid(["a", "b"])


# ---------------------------------------------------------------------------
# plateau_choice
# ---------------------------------------------------------------------------
def test_plateau_broad_ok():
    mg = np.array([1.2, 1.3, 1.35, 1.3, 1.2])
    pc = plateau_choice(mg, mg, "pf", CFG)
    assert set(pc) == {"idx", "cell", "smoothed", "peak", "smoothed_at", "value_at", "ratio",
                       "frac_pf_gt_1", "ok", "reasons", "base"}
    assert pc["idx"] == 2 and pc["cell"] == (2,)
    assert pc["base"] == 1.0 and pc["peak"] == 1.35 and pc["value_at"] == 1.35
    assert pc["smoothed_at"] == pytest.approx((1.3 + 1.35 + 1.3) / 3)
    assert pc["ratio"] == (pc["smoothed_at"] - 1.0) / (1.35 - 1.0)
    assert pc["ratio"] > 0.9
    assert pc["frac_pf_gt_1"] == 1.0
    assert pc["ok"] is True and pc["reasons"] == []
    np.testing.assert_array_equal(pc["smoothed"], smooth_grid(mg))
    assert isinstance(pc["idx"], int) and all(isinstance(c, int) for c in pc["cell"])


def test_plateau_single_spike_rejected():
    mg = np.array([1.05, 1.1, 3.0, 1.0, 1.05])
    pf = np.full(5, 1.1)
    pc = plateau_choice(mg, pf, "pf", CFG)
    assert pc["idx"] == 1                 # Plateau-Mitte, nicht die Spitze (Index 2)
    assert pc["value_at"] == 1.1 and pc["peak"] == 3.0
    assert pc["ratio"] == pytest.approx(((1.05 + 1.1 + 3.0) / 3 - 1.0) / 2.0)
    assert pc["ok"] is False
    assert pc["reasons"] == ["einzelne glueckliche Spitze (Plateau-Quote 0.36 < 0.60)"]


def test_plateau_too_few_profitable_cells():
    mg = np.array([1.2, 1.3, 1.35, 1.3, 1.2])
    pf = np.array([0.9, 1.0, 1.35, 1.3, 0.8])  # PF == 1 zaehlt nicht
    pc = plateau_choice(mg, pf, "pf", CFG)
    assert pc["frac_pf_gt_1"] == 0.4
    assert pc["ratio"] >= 0.6 and pc["ok"] is False
    assert pc["reasons"] == ["zu wenige profitable Zellen (40 % < 50 % mit PF > 1)"]


def test_plateau_frac_boundary_and_precise_text():
    mg = np.array([[1.3, 1.3], [1.3, 1.3]])
    pf = np.array([[1.1, 0.9], [1.2, 1.0]])
    pc = plateau_choice(mg, pf, "pf", CFG)
    assert pc["frac_pf_gt_1"] == 0.5 and pc["ok"] is True   # >= 50 % reicht
    pf2 = np.where(np.arange(250) < 124, 1.1, 0.9)          # 49.6 %
    pc2 = plateau_choice(np.full(250, 1.3), pf2, "pf", CFG)
    assert pc2["ok"] is False
    assert pc2["reasons"] == ["zu wenige profitable Zellen (49.6 % < 50.0 % mit PF > 1)"]


def test_plateau_peak_not_above_base():
    for mg in (np.array([0.8, 0.9, 0.95]), np.array([1.0, 1.0, 0.7])):
        pc = plateau_choice(mg, mg, "pf", CFG)
        assert pc["ratio"] is None and pc["ok"] is False
        assert pc["reasons"][0].startswith("kein positiver Wert im Gitter (Spitze ")
        assert "<= Basis 1.00)" in pc["reasons"][0]
        assert len(pc["reasons"]) == 2  # dazu: zu wenige PF > 1
    pc = plateau_choice([-0.5, -0.1], [1.2, 1.2], "sharpe", CFG)
    assert pc["ratio"] is None and pc["base"] == 0.0
    assert pc["reasons"] == ["kein positiver Wert im Gitter (Spitze -0.10 <= Basis 0.00)"]


def test_plateau_sharpe_base_zero_and_frac_from_pf():
    mg = np.array([0.5, 1.0, 0.8])      # mit Basis 1 gaebe es keinen positiven Wert
    pf = np.array([1.05, 1.1, 1.02])
    pc = plateau_choice(mg, pf, "sharpe", CFG)
    assert pc["base"] == 0.0
    assert pc["idx"] == 2               # geglaettet: (0.8 + 0.8 + 1.0) / 3 ist am groessten
    assert pc["ratio"] == pc["smoothed_at"] / 1.0
    assert pc["ok"] is True
    pc2 = plateau_choice(np.array([2.0, 2.1, 2.0]), np.array([0.9, 0.95, 1.0]), "sharpe", CFG)
    assert pc2["frac_pf_gt_1"] == 0.0 and pc2["ok"] is False   # Anteil immer aus dem PF-Gitter


def test_plateau_tie_first_index():
    pc = plateau_choice(np.full((3, 4), 1.2), np.full((3, 4), 1.2), "pf", CFG)
    assert pc["idx"] == 0 and pc["cell"] == (0, 0)
    pc = plateau_choice([1.0, 2.0, 2.0, 1.0], [1.5] * 4, "pf", CFG)
    assert pc["smoothed"][1] == pc["smoothed"][2]
    assert pc["idx"] == 1
    pc = plateau_choice([[1.0, 2.0, 2.0, 1.0]] * 2, [[1.5] * 4] * 2, "pf", CFG)
    assert pc["cell"] == (0, 1) and pc["idx"] == 1


def test_plateau_custom_thresholds_and_errors():
    mg = np.array([1.05, 1.1, 3.0, 1.0, 1.05])
    pf = np.full(5, 1.1)
    assert plateau_choice(mg, pf, "pf", SweepConfig(min_plateau_ratio=0.3))["ok"] is True
    assert plateau_choice(mg, pf, "pf", SweepConfig(min_frac_pf_gt_1=1.01, min_plateau_ratio=0.3))["ok"] is False
    with pytest.raises(ValueError, match="Formen"):
        plateau_choice([1.0, 2.0], [1.0, 2.0, 3.0], "pf", CFG)
    with pytest.raises(ValueError, match="Optimierungsziel"):
        plateau_choice([1.0, 2.0], [1.0, 2.0], "calmar", CFG)
    with pytest.raises(ValueError):
        plateau_choice([1.0, np.nan], [1.0, 2.0], "pf", CFG)
    with pytest.raises(ValueError):
        plateau_choice([1.0, 2.0], [1.0, np.nan], "pf", CFG)


def test_plateau_reasons_ascii():
    pc = plateau_choice([0.5, 0.6], [0.5, 0.6], "pf", CFG)
    for r in pc["reasons"]:
        r.encode("ascii")


# ---------------------------------------------------------------------------
# sweep_matrix
# ---------------------------------------------------------------------------
def _hand_R():
    # PF je Zeile: 2.0, 0.5, 3.0, 1.5 ; Gitter a x b = 2 x 2
    return np.array([
        [0.02, -0.01, 0.0],
        [0.01, -0.02, 0.0],
        [0.03, -0.01, 0.0],
        [0.03, -0.02, 0.0],
    ])


def test_sweep_matrix_hand_built():
    grid, shape = engine.param_grid({"a": (1, 2), "b": (10, 20)})
    R = _hand_R()
    before = R.copy()
    res = sweep_matrix(R, grid, shape, "pf", BPY_4H, EngineConfig(), CFG, "hand")
    assert isinstance(res, SweepResult)
    np.testing.assert_array_equal(R, before)
    assert res.template == "hand" and res.objective == "pf" and res.shape == (2, 2)
    np.testing.assert_allclose(res.metric, [2.0, 0.5, 3.0, 1.5], rtol=1e-12)
    np.testing.assert_array_equal(res.metric_grid, res.metric.reshape(2, 2))
    np.testing.assert_array_equal(res.pf_grid, res.metric_grid)
    np.testing.assert_array_equal(res.smoothed, smooth_grid(res.metric_grid))
    pc = plateau_choice(res.metric_grid, res.pf_grid, "pf", CFG)
    assert res.chosen_idx == pc["idx"] and res.chosen_params == grid[pc["idx"]]
    assert res.chosen_cell == pc["cell"]
    assert res.peak == pytest.approx(3.0) and res.peak_idx == 2
    assert res.value_at == pc["value_at"] and res.smoothed_at == pc["smoothed_at"]
    assert res.ratio == pc["ratio"] and res.plateau_ok == pc["ok"] and res.reasons == pc["reasons"]
    assert res.frac_pf_gt_1 == 0.75
    assert (res.n_bars, res.start, res.end) == (3, 0, 3)
    assert res.chosen_params is not grid[res.chosen_idx]


def test_sweep_matrix_sharpe_and_determinism():
    grid, shape = engine.param_grid({"a": (1, 2, 3), "b": (0.5, 1.0)})
    R = np.random.default_rng(5).normal(0.0003, 0.01, size=(6, 400))
    cfg = EngineConfig(pf_cap=5.0)
    res = sweep_matrix(R, grid, shape, "sharpe", BPY_4H, cfg, CFG, start=100)
    np.testing.assert_array_equal(res.metric, metrics.metric_vector(R, "sharpe", BPY_4H, 5.0))
    np.testing.assert_array_equal(res.pf_grid.ravel(), metrics.profit_factor(R, 5.0))
    assert (res.start, res.end, res.n_bars) == (100, 500, 400)
    res2 = sweep_matrix(R.copy(order="F"), grid, shape, "sharpe", BPY_4H, cfg, CFG, start=100)
    for name in ("metric", "metric_grid", "pf_grid", "smoothed"):
        np.testing.assert_array_equal(getattr(res, name), getattr(res2, name))
    assert res.chosen_idx == res2.chosen_idx and res.ratio == res2.ratio


def test_sweep_matrix_errors():
    grid, shape = engine.param_grid({"a": (1, 2), "b": (10, 20)})
    R = _hand_R()
    ec = EngineConfig()
    with pytest.raises(ValueError, match="C-Order"):
        sweep_matrix(R, [grid[1], grid[0], grid[2], grid[3]], shape, "pf", BPY_4H, ec, CFG)
    with pytest.raises(ValueError):
        sweep_matrix(R, grid, (4,), "pf", BPY_4H, ec, CFG)
    with pytest.raises(ValueError):
        sweep_matrix(R[:3], grid, shape, "pf", BPY_4H, ec, CFG)
    with pytest.raises(ValueError):
        sweep_matrix(R[0], grid, shape, "pf", BPY_4H, ec, CFG)
    with pytest.raises(ValueError, match="Optimierungsziel"):
        sweep_matrix(R, grid, shape, "calmar", BPY_4H, ec, CFG)
    with pytest.raises(ValueError):
        sweep_matrix(R, grid, shape, "pf", BPY_4H, ec, CFG, start=0, end=5)
    with pytest.raises(DataError):
        sweep_matrix(R[:, :1], grid, shape, "pf", BPY_4H, ec, CFG)
    bad = R.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        sweep_matrix(bad, grid, shape, "pf", BPY_4H, ec, CFG)


def test_sweep_matrix_no_axes():
    grid, shape = engine.param_grid({})
    res = sweep_matrix(_hand_R()[:1], grid, shape, "pf", BPY_4H, EngineConfig(), CFG)
    assert res.shape == () and res.chosen_idx == 0 and res.chosen_params == {}
    assert res.ratio == pytest.approx(1.0) and res.plateau_ok is True


# ---------------------------------------------------------------------------
# sweep (Mini-Template auf synthetischen Daten)
# ---------------------------------------------------------------------------
def test_sweep_deterministic_and_equals_matrix_path():
    tpl = MiniTemplate()
    ec = EngineConfig()
    res = sweep(_bars(), tpl, ec, CFG)
    res2 = sweep(_bars(), tpl, ec, CFG)
    np.testing.assert_array_equal(res.metric, res2.metric)
    assert res.chosen_idx == res2.chosen_idx and res.reasons == res2.reasons
    assert res.template == "mini_mom" and res.shape == (4, 2) and res.objective == "pf"
    assert (res.start, res.end, res.n_bars) == (0, 1500, 1500)
    bars = _bars()
    grid, shape = tpl.grid()
    R = engine.returns_matrix(bars, tpl.position_fn, grid, ec)
    ref = sweep_matrix(R, grid, shape, "pf", bars.bars_per_year, ec, CFG, "mini_mom")
    np.testing.assert_array_equal(res.metric, ref.metric)
    assert res.chosen_params == ref.chosen_params


def test_sweep_window_slicing_uses_full_series_positions():
    tpl = MiniTemplate()
    ec = EngineConfig()
    bars = _bars()
    a = sweep(bars, tpl, ec, CFG, start=0, end=750)
    b = sweep(bars, tpl, ec, CFG, start=750)
    assert (a.n_bars, a.start, a.end) == (750, 0, 750)
    assert (b.n_bars, b.start, b.end) == (750, 750, 1500)
    assert not np.array_equal(a.metric, b.metric)
    grid, shape = tpl.grid()
    R = engine.returns_matrix(bars, tpl.position_fn, grid, ec)
    np.testing.assert_array_equal(
        b.metric, metrics.metric_vector(R[:, 750:], "pf", bars.bars_per_year, ec.pf_cap)
    )
    # Positionen auf der vollen Serie: anders als ein Sweep auf abgeschnittenen Bars
    # (dort laege der Warm-up im Bewertungszeitraum)
    cut = Bars(bars.df.iloc[750:], "SYN", "4h", "synthetic")
    c = sweep(cut, tpl, ec, CFG)
    assert c.n_bars == 750 and not np.array_equal(b.metric, c.metric)


def test_sweep_objective_default_and_override():
    tpl = MiniTemplate({"n": (10, 20, 40)})
    bars = _bars(800, 4)
    s = sweep(bars, tpl, EngineConfig(objective="sharpe"), CFG)
    assert s.objective == "sharpe"
    p = sweep(bars, tpl, EngineConfig(objective="sharpe"), CFG, objective="pf")
    assert p.objective == "pf"
    np.testing.assert_array_equal(s.pf_grid, p.pf_grid)
    np.testing.assert_array_equal(p.metric_grid, p.pf_grid)
    with pytest.raises(ValueError, match="Optimierungsziel"):
        sweep(bars, tpl, EngineConfig(), CFG, objective="calmar")


def test_sweep_range_validation():
    tpl = MiniTemplate({"n": (5, 10)})
    bars = _bars(300, 6)
    ec = EngineConfig()
    with pytest.raises(ValueError):
        sweep(bars, tpl, ec, CFG, start=-1)
    with pytest.raises(ValueError):
        sweep(bars, tpl, ec, CFG, start=1.5)
    with pytest.raises(ValueError):
        sweep(bars, tpl, ec, CFG, start=True)
    with pytest.raises(ValueError):
        sweep(bars, tpl, ec, CFG, start=100, end=50)
    with pytest.raises(DataError):
        sweep(bars, tpl, ec, CFG, end=301)
    with pytest.raises(DataError):
        sweep(bars, tpl, ec, CFG, start=299)
    with pytest.raises(DataError):
        sweep(bars, tpl, ec, CFG, start=100, end=100)
    with pytest.raises(DataError):
        sweep(bars, tpl, ec, CFG, start=300)
    ok = sweep(bars, tpl, ec, CFG, start=np.int64(298))
    assert ok.n_bars == 2
    with pytest.raises(ValueError, match="Template"):
        sweep(bars, object(), ec, CFG)


# ---------------------------------------------------------------------------
# format_sweep
# ---------------------------------------------------------------------------
def test_format_sweep_2d_marks():
    grid, shape = engine.param_grid({"a": (1, 2), "b": (10, 20)})
    res = sweep_matrix(_hand_R(), grid, shape, "pf", BPY_4H, EngineConfig(), CFG, "hand")
    txt = format_sweep(res)
    txt.encode("ascii")
    lines = txt.splitlines()
    assert lines[0].startswith("Sweep hand | Ziel pf | Bars 3 (Bereich 0..3)")
    assert any(l.strip().startswith("a \\ b") for l in lines)
    chosen = "%.3f" % res.value_at
    assert "[" + chosen + "]" in txt
    assert "3.000*" in txt or "[3.000]*" in txt
    tab = "\n".join(_table(txt))
    assert tab.count("*") == 1 and tab.count("[") == 1
    assert "Plateau-Quote:" in txt and "Anteil Zellen mit PF > 1: 75.0 %" in txt
    assert ("Urteil: Plateau ok" in txt) == res.plateau_ok
    assert all(l == l.rstrip() for l in lines)


def test_format_sweep_1d_3d_and_rejection():
    grid, shape = engine.param_grid({"n": (5, 10, 20, 40)})
    R = _hand_R()
    res = sweep_matrix(R, grid, shape, "pf", BPY_4H, EngineConfig(), CFG, "one")
    txt = format_sweep(res)
    table = _table(txt)
    assert len(table) == 2                       # 1 Achse: Kopfzeile + eine Wertezeile
    assert table[0].split() == ["n", "5", "10", "20", "40"]
    grid3, shape3 = engine.param_grid({"a": (1, 2), "b": (3,), "c": (7, 8)})
    res3 = sweep_matrix(R, grid3, shape3, "pf", BPY_4H, EngineConfig(), CFG, "three")
    txt3 = format_sweep(res3)
    assert "a=1 b=3 c=7" in txt3 and "a=2 b=3 c=8" in txt3
    tab3 = "\n".join(_table(txt3))
    assert len(_table(txt3)) == 4
    assert tab3.count("*") == 1 and tab3.count("[") == 1
    losing = sweep_matrix(-np.abs(R) - 1e-4, grid, shape, "pf", BPY_4H, EngineConfig(), CFG, "neg")
    txtl = format_sweep(losing)
    assert "Urteil: ABGELEHNT" in txtl and "Plateau-Quote: n/a" in txtl
    assert "  - kein positiver Wert im Gitter" in txtl
    assert "[0.000]*" in txtl                    # Gleichstand: Wahl und Spitze an Index 0


def test_format_sweep_on_mini_template():
    res = sweep(_bars(), MiniTemplate(), EngineConfig(), CFG)
    txt = format_sweep(res)
    txt.encode("ascii")
    assert "n \\ side" in txt and "Sweep mini_mom" in txt


# ---------------------------------------------------------------------------
# echte Templates (falls das Paket strategies schon existiert)
# ---------------------------------------------------------------------------
def test_sweep_real_template_tsmom():
    strategies = pytest.importorskip("strategy_desk.strategies")
    tpl = strategies.get("tsmom")
    bars = _bars(2000, 1)
    ec = EngineConfig()
    res = sweep(bars, tpl, ec, CFG)
    res_name = sweep(bars, "tsmom", ec, CFG)
    grid, shape = tpl.grid()
    assert res.shape == shape and len(res.grid) == len(grid)
    assert res.template == "tsmom"
    np.testing.assert_array_equal(res.metric, res_name.metric)
    assert res.chosen_params in grid
    format_sweep(res).encode("ascii")
    with pytest.raises(ValueError):
        sweep(bars, "gibt_es_nicht", ec, CFG)


def test_at_border_hint():
    from strategy_desk import sweep as sw
    from strategy_desk.config import EngineConfig, SweepConfig
    from strategy_desk.engine import param_grid
    grid, shape = param_grid({"a": (1, 2, 3, 4, 5)})
    rng = np.random.default_rng(0)
    base = rng.normal(0, 0.01, size=400)
    # Drift faellt von Zelle 0 nach Zelle 4 -> geglaettete Wahl am Rand (Zelle 0)
    R = np.vstack([base + d for d in (0.004, 0.003, 0.002, 0.001, 0.0)])
    res = sw.sweep_matrix(R, grid, shape, "pf", 2190.0, EngineConfig(), SweepConfig())
    assert res.chosen_cell == (0,) and res.at_border
    assert "Gitterrand" in sw.format_sweep(res)
    # Maximum in der Mitte -> kein Randhinweis
    R2 = np.vstack([base + d for d in (0.0, 0.002, 0.004, 0.002, 0.0)])
    res2 = sw.sweep_matrix(R2, grid, shape, "pf", 2190.0, EngineConfig(), SweepConfig())
    assert res2.chosen_cell == (2,) and not res2.at_border
    assert "Gitterrand" not in sw.format_sweep(res2)
