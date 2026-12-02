"""Tests fuer strategy_desk.engine (SPEC §3: Per-Bar-Returns, Kosten, Funding, Returns-Matrix)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from strategy_desk import engine, metrics
from strategy_desk.config import EngineConfig
from strategy_desk.data import Bars, make_synthetic
from strategy_desk.engine import (
    log_returns,
    param_grid,
    returns_matrix,
    turnover,
    unit_returns,
    unit_returns_bars,
    validate_positions,
)
from strategy_desk.net import DataError

pytestmark = pytest.mark.filterwarnings("error")

NO_COST = EngineConfig(fee_bp=0.0, slippage_bp=0.0, funding_bp_8h=0.0)
COST_ONLY = EngineConfig(fee_bp=4.5, slippage_bp=2.0, funding_bp_8h=0.0)
FUND_ONLY = EngineConfig(fee_bp=0.0, slippage_bp=0.0, funding_bp_8h=1.0)
C = COST_ONLY.cost_per_side  # 0.00065


def _closes():
    """Mehrere Preisreihen fuer die Buchhaltungs-Tests (tf, close)."""
    out = []
    for tf, n, seed, edge in [("4h", 12000, 1, None), ("4h", 8760, 2, 0.5), ("1d", 3000, 3, 1.0),
                              ("15m", 30000, 4, None), ("1h", 5000, 5, 0.25)]:
        out.append((tf, make_synthetic(tf, n, seed, edge)["close"].to_numpy()))
    rng = np.random.default_rng(7)
    out.append(("4h", 100.0 * 1.01 ** np.arange(500)))                       # steter Anstieg
    out.append(("4h", 1e-6 * np.exp(np.cumsum(rng.normal(0, 0.05, 2000)))))  # winzige Preise
    out.append(("1h", 9e4 * np.exp(np.cumsum(rng.normal(0, 0.2, 777)))))     # grosse Spruenge
    out.append(("8h", np.array([100.0, 137.5])))                             # n = 2
    return out


def _bars(n=600, seed=21, edge=0.5, tf="4h"):
    return Bars(make_synthetic(tf, n, seed, edge), "BTC", tf, "synthetic")


def _flat_close(n, price=100.0):
    return np.full(n, price)


# ---------------------------------------------------------------------------
# Log-Returns, Positionen, Umsatz
# ---------------------------------------------------------------------------
def test_log_returns_definition():
    c = np.array([100.0, 110.0, 99.0, 120.0])
    lr = log_returns(c)
    assert lr.shape == (4,) and lr.dtype == np.float64
    np.testing.assert_allclose(lr[:-1], np.log(c[1:] / c[:-1]), rtol=0, atol=0)
    assert lr[-1] == 0.0  # kein Folgebar


@pytest.mark.parametrize(
    "close",
    [[100.0], [], [100.0, 0.0, 101.0], [100.0, -1.0], [100.0, float("nan")], [float("inf"), 1.0],
     ["a", "b"]],
)
def test_log_returns_data_errors(close):
    with pytest.raises(DataError):
        log_returns(close)


def test_log_returns_rejects_2d():
    with pytest.raises(ValueError):
        log_returns(np.ones((2, 3)))


def test_validate_positions_ok():
    p = validate_positions([1, 0, -1, 1], 4)
    assert p.dtype == np.float64 and p.tolist() == [1.0, 0.0, -1.0, 1.0]
    P = validate_positions(np.array([[1, 0], [0, -1]]), 2)
    assert P.shape == (2, 2)
    assert validate_positions(np.ones(3)).shape == (3,)


def test_validate_positions_errors():
    with pytest.raises(ValueError, match="NaN"):
        validate_positions([1.0, float("nan"), 0.0])
    with pytest.raises(ValueError, match="0.5"):
        validate_positions([1.0, 0.5])
    with pytest.raises(ValueError):
        validate_positions([2.0, 0.0])
    with pytest.raises(ValueError):
        validate_positions([float("-inf"), 0.0])
    with pytest.raises(ValueError, match="Laenge 3, erwartet 4"):
        validate_positions([1, 1, 1], 4)
    with pytest.raises(ValueError):
        validate_positions(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError):
        validate_positions(1.0)
    with pytest.raises(ValueError):
        validate_positions(["long", "short"])


def test_turnover():
    np.testing.assert_array_equal(turnover([1, 1, -1, 0, 0, 1]), [1, 0, 2, 1, 0, 1])
    np.testing.assert_array_equal(turnover([0, 0, 0]), [0, 0, 0])
    np.testing.assert_array_equal(turnover([-1, -1]), [1, 0])
    P = np.array([[1, -1, -1], [0, 1, 1]])
    np.testing.assert_array_equal(turnover(P), [[1, 2, 0], [0, 1, 0]])


# ---------------------------------------------------------------------------
# Buchhaltung (SPEC §11)
# ---------------------------------------------------------------------------
def test_accounting_constant_long_and_short_exact():
    for tf, close in _closes():
        expected = math.log(close[-1] / close[0])
        n = len(close)
        r_long = unit_returns(close, np.ones(n), NO_COST, tf)
        r_short = unit_returns(close, -np.ones(n), NO_COST, tf)
        for total in (metrics.total_log_return(r_long), math.fsum(r_long)):
            assert total == pytest.approx(expected, rel=1e-12), (tf, n)
        for total in (metrics.total_log_return(r_short), math.fsum(r_short)):
            assert total == pytest.approx(-expected, rel=1e-12), (tf, n)
        assert r_long[-1] == 0.0


def test_accounting_per_bar_equals_log_price_change():
    close = np.array([100.0, 105.0, 95.0, 95.0, 120.0])
    r = unit_returns(close, np.ones(5), NO_COST, "4h")
    np.testing.assert_array_equal(r[:-1], np.log(close[1:] / close[:-1]))
    assert r[-1] == 0.0


# ---------------------------------------------------------------------------
# Kosten
# ---------------------------------------------------------------------------
def test_entry_costs_one_side_and_no_closing_costs():
    r = unit_returns(_flat_close(6), np.ones(6), COST_ONLY, "4h")
    # Einstieg in Bar 0 = 1 Seite, danach nichts; am Ende offene Position: keine Schlusskosten
    np.testing.assert_array_equal(r, [-C, 0, 0, 0, 0, 0])


def test_flip_costs_two_sides():
    pos = np.array([1, 1, -1, -1, 0, 1])
    np.testing.assert_array_equal(turnover(pos), [1, 0, 2, 0, 1, 1])
    r = unit_returns(_flat_close(6), pos, COST_ONLY, "4h")
    np.testing.assert_array_equal(r, [-C, 0, -2 * C, 0, -C, -C])
    assert -2 * C == -0.0013


def test_costs_linear_in_log_units():
    close = make_synthetic("4h", 2000, 8, 0.5)["close"].to_numpy()
    pos = np.random.default_rng(8).choice([-1.0, 0.0, 1.0], size=2000)
    r0 = unit_returns(close, pos, NO_COST, "4h")
    r1 = unit_returns(close, pos, COST_ONLY, "4h")
    np.testing.assert_allclose(r0 - r1, turnover(pos) * C, rtol=0, atol=1e-16)
    assert math.fsum(r0) - math.fsum(r1) == pytest.approx(C * turnover(pos).sum(), rel=1e-9)
    # Kosten 0 -> r = pos * lr exakt
    np.testing.assert_array_equal(r0, pos * log_returns(close) + 0.0)


def test_default_cost_per_side():
    assert EngineConfig().cost_per_side == pytest.approx(0.00065, rel=1e-15)


# ---------------------------------------------------------------------------
# Funding
# ---------------------------------------------------------------------------
def test_funding_signs_and_last_bar():
    n = 5
    f = FUND_ONLY.funding_per_bar("8h")
    assert f == pytest.approx(1e-4, rel=1e-15)
    long_ = unit_returns(_flat_close(n), np.ones(n), FUND_ONLY, "8h")
    short = unit_returns(_flat_close(n), -np.ones(n), FUND_ONLY, "8h")
    flat = unit_returns(_flat_close(n), np.zeros(n), FUND_ONLY, "8h")
    np.testing.assert_array_equal(long_, [-f, -f, -f, -f, 0.0])   # Long zahlt, letzte Bar frei
    np.testing.assert_array_equal(short, [f, f, f, f, 0.0])       # Short erhaelt
    np.testing.assert_array_equal(flat, np.zeros(n))


def test_funding_scales_with_bar_length():
    n = 50
    close = make_synthetic("4h", n, 9, None)["close"].to_numpy()
    pos = np.random.default_rng(9).choice([-1.0, 0.0, 1.0], size=n)
    gross = unit_returns(close, pos, NO_COST, "4h")
    fund_4h = gross - unit_returns(close, pos, FUND_ONLY, "4h")
    fund_8h = gross - unit_returns(close, pos, FUND_ONLY, "8h")
    fund_1d = gross - unit_returns(close, pos, FUND_ONLY, "1d")
    # Differenzen enthalten Rundung auf Groesse von gross (~1e-2) -> atol 1e-16 << f = 5e-5
    np.testing.assert_allclose(fund_4h, 0.5 * fund_8h, rtol=0, atol=1e-16)
    np.testing.assert_allclose(fund_1d, 3.0 * fund_8h, rtol=0, atol=1e-16)
    assert FUND_ONLY.funding_per_bar("4h") * 2 == FUND_ONLY.funding_per_bar("8h")
    # auf konstanten Preisen exakt: 4h = halbe 8h
    flat = _flat_close(n)
    assert np.array_equal(unit_returns(flat, pos, FUND_ONLY, "4h"),
                          0.5 * unit_returns(flat, pos, FUND_ONLY, "8h"))
    # Vorzeichen auf bewegten Preisen: Long schlechter, Short besser als brutto
    long_mask, short_mask = pos[:-1] == 1, pos[:-1] == -1
    r = unit_returns(close, pos, FUND_ONLY, "4h")
    assert np.all(r[:-1][long_mask] < gross[:-1][long_mask])
    assert np.all(r[:-1][short_mask] > gross[:-1][short_mask])
    assert np.array_equal(r[:-1][pos[:-1] == 0], gross[:-1][pos[:-1] == 0])
    assert r[-1] == gross[-1]


def test_full_formula_hand_calculation():
    cfg = EngineConfig()  # 4.5 + 2 bp, 1 bp / 8h
    close = np.array([100.0, 110.0, 99.0, 120.0])
    pos = np.array([1, -1, 0, 1])
    c, f = cfg.cost_per_side, cfg.funding_per_bar("4h")
    lr = np.log(close[1:] / close[:-1])
    expected = [lr[0] - c - f, -lr[1] - 2 * c + f, 0.0 - c, 0.0 - c]
    np.testing.assert_allclose(unit_returns(close, pos, cfg, "4h"), expected, rtol=0, atol=1e-16)


# ---------------------------------------------------------------------------
# Grenzfaelle
# ---------------------------------------------------------------------------
def test_n_equals_two():
    close = np.array([100.0, 110.0])
    cfg = EngineConfig()
    r = unit_returns(close, [1, 1], cfg, "4h")
    expected0 = math.log(1.1) - cfg.cost_per_side - cfg.funding_per_bar("4h")
    assert r[0] == pytest.approx(expected0, rel=1e-14)
    assert r[1] == 0.0
    r_exit = unit_returns(close, [1, 0], cfg, "4h")
    assert r_exit[1] == -cfg.cost_per_side  # Schliessen in der letzten Bar kostet 1 Seite


def test_all_flat():
    b = _bars()
    r = unit_returns_bars(b, np.zeros(len(b)), EngineConfig())
    assert np.array_equal(r, np.zeros(len(b)))
    assert not np.signbit(r).any()  # keine -0.0
    st = metrics.perf_stats(r, np.zeros(len(b)), b.bars_per_year)
    assert st["pf"] == 0.0 and st["sharpe"] == 0.0 and st["total_return"] == 0.0
    assert st["max_drawdown"] == 0.0 and st["n_trades"] == 0


def test_only_shorts():
    close = make_synthetic("4h", 3000, 10, 0.5)["close"].to_numpy()
    n = len(close)
    cfg = EngineConfig()
    r = unit_returns(close, -np.ones(n), cfg, "4h")
    f = cfg.funding_per_bar("4h")
    expected = -math.log(close[-1] / close[0]) - cfg.cost_per_side + f * (n - 1)
    assert metrics.total_log_return(r) == pytest.approx(expected, rel=1e-12)
    assert metrics.count_trades(-np.ones(n)) == 1


def test_negative_zero_normalised():
    close = np.array([100.0, 90.0, 80.0, 80.0])
    r = unit_returns(close, [0, 0, 1, 1], NO_COST, "4h")
    assert not np.signbit(r[r == 0.0]).any()


def test_unknown_tf_and_bad_config():
    with pytest.raises(ValueError):
        unit_returns([1.0, 2.0], [1, 1], EngineConfig(), "3h")
    with pytest.raises(ValueError):
        unit_returns([1.0, 2.0], [1, 1], EngineConfig(fee_bp=float("nan")), "4h")
    with pytest.raises(ValueError):
        unit_returns([1.0, 2.0, 3.0], [1, 1], EngineConfig(), "4h")  # falsche Laenge


# ---------------------------------------------------------------------------
# Kausalitaet, 2D, Determinismus
# ---------------------------------------------------------------------------
def test_causality_future_prices_do_not_change_past_returns():
    rng = np.random.default_rng(11)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, 400)))
    pos = rng.choice([-1.0, 0.0, 1.0], size=400)
    ks = (1, 2, 50, 199, 397, 398)
    pos[list(ks)] = 1.0  # an den Grenzen investiert, damit r[k] von close[k+1] abhaengt
    cfg = EngineConfig()
    r = unit_returns(close, pos, cfg, "4h")
    for k in ks:
        changed = close.copy()
        changed[k + 1:] *= np.exp(rng.normal(0, 0.3, 400 - k - 1))
        r2 = unit_returns(changed, pos, cfg, "4h")
        assert np.array_equal(r[:k], r2[:k]), k
        assert r[k] != r2[k]  # r[k] haengt (gewollt) von close[k+1] ab


def test_causality_with_causal_positions_on_truncated_series():
    rng = np.random.default_rng(12)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, 300)))

    def causal_pos(c):  # Vorzeichen der letzten Bar-Bewegung, kennt nur Daten bis t
        p = np.zeros(len(c))
        p[1:] = np.sign(np.diff(c))
        return p

    cfg = EngineConfig()
    r_full = unit_returns(close, causal_pos(close), cfg, "4h")
    for k in (2, 10, 150, 298):
        r_cut = unit_returns(close[:k + 1], causal_pos(close[:k + 1]), cfg, "4h")
        assert np.array_equal(r_full[:k], r_cut[:k]), k


def test_2d_unit_returns_equal_rows():
    b = _bars(n=900, seed=13)
    rng = np.random.default_rng(13)
    P = rng.choice([-1.0, 0.0, 1.0], size=(7, len(b)))
    cfg = EngineConfig()
    R = unit_returns_bars(b, P, cfg)
    assert R.shape == P.shape
    for k in range(P.shape[0]):
        assert np.array_equal(R[k], unit_returns(b.close, P[k], cfg, b.tf))


def test_determinism():
    b = _bars(n=700, seed=14)
    pos = np.random.default_rng(14).choice([-1.0, 0.0, 1.0], size=len(b))
    cfg = EngineConfig()
    assert np.array_equal(unit_returns_bars(b, pos, cfg), unit_returns_bars(b, pos, cfg))
    grid, _ = param_grid({"n": [2, 3, 5]})
    R1 = returns_matrix(b, _alt_positions, grid, cfg)
    R2 = returns_matrix(b, _alt_positions, grid, cfg)
    assert np.array_equal(R1, R2)


# ---------------------------------------------------------------------------
# Parametergitter und Returns-Matrix
# ---------------------------------------------------------------------------
def _alt_positions(bars, params):
    """Testfunktion: Long/Short im Wechsel alle n Bars, die ersten n Bars flat."""
    n = int(params["n"])
    t = np.arange(len(bars))
    pos = np.where((t // n) % 2 == 0, 1.0, -1.0)
    pos[:n] = 0.0
    return pos


def test_param_grid_c_order_and_shape():
    grid, shape = param_grid({"fast": [5, 10], "mult": [2, 3, 4]})
    assert shape == (2, 3)
    assert grid == [
        {"fast": 5, "mult": 2}, {"fast": 5, "mult": 3}, {"fast": 5, "mult": 4},
        {"fast": 10, "mult": 2}, {"fast": 10, "mult": 3}, {"fast": 10, "mult": 4},
    ]
    for i, params in enumerate(grid):
        a, b = np.unravel_index(i, shape)
        assert params == {"fast": [5, 10][a], "mult": [2, 3, 4][b]}
    assert list(grid[0]) == ["fast", "mult"]  # Einfuegereihenfolge


def test_param_grid_types_and_edge_cases():
    grid, shape = param_grid({"n": np.arange(3), "z": (1.5,), "k": range(2)})
    assert shape == (3, 1, 2) and len(grid) == 6
    assert all(type(p["n"]) is int and type(p["z"]) is float for p in grid)
    assert param_grid({}) == ([{}], ())
    for bad in ({"n": []}, {"n": "abc"}, {"n": 5}, {"": [1]}, {"n": np.zeros((2, 2))}, [("n", [1])]):
        with pytest.raises(ValueError):
            param_grid(bad)


def test_returns_matrix_rows_equal_unit_returns():
    b = _bars(n=800, seed=15)
    cfg = EngineConfig()
    grid, shape = param_grid({"n": [1, 3, 7, 20]})
    R, P = returns_matrix(b, _alt_positions, grid, cfg, return_positions=True)
    assert R.shape == (4, len(b)) and P.shape == (4, len(b))
    assert R.dtype == np.float64 and P.dtype == np.float64 and R.flags.c_contiguous
    for k, params in enumerate(grid):
        pos = _alt_positions(b, params)
        assert np.array_equal(P[k], pos)
        assert np.array_equal(R[k], unit_returns(b.close, pos, cfg, b.tf))
    assert np.array_equal(returns_matrix(b, _alt_positions, grid, cfg), R)
    # Walk-forward-Baustein: Slicing + metric_vector + argmax
    vec = engine.metric_vector(R[:, 100:500], "pf", b.bars_per_year)
    assert vec.shape == (4,) and 0 <= int(np.argmax(vec)) < 4


def test_returns_matrix_hold_bookkeeping():
    b = _bars(n=500, seed=16)
    R = returns_matrix(b, lambda bars, p: np.ones(len(bars)), [{}], NO_COST)
    close = b.close
    assert metrics.total_log_return(R[0]) == pytest.approx(math.log(close[-1] / close[0]), rel=1e-12)


def test_returns_matrix_invalid_positions_and_grid():
    b = _bars(n=100, seed=17)
    cfg = EngineConfig()
    with pytest.raises(ValueError, match="NaN"):
        returns_matrix(b, lambda bars, p: np.full(len(bars), np.nan), [{"x": 1}], cfg)
    with pytest.raises(ValueError, match="'x': 1"):  # Meldung nennt die kaputte Kombination
        returns_matrix(b, lambda bars, p: np.full(len(bars), p["x"] / 2.0), [{"x": 2}, {"x": 1}], cfg)
    with pytest.raises(ValueError, match="Laenge"):
        returns_matrix(b, lambda bars, p: np.ones(len(bars) - 1), [{}], cfg)
    with pytest.raises(ValueError):
        returns_matrix(b, lambda bars, p: np.ones((2, len(bars))), [{}], cfg)
    with pytest.raises(ValueError, match="nur grid"):
        returns_matrix(b, _alt_positions, param_grid({"n": [2, 3]}), cfg)
    with pytest.raises(ValueError):
        returns_matrix(b, _alt_positions, [], cfg)
    with pytest.raises(ValueError):
        returns_matrix(b, "keine Funktion", [{}], cfg)


def test_returns_matrix_passes_param_copy():
    b = _bars(n=60, seed=18)
    grid = [{"n": 2}]

    def mutating(bars, params):
        params["n"] = 999
        return np.zeros(len(bars))

    returns_matrix(b, mutating, grid, EngineConfig())
    assert grid == [{"n": 2}]


def test_reexports_from_metrics():
    assert engine.metric_vector is metrics.metric_vector
    assert engine.metric is metrics.metric
    assert engine.perf_stats is metrics.perf_stats
    assert engine.count_trades is metrics.count_trades
    assert engine.p_value is metrics.p_value
