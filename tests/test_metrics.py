"""Tests fuer strategy_desk.metrics (SPEC §3: Metriken auf Per-Bar-Returns, p-Wert)."""
from __future__ import annotations

import math
import statistics

import numpy as np
import pytest

from strategy_desk import metrics
from strategy_desk.metrics import (
    count_trades,
    max_drawdown,
    mean_std,
    metric,
    metric_vector,
    p_value,
    perf_stats,
    profit_factor,
    sharpe,
    total_log_return,
    total_return,
)

# Jede Warnung (z. B. RuntimeWarning: divide by zero) laesst die Tests scheitern,
# auch ohne "pytest -W error".
pytestmark = pytest.mark.filterwarnings("error")

BPY_4H = 365.0 * 24.0 / 4.0


def _rand(shape, seed=0, scale=0.01):
    return np.random.default_rng(seed).normal(0.0, scale, size=shape)


def _special_rows(n):
    """Zeilen mit Grenzfaellen: flat, nur Gewinne, nur Verluste, konstant, ein Ausreisser."""
    rows = [
        np.zeros(n),
        np.full(n, 0.001),
        np.full(n, -0.002),
        np.where(np.arange(n) % 2 == 0, 0.01, 0.0),
        np.where(np.arange(n) == n // 2, -0.5, 0.0001),
    ]
    return np.vstack(rows)


# ---------------------------------------------------------------------------
# Profit Factor
# ---------------------------------------------------------------------------
def test_pf_hand_calculation():
    r = [0.02, -0.01, 0.03, -0.02, 0.0]
    assert profit_factor(r) == pytest.approx(0.05 / 0.03, rel=1e-13)
    assert isinstance(profit_factor(r), float)


def test_pf_capped_at_20_and_custom_cap():
    r = [0.5, -0.01]  # G/L = 50
    assert profit_factor(r) == 20.0
    assert profit_factor(r, pf_cap=3.0) == 3.0
    assert profit_factor([0.03, -0.01], pf_cap=100.0) == pytest.approx(3.0, rel=1e-13)


def test_pf_no_losses_gives_cap():
    assert profit_factor([0.01, 0.0, 0.02]) == 20.0
    assert profit_factor([1e-12]) == 20.0
    assert profit_factor([0.01, 0.02], pf_cap=7.5) == 7.5


def test_pf_no_activity_gives_zero():
    assert profit_factor(np.zeros(50)) == 0.0
    assert profit_factor([]) == 0.0
    assert profit_factor([-0.01, -0.02]) == 0.0  # nur Verluste: G = 0


def test_pf_no_division_warning_for_tiny_losses():
    # G / L wuerde ueberlaufen -> gedeckelt, ohne RuntimeWarning
    assert profit_factor([1.0, -5e-324]) == 20.0
    R = np.array([[0.0, 0.0], [0.01, 0.0], [-0.01, 0.0], [1.0, -5e-324]])
    np.testing.assert_array_equal(profit_factor(R), [0.0, 20.0, 0.0, 20.0])


def test_pf_2d_equals_rows():
    R = np.vstack([_rand((6, 333), seed=1), _special_rows(333)])
    pf2 = profit_factor(R)
    assert pf2.shape == (R.shape[0],)
    assert np.array_equal(pf2, np.array([profit_factor(row) for row in R]))


@pytest.mark.parametrize("cap", [0, -1, float("nan"), float("inf"), "x", None])
def test_pf_invalid_cap(cap):
    with pytest.raises(ValueError):
        profit_factor([0.01, -0.01], pf_cap=cap)


# ---------------------------------------------------------------------------
# Sharpe, Mittel/Std
# ---------------------------------------------------------------------------
def test_sharpe_hand_calculation():
    r = [0.01, -0.02, 0.03, 0.0, -0.01]
    mu = statistics.mean(r)          # exakt (Brueche)
    sd = statistics.stdev(r)         # ddof = 1
    expected = mu / sd * math.sqrt(BPY_4H)
    assert sharpe(r, BPY_4H) == pytest.approx(expected, rel=1e-12)
    m, s = mean_std(r)
    assert m == pytest.approx(0.002, rel=1e-12)
    assert s == pytest.approx(sd, rel=1e-12)
    # negatives Vorzeichen
    assert sharpe([-x for x in r], BPY_4H) == pytest.approx(-expected, rel=1e-12)


def test_sharpe_annualisation_scales_with_sqrt():
    r = _rand(500, seed=3)
    assert sharpe(r, 4 * 365.0) == pytest.approx(2.0 * sharpe(r, 365.0), rel=1e-14)


def test_sharpe_degenerate_cases_zero():
    assert sharpe([], BPY_4H) == 0.0
    assert sharpe([0.05], BPY_4H) == 0.0              # n < 2
    assert sharpe(np.zeros(10), BPY_4H) == 0.0        # std == 0
    # konstante Reihe: Rundung des Mittelwerts darf keine Schein-Std erzeugen
    assert sharpe([0.1, 0.1, 0.1], BPY_4H) == 0.0
    assert sharpe(np.full(1001, 0.0003), BPY_4H) == 0.0
    assert mean_std([0.1, 0.1, 0.1]) == (0.1, 0.0)


def test_mean_std_edge_cases():
    assert mean_std([]) == (0.0, 0.0)
    assert mean_std([0.25]) == (0.25, 0.0)
    r = _rand(1000, seed=4)
    m, s = mean_std(r)
    assert m == pytest.approx(math.fsum(r) / len(r), rel=1e-12)
    assert s == pytest.approx(statistics.stdev(r.tolist()), rel=1e-12)
    m2, s2 = mean_std(np.zeros((3, 0)))
    np.testing.assert_array_equal(m2, np.zeros(3))
    np.testing.assert_array_equal(s2, np.zeros(3))


@pytest.mark.parametrize("bpy", [0, -5, float("nan"), float("inf"), None, "x"])
def test_sharpe_invalid_bars_per_year(bpy):
    with pytest.raises(ValueError):
        sharpe([0.01, -0.01, 0.02], bpy)


# ---------------------------------------------------------------------------
# Gesamtreturn, Max-Drawdown
# ---------------------------------------------------------------------------
def test_total_returns():
    r = [0.1, -0.05, 0.02]
    assert total_log_return(r) == pytest.approx(0.07, rel=1e-14)
    assert total_return(r) == pytest.approx(math.exp(0.07) - 1.0, rel=1e-13)
    assert total_log_return([]) == 0.0
    assert total_return([]) == 0.0
    big = _rand(20001, seed=5)
    assert total_log_return(big) == pytest.approx(math.fsum(big), rel=1e-12, abs=1e-15)


def test_max_drawdown_hand_calculation():
    equity = np.array([1.0, 1.1, 0.88, 0.99, 1.21, 0.968])
    r = np.diff(np.log(equity))
    # Peaks 1.1, 1.1, 1.1, 1.21, 1.21 -> Drawdowns 0, 0.2, 0.1, 0, 0.2
    assert max_drawdown(r) == pytest.approx(0.2, abs=1e-14)


def test_max_drawdown_start_value_counts():
    # Erste Bar sofort im Minus: Peak ist der Startwert 1.0, nicht e[0]
    r = [-0.1, 0.05]
    assert max_drawdown(r) == pytest.approx(1.0 - math.exp(-0.1), rel=1e-14)


def test_max_drawdown_zero_cases():
    for r in ([], np.zeros(7), [0.01, 0.02, 0.0, 0.03]):
        dd = max_drawdown(r)
        assert dd == 0.0 and math.copysign(1.0, dd) == 1.0  # kein -0.0


def test_max_drawdown_matches_contract_formula():
    R = _rand((5, 777), seed=6, scale=0.03)
    for row, dd in zip(R, max_drawdown(R)):
        e = np.exp(np.concatenate([[0.0], np.cumsum(row)]))   # Startwert 1.0 davor
        peak = np.maximum.accumulate(e)
        naive = float(np.max(1.0 - e / peak))
        assert dd == pytest.approx(naive, rel=1e-12, abs=1e-14)
        assert 0.0 <= dd < 1.0


# ---------------------------------------------------------------------------
# 1D/2D-Bitgleichheit, metric_vector, metric
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("shape", [(1, 2), (7, 9), (13, 1001), (5, 8193), (3, 20001)])
def test_2d_bitidentical_to_rows(shape):
    R = np.vstack([_rand(shape, seed=shape[1]), _special_rows(shape[1])])
    for obj in ("pf", "sharpe"):
        vec = metric_vector(R, obj, BPY_4H)
        rows = np.array([metric(row, obj, BPY_4H) for row in R])
        assert vec.shape == (R.shape[0],) and vec.dtype == np.float64
        assert np.array_equal(vec, rows)
        # auch gegen einzelne (1, n)-Matrizen
        assert np.array_equal(vec, np.concatenate([metric_vector(R[i:i + 1], obj, BPY_4H)
                                                   for i in range(R.shape[0])]))
    for fn in (total_log_return, total_return, max_drawdown):
        assert np.array_equal(fn(R), np.array([fn(row) for row in R]))
    m2, s2 = mean_std(R)
    assert np.array_equal(m2, np.array([mean_std(row)[0] for row in R]))
    assert np.array_equal(s2, np.array([mean_std(row)[1] for row in R]))


def test_2d_bitidentical_for_slices_and_fortran_order():
    R = _rand((9, 4000), seed=11)
    for view in (R[:, 123:3001], np.asfortranarray(R), R[::2, ::3]):
        for obj in ("pf", "sharpe"):
            vec = metric_vector(view, obj, BPY_4H)
            assert np.array_equal(vec, np.array([metric(np.array(row), obj, BPY_4H)
                                                 for row in view]))


def test_metric_vector_matches_single_functions():
    R = _rand((4, 600), seed=12)
    assert np.array_equal(metric_vector(R, "pf", BPY_4H, pf_cap=5.0), profit_factor(R, 5.0))
    assert np.array_equal(metric_vector(R, "sharpe", BPY_4H), sharpe(R, BPY_4H))


def test_metric_vector_1d_input_and_metric_type():
    r = _rand(300, seed=13)
    vec = metric_vector(r, "pf", BPY_4H)
    assert vec.shape == (1,)
    m = metric(r, "sharpe", BPY_4H)
    assert isinstance(m, float) and m == sharpe(r, BPY_4H)
    with pytest.raises(ValueError):
        metric(np.zeros((2, 5)), "pf", BPY_4H)


@pytest.mark.parametrize("obj", ["PF", "return", "", None, 1])
def test_metric_vector_unknown_objective(obj):
    with pytest.raises(ValueError):
        metric_vector(np.zeros((2, 5)), obj, BPY_4H)


def test_invalid_return_inputs():
    with pytest.raises(ValueError, match="nicht endliche"):
        profit_factor([0.01, float("nan")])
    with pytest.raises(ValueError, match="nicht endliche"):
        metric_vector(np.array([[0.01, float("inf")]]), "sharpe", BPY_4H)
    with pytest.raises(ValueError, match="3D"):
        sharpe(np.zeros((2, 2, 2)), BPY_4H)
    with pytest.raises(ValueError):
        total_log_return(["a", "b"])


# ---------------------------------------------------------------------------
# Trades
# ---------------------------------------------------------------------------
def test_count_trades_rules():
    # Einstieg t0, Flip t2 (= 1 Trade), Schliessen t4 (kein Trade), Neueinstieg t6
    assert count_trades([1, 1, -1, -1, 0, 0, 1]) == 3
    assert count_trades([1, 0]) == 1
    assert count_trades([0, 0, 0]) == 0
    assert count_trades([-1] * 5) == 1
    assert count_trades([1, -1, 1, -1]) == 4
    assert count_trades([0, 1, 0, 1, 0]) == 2
    assert count_trades([]) == 0
    assert isinstance(count_trades([1, 0]), int)


def test_count_trades_2d_equals_rows():
    rng = np.random.default_rng(14)
    P = rng.choice([-1.0, 0.0, 1.0], size=(8, 250))
    P[0] = 0.0
    P[1] = 1.0
    res = count_trades(P)
    assert res.shape == (8,) and res.dtype == np.int64
    assert np.array_equal(res, np.array([count_trades(row) for row in P]))
    assert res[0] == 0 and res[1] == 1


@pytest.mark.parametrize("bad", [[1, float("nan")], [0.5, 0], [2, 0], [1, float("inf")]])
def test_count_trades_invalid_positions(bad):
    with pytest.raises(ValueError):
        count_trades(bad)


# ---------------------------------------------------------------------------
# p-Wert
# ---------------------------------------------------------------------------
def test_p_value_formula():
    assert p_value(5, [1, 5, 7, 2]) == 0.6          # (1 + 2) / (1 + 4)
    assert p_value(10.0, [1, 2, 3]) == 0.25         # keine Permutation besser
    assert p_value(5.0, [5.0, 5.0]) == 1.0          # Gleichstand zaehlt
    assert p_value(0.0, np.full(999, 1.0)) == 1.0
    assert p_value(np.float64(2.0), np.arange(99.0)) == pytest.approx((1 + 97) / 100.0)
    assert isinstance(p_value(5, [1, 5, 7, 2]), float)


@pytest.mark.parametrize(
    "real, perms",
    [
        (float("nan"), [1.0, 2.0]),
        (1.0, [1.0, float("nan")]),
        (1.0, []),
        (1.0, [[1.0, 2.0]]),
        ([1.0], [1.0, 2.0]),
        ("x", [1.0]),
    ],
)
def test_p_value_errors(real, perms):
    with pytest.raises(ValueError):
        p_value(real, perms)


# ---------------------------------------------------------------------------
# perf_stats
# ---------------------------------------------------------------------------
def test_perf_stats_keys_and_consistency():
    rng = np.random.default_rng(15)
    r = rng.normal(0.0005, 0.01, 400)
    pos = rng.choice([-1.0, 0.0, 1.0], size=400)
    st = perf_stats(r, pos, BPY_4H, pf_cap=20.0)
    assert list(st) == ["pf", "sharpe", "total_return", "total_log_return", "max_drawdown",
                        "mean", "std", "n_trades", "n_bars"]
    assert st["pf"] == profit_factor(r)
    assert st["sharpe"] == sharpe(r, BPY_4H)
    assert st["total_return"] == total_return(r)
    assert st["total_log_return"] == total_log_return(r)
    assert st["max_drawdown"] == max_drawdown(r)
    assert (st["mean"], st["std"]) == mean_std(r)
    assert st["n_trades"] == count_trades(pos)
    assert st["n_bars"] == 400
    for k in ("pf", "sharpe", "total_return", "total_log_return", "max_drawdown", "mean", "std"):
        assert type(st[k]) is float
    assert type(st["n_trades"]) is int and type(st["n_bars"]) is int


def test_perf_stats_flat_and_errors():
    st = perf_stats(np.zeros(10), np.zeros(10), BPY_4H)
    assert st["pf"] == 0.0 and st["sharpe"] == 0.0 and st["total_return"] == 0.0
    assert st["max_drawdown"] == 0.0 and st["n_trades"] == 0
    with pytest.raises(ValueError):
        perf_stats(np.zeros(10), np.zeros(9), BPY_4H)
    with pytest.raises(ValueError):
        perf_stats(np.zeros((2, 10)), np.zeros(10), BPY_4H)
    with pytest.raises(ValueError):
        perf_stats(np.zeros(3), [0, 0.5, 1], BPY_4H)


def test_determinism_bitidentical():
    R = _rand((6, 1500), seed=16)
    for obj in ("pf", "sharpe"):
        assert np.array_equal(metric_vector(R, obj, BPY_4H), metric_vector(R.copy(), obj, BPY_4H))
    assert np.array_equal(max_drawdown(R), max_drawdown(R.copy()))


def test_inputs_not_modified():
    R = _rand((3, 101), seed=17)
    before = R.copy()
    metric_vector(R, "pf", BPY_4H)
    metric_vector(R, "sharpe", BPY_4H)
    max_drawdown(R)
    mean_std(R)
    assert np.array_equal(R, before)


def test_rowsum_matches_exact_sum():
    # interne Baumsumme: gleiche Genauigkeit wie paarweise Summation, layout-unabhaengig
    x = _rand((4, 12345), seed=18)
    s = metrics._rowsum(x)
    for i in range(4):
        assert s[i] == pytest.approx(math.fsum(x[i]), rel=1e-12, abs=1e-15)
    assert np.array_equal(s, metrics._rowsum(np.asfortranarray(x)))
    assert np.array_equal(s, metrics._rowsum(x.copy(), overwrite=True))
