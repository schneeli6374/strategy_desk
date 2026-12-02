"""Tests fuer gates.py (SPEC §6): Gate 1 (In-sample excellence) und Gate 2 (Permutationstest)."""
from __future__ import annotations

import dataclasses
import multiprocessing
import re

import numpy as np
import pytest

from strategy_desk import engine, gates, metrics, permute, sweep
from strategy_desk.config import Config, GateConfig
from strategy_desk.data import Bars, make_synthetic
from strategy_desk.gates import GateResult, gate1, gate1_check, gate2, prepare_matrix, run_gates_1_2
from strategy_desk.strategies import Template
from strategy_desk.strategies import tsmom as tsmom_mod


# ---------------------------------------------------------------------------
# Hilfen
# ---------------------------------------------------------------------------
def _bars(n=1500, seed=1, edge=None):
    """Dev-Bars direkt aus make_synthetic (4h)."""
    return Bars(make_synthetic("4h", n, seed, edge), "SYN", "4h", "synthetic", meta={"role": "dev"})


def _cfg(perm2=19, alpha=0.1, chunk=None, workers=1, objective="pf", seed=12345):
    cfg = Config()
    cfg.perm2 = perm2
    cfg.workers = workers
    cfg.engine.objective = objective
    cfg.gates.g2_alpha = alpha
    cfg.gates.chunk_size = perm2 if chunk is None else chunk
    cfg.gates.seed = seed
    return cfg.validate()


def _manual_perm_value(dev, template, cfg, i):
    """Unabhaengige Referenz: Permutation i (Seed = Basis + Index), komplett neu optimiert."""
    perm = permute.permute_bars(dev, 1, cfg.gates.seed + i)
    return sweep.sweep(perm, template, cfg.engine, cfg.sweep, objective=cfg.engine.objective).value_at


def _good_stats(**over):
    base = {"pf": 1.5, "sharpe": 2.0, "n_trades": 100}
    base.update(over)
    return base


SUSPECT = "(Verdacht auf Future-Data-Leak oder auswendig gelerntes Rauschen)"
BOOM_SEED = 12345 + 3


def _boom_positions(bars, params):
    """tsmom, aber Permutation mit Seed BOOM_SEED wirft (Fehler im Worker simulieren)."""
    if bars.meta.get("role") == "perm" and bars.meta.get("seed") == BOOM_SEED:
        raise RuntimeError("boom in Permutation %d" % BOOM_SEED)
    return tsmom_mod.positions(bars, params)


# Modulebene -> per Referenz picklebar (spawn-Worker importieren dieses Modul)
BOOM = Template(name="boom_test", axes={"n": (5, 10, 20)}, defaults={"n": 10}, positions=_boom_positions)


# ---------------------------------------------------------------------------
# GateResult / prepare_matrix
# ---------------------------------------------------------------------------
def test_gate_result_fields_complete():
    names = [f.name for f in dataclasses.fields(GateResult)]
    assert names == ["gate", "name", "passed", "reason", "metrics", "p_value", "perm_values", "n_perm",
                     "n_perm_done", "early_stopped", "chosen_params", "sweep", "seconds", "wf"]


def test_prepare_matrix_full_series():
    dev = _bars(600, 2)
    R, grid, shape = prepare_matrix(dev, "tsmom", Config().engine)
    assert R.shape == (9, 600) and shape == (9,) and grid[0] == {"n": 5}
    R2, P, grid2, shape2 = prepare_matrix(dev, "tsmom", Config().engine, return_positions=True)
    assert np.array_equal(R, R2) and P.shape == R.shape and grid2 == grid and shape2 == shape


# ---------------------------------------------------------------------------
# Gate 1: Schwellen einzeln (reine Funktion)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "stats, expected",
    [
        (_good_stats(pf=1.08), "PF 1.08 < 1.15"),
        (_good_stats(sharpe=0.52), "Sharpe 0.52 < 0.80"),
        (_good_stats(n_trades=12), "nur 12 Trades < 30"),
        (_good_stats(pf=3.4), "verdaechtig perfekt: PF 3.40 > 3.00 " + SUSPECT),
        (_good_stats(sharpe=4.6), "verdaechtig perfekt: Sharpe 4.60 > 4.00 " + SUSPECT),
    ],
)
def test_gate1_check_single_threshold(stats, expected):
    passed, reasons = gate1_check(stats["pf"], stats["sharpe"], stats["n_trades"], True, [], GateConfig())
    assert passed is False
    assert reasons == [expected]


def test_gate1_check_boundaries_pass():
    g = GateConfig()
    # genau auf den Schwellen: bestanden (>= bzw. <=)
    for pf, sh, nt in ((1.15, 0.8, 30), (3.0, 4.0, 30), (1.15, 4.0, 10 ** 6)):
        assert gate1_check(pf, sh, nt, True, [], g) == (True, [])
    # knapp daneben: durchgefallen
    assert gate1_check(np.nextafter(1.15, 0), 1.0, 30, True, [], g)[0] is False
    assert gate1_check(1.5, np.nextafter(0.8, 0), 30, True, [], g)[0] is False
    assert gate1_check(1.5, 1.0, 29, True, [], g)[0] is False
    assert gate1_check(np.nextafter(3.0, 9), 1.0, 30, True, [], g)[0] is False
    assert gate1_check(1.5, np.nextafter(4.0, 9), 30, True, [], g)[0] is False


def test_gate1_check_plateau_only():
    pr = ["einzelne glueckliche Spitze (Plateau-Quote 0.40 < 0.60)", "zu wenige profitable Zellen (30 % < 50 % mit PF > 1)"]
    assert gate1_check(1.5, 2.0, 100, False, pr, GateConfig()) == (False, pr)
    # Plateau durchgefallen ohne Text: trotzdem ein Grund
    passed, reasons = gate1_check(1.5, 2.0, 100, False, [], GateConfig())
    assert passed is False and reasons == ["Plateau-Check nicht bestanden"]


def test_gate1_check_order_of_all_reasons():
    pr = ["einzelne glueckliche Spitze (Plateau-Quote 0.40 < 0.60)"]
    passed, reasons = gate1_check(1.05, 5.0, 10, False, pr, GateConfig())
    assert not passed
    assert reasons == ["PF 1.05 < 1.15", "nur 10 Trades < 30", pr[0],
                       "verdaechtig perfekt: Sharpe 5.00 > 4.00 " + SUSPECT]
    passed, reasons = gate1_check(3.5, 0.3, 10, False, pr, GateConfig())
    assert reasons == ["Sharpe 0.30 < 0.80", "nur 10 Trades < 30", pr[0],
                       "verdaechtig perfekt: PF 3.50 > 3.00 " + SUSPECT]


def test_gate1_check_rounding_never_shows_equal_numbers():
    passed, reasons = gate1_check(1.1496, 0.7999, 30, True, [], GateConfig())
    assert reasons == ["PF 1.1496 < 1.1500", "Sharpe 0.7999 < 0.8000"]
    assert all(r.isascii() for r in reasons)


def test_gate1_check_custom_thresholds_and_nonfinite():
    g = GateConfig(g1_min_pf=1.3, g1_min_sharpe=1.0, g1_min_trades=50, g1_max_pf=2.0, g1_max_sharpe=3.0)
    assert gate1_check(1.25, 1.2, 60, True, [], g) == (False, ["PF 1.25 < 1.30"])
    assert gate1_check(1.5, 1.2, 40, True, [], g) == (False, ["nur 40 Trades < 50"])
    with pytest.raises(ValueError):
        gate1_check(float("nan"), 1.0, 40, True, [], g)
    with pytest.raises(ValueError):
        gate1_check(1.5, float("inf"), 40, True, [], g)


# ---------------------------------------------------------------------------
# Gate 1: auf Daten
# ---------------------------------------------------------------------------
def test_gate1_pass_metrics_match_independent_computation():
    dev = _bars(3000, 7, 0.5)
    cfg = Config()
    res = gate1(dev, "tsmom", cfg)
    ref = sweep.sweep(dev, "tsmom", cfg.engine, cfg.sweep)
    assert res.gate == 1 and res.name and res.passed is True and res.reason == ""
    assert res.chosen_params == ref.chosen_params
    assert res.sweep.chosen_idx == ref.chosen_idx and res.metrics["value_at"] == ref.value_at
    tpl = gates._resolve_template("tsmom")
    pos = tpl.position_fn(dev, ref.chosen_params)
    r = engine.unit_returns(dev.close, pos, cfg.engine, dev.tf)
    st = metrics.perf_stats(r, pos, dev.bars_per_year, cfg.engine.pf_cap)
    for key in ("pf", "sharpe", "n_trades", "total_return", "max_drawdown"):
        assert res.metrics[key] == st[key], key
    assert res.metrics["n_trades"] == metrics.count_trades(pos)
    assert res.metrics["objective"] == "pf"
    assert res.metrics["plateau_ratio"] == ref.ratio and res.metrics["frac_pf_gt_1"] == ref.frac_pf_gt_1
    assert res.metrics["n_bars"] == len(dev)
    assert res.p_value is None and res.perm_values is None and res.n_perm == 0 and res.n_perm_done == 0
    assert res.early_stopped is False and res.seconds >= 0.0


@pytest.mark.parametrize(
    "override, expected",
    [
        ({"pf": 1.10}, "PF 1.10 < 1.15"),
        ({"sharpe": 0.52}, "Sharpe 0.52 < 0.80"),
        ({"n_trades": 12}, "nur 12 Trades < 30"),
        ({"pf": 3.4}, "verdaechtig perfekt: PF 3.40 > 3.00 " + SUSPECT),
        ({"sharpe": 4.6}, "verdaechtig perfekt: Sharpe 4.60 > 4.00 " + SUSPECT),
    ],
)
def test_gate1_thresholds_wired_via_monkeypatched_stats(monkeypatch, override, expected):
    dev = _bars(3000, 7, 0.5)  # Plateau ok
    real_perf_stats = metrics.perf_stats

    def fake(r, pos, bpy, cap=20.0):
        st = real_perf_stats(r, pos, bpy, cap)
        st.update({"pf": 1.5, "sharpe": 2.0, "n_trades": 100})
        st.update(override)
        return st

    monkeypatch.setattr(metrics, "perf_stats", fake)
    res = gate1(dev, "tsmom", Config())
    assert res.sweep.plateau_ok is True
    assert res.passed is False and res.reason == expected
    assert res.metrics[list(override)[0]] == list(override.values())[0]


def test_gate1_suspiciously_perfect_on_strong_plant():
    res = gate1(_bars(1500, 1, 1.0), "tsmom", Config())
    assert res.passed is False
    assert res.metrics["sharpe"] > 4.0
    assert "verdaechtig perfekt: Sharpe" in res.reason and "Future-Data-Leak" in res.reason
    assert res.reason.isascii()


def test_gate1_plateau_failure_takes_sweep_reasons():
    dev = _bars(1500, 1, None)
    res = gate1(dev, "tsmom", Config())
    sw = res.sweep
    assert not sw.plateau_ok and sw.reasons
    parts = res.reason.split("; ")
    # Plateau-Gruende stehen vollstaendig und in Reihenfolge hinter den Kennzahl-Gruenden
    k = parts.index(sw.reasons[0])
    assert parts[k:k + len(sw.reasons)] == sw.reasons
    assert all(p.startswith(("PF ", "Sharpe ", "nur ")) for p in parts[:k])


def test_gate1_plateau_failure_alone(monkeypatch):
    dev = _bars(1500, 1, None)
    real_perf_stats = metrics.perf_stats

    def fake(r, pos, bpy, cap=20.0):
        st = real_perf_stats(r, pos, bpy, cap)
        st.update({"pf": 1.5, "sharpe": 2.0, "n_trades": 100})
        return st

    monkeypatch.setattr(metrics, "perf_stats", fake)
    res = gate1(dev, "tsmom", Config())
    assert res.passed is False and res.reason == "; ".join(res.sweep.reasons) != ""


# ---------------------------------------------------------------------------
# Gate 2: Kette, p-Wert, Plant/Null
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("objective", ["pf", "sharpe"])
def test_gate2_same_chain_for_real_and_permutations(objective):
    dev = _bars(800, 4, 0.5)
    cfg = _cfg(perm2=6, alpha=0.5, objective=objective)
    res = gate2(dev, "tsmom", cfg, progress=False)
    ref = sweep.sweep(dev, "tsmom", cfg.engine, cfg.sweep, objective=objective)
    assert res.metrics["real"] == ref.value_at
    assert res.chosen_params == ref.chosen_params and res.sweep.chosen_idx == ref.chosen_idx
    expected = np.array([_manual_perm_value(dev, "tsmom", cfg, i) for i in range(6)])
    assert res.perm_values.dtype == np.float64
    assert np.array_equal(res.perm_values, expected)  # bitgleich, je Permutation neu optimiert
    assert res.p_value == metrics.p_value(ref.value_at, expected)
    assert res.metrics["hits"] == int(np.count_nonzero(expected >= ref.value_at))
    assert res.n_perm == res.n_perm_done == 6 and res.early_stopped is False
    assert res.metrics["perm_max"] == expected.max()
    assert res.metrics["perm_mean"] == pytest.approx(expected.mean())
    assert res.metrics["perm_std"] == pytest.approx(expected.std(ddof=1))


def test_gate2_plant_small_p():
    dev = _bars(1500, 1, 1.0)
    res = gate2(dev, "tsmom", _cfg(perm2=19, alpha=0.1), progress=False)
    assert res.gate == 2 and res.passed is True and res.reason == ""
    assert res.p_value == pytest.approx(1.0 / 20.0)
    assert res.metrics["hits"] == 0 and (res.perm_values < res.metrics["real"]).all()


def test_gate2_null_p_not_small():
    dev = _bars(1500, 3, None)
    res = gate2(dev, "tsmom", _cfg(perm2=19, alpha=0.1), progress=False)
    assert res.passed is False
    assert res.p_value >= 0.3
    assert "p = " in res.reason and ">= alpha 0.1" in res.reason and res.reason.isascii()


def test_gate2_real_value_given_matches_recomputed():
    dev = _bars(800, 4, 0.5)
    cfg = _cfg(perm2=5, alpha=0.5)
    a = gate2(dev, "tsmom", cfg, progress=False)
    b = gate2(dev, "tsmom", cfg, real_value=a.metrics["real"], progress=False)
    assert np.array_equal(a.perm_values, b.perm_values) and a.p_value == b.p_value
    assert b.chosen_params is None and b.sweep is None
    hi = gate2(dev, "tsmom", cfg, real_value=1e9, progress=False)
    assert hi.p_value == pytest.approx(1.0 / 6.0) and hi.metrics["hits"] == 0
    with pytest.raises(ValueError):
        gate2(dev, "tsmom", cfg, real_value=float("nan"), progress=False)


def test_gate2_deterministic_and_seed_dependent():
    dev = _bars(800, 5, None)
    a = gate2(dev, "tsmom", _cfg(perm2=5, alpha=0.5), progress=False)
    b = gate2(dev, "tsmom", _cfg(perm2=5, alpha=0.5), progress=False)
    c = gate2(dev, "tsmom", _cfg(perm2=5, alpha=0.5, seed=777), progress=False)
    assert np.array_equal(a.perm_values, b.perm_values) and a.p_value == b.p_value
    assert not np.array_equal(a.perm_values, c.perm_values)
    assert np.array_equal(c.perm_values, [_manual_perm_value(dev, "tsmom", _cfg(seed=777), i) for i in range(5)])


# ---------------------------------------------------------------------------
# Gate 2: Unbestehbar, frueher Abbruch
# ---------------------------------------------------------------------------
def test_gate2_unpassable_precheck_does_no_work(monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("darf nicht gerechnet werden")

    monkeypatch.setattr(permute, "permute_bars", forbidden)
    monkeypatch.setattr(engine, "returns_matrix", forbidden)
    res = gate2(_bars(600, 1), "tsmom", _cfg(perm2=99, alpha=0.01), progress=False)
    assert res.passed is False and res.n_perm == 99 and res.n_perm_done == 0
    assert res.p_value is None and res.perm_values is None and res.early_stopped is False
    assert res.reason.startswith("Gate 2 mit n=99 Permutationen nicht bestehbar (min. p = 0.0100")
    assert "100 Permutationen" in res.reason and res.reason.isascii()
    assert res.metrics["min_p"] == 0.01
    assert gates._min_perms(0.01) == 100 and gates._min_perms(0.05) == 20 and gates._min_perms(0.9) == 1


def _expected_stop(full, real, n, chunk, alpha):
    for b1 in range(chunk, n, chunk):
        hits = int(np.count_nonzero(full[:b1] >= real))
        if (1.0 + hits) / (1.0 + n) >= alpha:
            return b1, hits
    return n, int(np.count_nonzero(full >= real))


EARLY = dict(n_bars=600, seed=2, perm2=39, alpha=0.2, chunk=5)


def _early_case(workers):
    dev = _bars(EARLY["n_bars"], EARLY["seed"])
    cfg = _cfg(perm2=EARLY["perm2"], alpha=EARLY["alpha"], chunk=EARLY["chunk"], workers=workers)
    return dev, cfg


def test_gate2_early_stop_blockwise_deterministic():
    dev, cfg = _early_case(1)
    n, chunk, alpha = EARLY["perm2"], EARLY["chunk"], EARLY["alpha"]
    full = gate2(dev, "tsmom", _cfg(perm2=n, alpha=alpha, chunk=n), progress=False)  # 1 Block
    assert full.early_stopped is False and full.n_perm_done == n
    real = full.metrics["real"]
    stop, hits = _expected_stop(full.perm_values, real, n, chunk, alpha)
    assert stop < n, "Testfall muss frueh abbrechen"
    calls = []
    res = gate2(dev, "tsmom", cfg, progress=lambda d, nn, el: calls.append((d, nn)))
    assert res.early_stopped is True and res.passed is False
    assert res.n_perm_done == stop and stop % chunk == 0
    assert np.array_equal(res.perm_values, full.perm_values[:stop])
    assert res.p_value == (1.0 + hits) / (1.0 + n) >= alpha
    assert res.metrics["hits"] == hits and res.metrics["n_perm_done"] == stop
    assert res.reason.startswith("p >= %.4f nach %d von %d Permutationen - nicht mehr bestehbar" % (res.p_value, stop, n))
    assert calls == [(d, n) for d in range(chunk, stop + 1, chunk)]
    # untere Schranke: das volle p ist mindestens so gross
    assert full.p_value >= res.p_value


def test_gate2_last_partial_block_and_no_early_stop_when_passing():
    dev = _bars(1500, 1, 1.0)
    calls = []
    res = gate2(dev, "tsmom", _cfg(perm2=23, alpha=0.1, chunk=5), progress=lambda d, n, el: calls.append(d))
    assert calls == [5, 10, 15, 20, 23]
    assert res.passed is True and res.n_perm_done == 23 and not res.early_stopped


# ---------------------------------------------------------------------------
# Gate 2: Parallel (spawn-Pool) == seriell, sauberes Schliessen
# ---------------------------------------------------------------------------
def test_gate2_workers_1_equals_2_bitwise():
    dev = _bars(700, 6, 0.5)
    r1 = gate2(dev, "ema_cross", _cfg(perm2=8, alpha=0.5, chunk=4, workers=1), progress=False)
    r2 = gate2(dev, "ema_cross", _cfg(perm2=8, alpha=0.5, chunk=4, workers=2), progress=False)
    assert r1.n_perm_done == r2.n_perm_done == 8
    assert np.array_equal(r1.perm_values, r2.perm_values)
    assert r1.p_value == r2.p_value and r1.metrics == r2.metrics and r1.reason == r2.reason
    assert multiprocessing.active_children() == []


def test_gate2_early_stop_same_blocks_workers_1_and_2():
    dev, cfg1 = _early_case(1)
    r1 = gate2(dev, "tsmom", cfg1, progress=False)
    dev, cfg2 = _early_case(2)
    calls = []
    r2 = gate2(dev, "tsmom", cfg2, progress=lambda d, n, el: calls.append(d))
    assert r1.early_stopped and r2.early_stopped
    assert r1.n_perm_done == r2.n_perm_done and calls[-1] == r2.n_perm_done
    assert np.array_equal(r1.perm_values, r2.perm_values) and r1.p_value == r2.p_value
    assert r1.reason == r2.reason
    assert multiprocessing.active_children() == []


@pytest.mark.parametrize("workers", [1, 2])
def test_gate2_worker_exception_propagates_and_pool_closed(workers):
    dev = _bars(600, 1)
    with pytest.raises(RuntimeError, match="boom in Permutation"):
        gate2(dev, BOOM, _cfg(perm2=8, alpha=0.5, chunk=8, workers=workers), progress=False)
    assert multiprocessing.active_children() == []


def test_gate2_keyboard_interrupt_closes_pool():
    dev = _bars(600, 1)

    def interrupt(done, n, elapsed):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        gate2(dev, "tsmom", _cfg(perm2=12, alpha=0.5, chunk=4, workers=2), progress=interrupt)
    assert multiprocessing.active_children() == []


def test_effective_workers():
    assert gates._effective_workers(4, 1000, 50) == 4
    assert gates._effective_workers(8, 3, 50) == 3
    assert gates._effective_workers(8, 100, 2) == 2
    assert gates._effective_workers(1, 100, 50) == 1


# ---------------------------------------------------------------------------
# Fortschritt
# ---------------------------------------------------------------------------
def test_gate2_default_progress_on_stderr(capsys):
    gate2(_bars(600, 2), "tsmom", _cfg(perm2=10, alpha=0.5, chunk=5), progress=None)
    err = capsys.readouterr().err
    lines = [l for l in err.splitlines() if l.startswith("Gate 2:")]
    assert len(lines) == 2 and err.isascii()
    assert re.match(r"^Gate 2: 5/10 Permutationen \(tsmom\), \d+\.\d s, Rest ca\. .+$", lines[0])
    assert re.match(r"^Gate 2: 10/10 Permutationen \(tsmom\), \d+\.\d s, Rest ca\. 0 s$", lines[1])


def test_gate2_progress_off_and_invalid(capsys):
    gate2(_bars(600, 2), "tsmom", _cfg(perm2=6, alpha=0.5, chunk=3), progress=False)
    assert capsys.readouterr().err == ""
    with pytest.raises(ValueError):
        gate2(_bars(600, 2), "tsmom", _cfg(perm2=6, alpha=0.5), progress="ja")


def test_fmt_duration():
    assert gates._fmt_duration(12.34, 1) == "12.3 s"
    assert gates._fmt_duration(42) == "42 s"
    assert gates._fmt_duration(70) == "1 min 10 s"
    assert gates._fmt_duration(3725) == "1 h 02 min"
    assert gates._fmt_duration(-1) == "0 s"


# ---------------------------------------------------------------------------
# Gate 1 + 2
# ---------------------------------------------------------------------------
def test_run_gates_stops_after_gate1_failure(monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("Gate 2 darf nach Gate-1-Durchfall nicht laufen")

    monkeypatch.setattr(gates, "gate2", forbidden)
    res = run_gates_1_2(_bars(1500, 1, None), "tsmom", _cfg())
    assert len(res) == 1 and res[0].gate == 1 and res[0].passed is False and res[0].reason


def test_run_gates_gate2_after_gate1_pass():
    dev = _bars(3000, 7, 0.5)
    cfg = _cfg(perm2=19, alpha=0.1)
    res = run_gates_1_2(dev, "tsmom", cfg, progress=False)
    assert [r.gate for r in res] == [1, 2]
    g1, g2 = res
    assert g1.passed is True
    assert g2.metrics["real"] == g1.metrics["value_at"] == g1.sweep.value_at
    assert g2.chosen_params == g1.chosen_params
    alone = gate2(dev, "tsmom", cfg, progress=False)
    assert np.array_equal(alone.perm_values, g2.perm_values) and alone.p_value == g2.p_value
    assert g2.passed is True and g2.p_value == pytest.approx(0.05)


# ---- Review 4a: K1 p-Anzeige rundet nie ueber die Grenze, K2 SPEC-Warnung, K3 Seed, K4 Plant mit alpha 0.01
def test_format_p_never_rounds_across_alpha():
    from strategy_desk.gates import format_p
    p = 10 / 1001  # 0.00999 < 0.01 -> bestanden
    txt = format_p(p, 0.01)
    assert txt != "0.0100" and float(txt) < 0.01
    assert format_p(0.0123, 0.01) == "0.0123"
    assert format_p(12 / 1001, 0.01) == "0.0120"


def test_spec_warnings():
    from strategy_desk.config import Config
    from strategy_desk.gates import spec_warnings
    cfg = Config()
    assert spec_warnings(cfg) == []
    cfg.perm2 = 1
    cfg.gates.g2_alpha = 0.6
    w = spec_warnings(cfg)
    assert len(w) == 2 and "0.6" in w[0] and "1 Permutationen" in w[1]


def test_negative_seed_rejected_in_config():
    import argparse
    from strategy_desk.config import config_from_args
    with pytest.raises(ValueError):
        config_from_args(argparse.Namespace(set=["gates.seed=-1"]))


def test_plant_passes_gate2_with_spec_alpha():
    """SPEC-alpha 0.01: eingepflanzter Trend + tsmom besteht Gate 2 echt (n=199, min p = 0.005)."""
    from strategy_desk import data, gates
    from strategy_desk.config import Config
    df = data.make_synthetic("4h", 3000, seed=3, edge=0.6)
    dev = data.Bars(df, "PLANT", "4h", "synthetic")
    cfg = Config()
    cfg.perm2 = 199
    cfg.gates.g2_alpha = 0.01
    res = gates.gate2(dev, "tsmom", cfg, progress=False)
    assert res.passed and res.p_value < 0.01 and not res.early_stopped
