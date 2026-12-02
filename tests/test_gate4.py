"""Tests fuer Gate 4 (Walk-forward-Permutation) und die Gesamtkette run_gates (SPEC §6, §11;
Vertrag Phase 4b "Gate 4 + Gesamtkette in gates.py").

Datenmengen klein: 4h-Synthetik mit kleinem train_days / wf_step_days ueber die Config
(Standard hier: train_days=120, wf_step_days=15, wf_min_days=60 -> 6 Folds, 90 Tage OOS).

Null-Test (Begruendung wie Gate 2): make_synthetic(edge=None) hat i.i.d. Bars ohne Gaps.
Die Permutation ab D erzeugt deshalb (bei gleichem echten Praefix) Reihen mit exakt
derselben Verteilung wie die echte Reihe; der Walk-forward-Wert ist eine feste Funktion
der Reihe, also ist der Rang des echten Werts unter {real, perm_1..perm_n} gleichverteilt
(Gleichstand konservativ) und P(p <= k/(n+1)) <= k/(n+1). Mit alpha 0.05 ist die Zahl
der Falsch-Positiven ueber N Seeds hoechstens Binomial(N, 0.05)-verteilt.
"""
from __future__ import annotations

import multiprocessing
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from strategy_desk import engine, gates, metrics, permute, walkforward
from strategy_desk.config import Config, tf_hours
from strategy_desk.data import COLUMNS, Bars, make_synthetic
from strategy_desk.gates import GateResult, gate4, run_gates, run_gates_1_2
from strategy_desk.split import dev_bars, split_dev_wf
from strategy_desk.strategies import Template
from strategy_desk.strategies import tsmom as tsmom_mod

pytestmark = pytest.mark.filterwarnings("error")


# ---------------------------------------------------------------------------
# Hilfen
# ---------------------------------------------------------------------------
def _full(n=1260, seed=1, edge=None, tf="4h"):
    return Bars(make_synthetic(tf, n, seed, edge), "SYN", tf, "synthetic")


def _cfg(perm4=9, chunk=None, workers=1, objective="pf", seed4=54321, train_days=120, step=15,
         wf_min=60, alpha_short=None, alpha_long=None, perm2=None, g2_alpha=None):
    cfg = Config()
    cfg.train_days = train_days
    cfg.gates.wf_step_days = step
    cfg.gates.wf_min_days = wf_min
    cfg.perm4 = perm4
    cfg.workers = workers
    cfg.engine.objective = objective
    cfg.gates.chunk_size = perm4 if chunk is None else chunk
    cfg.gates.seed4 = seed4
    if alpha_short is not None:
        cfg.gates.g4_alpha_short = alpha_short
    if alpha_long is not None:
        cfg.gates.g4_alpha_long = alpha_long
    if perm2 is not None:
        cfg.perm2 = perm2
    if g2_alpha is not None:
        cfg.gates.g2_alpha = g2_alpha
    return cfg.validate()


def _case(n=1260, seed=1, edge=None, tf="4h", **kw):
    full = _full(n, seed, edge, tf)
    cfg = _cfg(**kw)
    sp = split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
    return full, sp, cfg


def _bits(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64)).view(np.int64)


def ref_fold_bounds(times, D, train_days, step_days, last_min_frac, bar):
    """Fold-Grenzen direkt aus dem Vertragstext (zeitbasiert, letzte Fold >= frac * Schritt)."""
    times = pd.DatetimeIndex(times)
    n = len(times)
    folds, b = [], int(D)
    while b < n:
        e = int(times.searchsorted(times[b] + pd.Timedelta(days=step_days), side="left"))
        a = int(times.searchsorted(times[b] - pd.Timedelta(days=train_days), side="left"))
        folds.append((a, b, e))
        b = e
    a, b, e = folds[-1]
    dropped = (times[e - 1] - times[b] + bar) / pd.Timedelta(days=1) < last_min_frac * step_days
    if dropped:
        folds.pop()
    return folds, dropped


def ref_oos_days(full, D, cfg):
    bar = pd.Timedelta(hours=tf_hours(full.tf))
    folds, _ = ref_fold_bounds(full.df.index, D, cfg.train_days, cfg.gates.wf_step_days,
                               cfg.gates.wf_last_fold_min_frac, bar)
    times = full.df.index
    return (times[folds[-1][2] - 1] - times[D] + bar) / pd.Timedelta(days=1)


def _seed_fake(values_by_index, seed4):
    """Fake fuer walkforward.walkforward_value: Wert je Permutationsindex (aus perm.meta["seed"])."""
    def fake(bars, D, template, cfg):
        assert bars.meta.get("role") == "perm" and bars.meta.get("start") == D
        return float(values_by_index(bars.meta["seed"] - seed4))
    return fake


def _forbidden(*a, **k):
    raise AssertionError("darf nicht gerechnet werden")


BOOM4_SEED = 54321 + 3


def _boom4_positions(bars, params):
    """tsmom, aber Gate-4-Permutation mit Seed BOOM4_SEED wirft (Fehler im Worker simulieren)."""
    if bars.meta.get("role") == "perm" and bars.meta.get("seed") == BOOM4_SEED:
        raise RuntimeError("boom in WF-Permutation %d" % BOOM4_SEED)
    return tsmom_mod.positions(bars, params)


# Modulebene -> per Referenz picklebar (spawn-Worker importieren dieses Modul)
BOOM4 = Template(name="boom4_test", axes={"n": (5, 10, 20)}, defaults={"n": 10}, positions=_boom4_positions)


# ---------------------------------------------------------------------------
# Permutation ab D, Praefix bitgenau echt
# ---------------------------------------------------------------------------
def test_gate4_permutes_only_wf_range_prefix_bitwise_real(monkeypatch):
    full, sp, cfg = _case(perm4=4, alpha_short=0.5)
    D = sp.dev_end
    before = full.df.copy(deep=True)
    calls = []
    real_permute = permute.permute_bars

    def spy(bars, start, seed):
        out = real_permute(bars, start, seed)
        calls.append((bars, start, seed, out))
        return out

    monkeypatch.setattr(permute, "permute_bars", spy)
    res = gate4(full, sp, "tsmom", cfg, progress=False)
    assert res.gate == 4 and res.name == "WF-Permutation" and res.n_perm_done == 4
    assert [c[1] for c in calls] == [D] * 4
    assert [c[2] for c in calls] == [permute.perm_seed(cfg.gates.seed4, i) for i in range(4)]
    for src, _, _, perm in calls:
        assert len(src) == len(full) and src.df.index.equals(full.df.index)
        assert perm.df.index.equals(full.df.index)
        for col in COLUMNS:
            a, b = perm.df[col].to_numpy(), full.df[col].to_numpy()
            assert np.array_equal(_bits(a[:D]), _bits(b[:D])), col   # Entwicklungsfenster bitgenau echt
        assert not np.array_equal(perm.close[D:], full.close[D:])     # WF-Bereich permutiert
        assert perm.close[-1] == pytest.approx(full.close[-1], rel=1e-12)  # Endpreis invariant
    pd.testing.assert_frame_equal(full.df, before)  # echte Daten unveraendert


def test_gate4_fold0_choice_identical_on_permutation():
    """Fold 0 trainiert nur auf Bars <= D-1 -> Wahl auf jeder Permutation wie auf den echten Daten."""
    full, sp, cfg = _case(seed=2, edge=0.3)
    D = sp.dev_end
    real = walkforward.run_walkforward(full, D, "tsmom", cfg)
    changed = 0
    for i in range(3):
        perm = permute.permute_bars(full, D, permute.perm_seed(cfg.gates.seed4, i))
        wf = walkforward.run_walkforward(perm, D, "tsmom", cfg)
        assert len(wf.folds) == len(real.folds)
        assert wf.folds[0].chosen_idx == real.folds[0].chosen_idx
        assert [(f.a, f.b, f.e) for f in wf.folds] == [(f.a, f.b, f.e) for f in real.folds]
        changed += wf.value != real.value
    assert changed == 3


# ---------------------------------------------------------------------------
# p-Wert gegen eigene Rechnung
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("objective", ["pf", "sharpe"])
def test_gate4_p_value_matches_own_computation(objective):
    full, sp, cfg = _case(seed=4, edge=0.3, perm4=6, alpha_short=0.5, objective=objective)
    D = sp.dev_end
    res = gate4(full, sp, "tsmom", cfg, progress=False)
    wf = walkforward.run_walkforward(full, D, "tsmom", cfg)
    real = walkforward.walkforward_value(full, D, "tsmom", cfg)
    assert real == wf.value
    expected = np.array([
        walkforward.walkforward_value(permute.permute_bars(full, D, permute.perm_seed(cfg.gates.seed4, i)),
                                      D, "tsmom", cfg)
        for i in range(6)
    ])
    k = int(np.count_nonzero(expected >= real))
    assert res.metrics["real"] == real
    assert res.perm_values.dtype == np.float64 and np.array_equal(res.perm_values, expected)
    assert res.p_value == (1.0 + k) / (1.0 + 6) == metrics.p_value(real, expected)
    assert res.metrics["hits"] == k and res.metrics["p_value"] == res.p_value
    assert res.passed == (res.p_value < 0.5) and res.early_stopped is False
    assert res.n_perm == res.n_perm_done == 6
    assert res.metrics["alpha"] == 0.5 and res.metrics["objective"] == objective
    assert res.metrics["min_p"] == 1.0 / 7.0
    assert res.metrics["perm_max"] == expected.max()
    assert res.metrics["perm_mean"] == pytest.approx(expected.mean())
    assert res.metrics["perm_std"] == pytest.approx(expected.std(ddof=1))
    # real selbst berechnet -> wf und chosen_params (letzte Fold) gesetzt
    assert res.wf is not None and res.wf.value == real
    assert res.chosen_params == wf.folds[-1].params
    assert res.sweep is None and res.seconds >= 0.0
    # realer Wert uebergeben (wie aus Gate 3): gleiche Permutationen, gleiches p
    given = gate4(full, sp, "tsmom", cfg, real_value=real, progress=False)
    assert np.array_equal(given.perm_values, res.perm_values) and given.p_value == res.p_value
    assert given.wf is None and given.chosen_params is None
    assert given.metrics == res.metrics


def test_gate4_real_value_extremes_and_nan():
    full, sp, cfg = _case(perm4=5, alpha_short=0.5)  # ein Block (chunk = perm4)
    hi = gate4(full, sp, "tsmom", cfg, real_value=1e9, progress=False)
    assert hi.metrics["hits"] == 0 and hi.p_value == 1.0 / 6.0 and hi.passed is True and hi.reason == ""
    lo = gate4(full, sp, "tsmom", cfg, real_value=-1e9, progress=False)
    assert lo.metrics["hits"] == 5 and lo.p_value == 1.0 and lo.early_stopped is False
    assert lo.passed is False and lo.reason.isascii() and lo.reason.startswith("p = 1.0000 >= alpha 0.5 (")
    with pytest.raises(ValueError):
        gate4(full, sp, "tsmom", cfg, real_value=float("nan"), progress=False)


def test_gate4_deterministic_and_own_seed():
    full, sp, cfg = _case(perm4=4, alpha_short=0.5)
    a = gate4(full, sp, "tsmom", cfg, progress=False)
    b = gate4(full, sp, "tsmom", _cfg(perm4=4, alpha_short=0.5), progress=False)
    assert np.array_equal(a.perm_values, b.perm_values) and a.p_value == b.p_value
    other_g2_seed = _cfg(perm4=4, alpha_short=0.5)
    other_g2_seed.gates.seed = 999  # Gate-2-Seed hat keinen Einfluss auf Gate 4
    c = gate4(full, sp, "tsmom", other_g2_seed, progress=False)
    assert np.array_equal(a.perm_values, c.perm_values)
    d = gate4(full, sp, "tsmom", _cfg(perm4=4, alpha_short=0.5, seed4=777), progress=False)
    assert not np.array_equal(a.perm_values, d.perm_values)


# ---------------------------------------------------------------------------
# alpha nach OOS-Spanne (Grenzfall 730 Tage)
# ---------------------------------------------------------------------------
def _alpha_case(n_bars, perm4):
    """1d-Bars, train_days 60 -> D = 60; wf_step_days 73 -> 10 Folds = genau 730 Tage bei 790 Bars."""
    full = _full(n_bars, 5, None, tf="1d")
    cfg = _cfg(perm4=perm4, chunk=perm4, train_days=60, step=73, wf_min=60)
    sp = split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
    assert sp.dev_end == 60
    return full, sp, cfg


@pytest.mark.parametrize("n_bars, oos_days, alpha, passed", [(790, 730.0, 0.01, False), (789, 729.0, 0.05, True)])
def test_gate4_alpha_switch_at_730_days(monkeypatch, n_bars, oos_days, alpha, passed):
    full, sp, cfg = _alpha_case(n_bars, perm4=199)
    seed4 = cfg.gates.seed4
    # 3 Treffer -> p = 4/200 = 0.02: bei 729 Tagen (alpha 0.05) bestanden, bei 730 (alpha 0.01) nicht
    monkeypatch.setattr(walkforward, "walkforward_value", _seed_fake(lambda i: 2.0 if i < 3 else 0.0, seed4))
    res = gate4(full, sp, "tsmom", cfg, real_value=1.0, progress=False)
    assert res.metrics["oos_days"] == oos_days == ref_oos_days(full, sp.dev_end, cfg)
    assert res.metrics["alpha"] == alpha and res.metrics["long_oos_days"] == 730
    assert res.p_value == 4.0 / 200.0 and res.metrics["hits"] == 3 and res.n_perm_done == 199
    assert res.passed is passed
    if passed:
        assert res.reason == ""
    else:
        assert res.reason == ("p = 0.0200 >= alpha 0.01 (OOS 730.0 Tage >= 730.0; 3 von 199 Permutationen "
                              ">= realer WF-Wert 1.0000)")
    assert gates.g4_alpha(oos_days, cfg.gates) == alpha
    assert gates.oos_span_days(full, sp.dev_end, cfg) == oos_days


def test_gate4_alpha_boundary_decides_unpassable(monkeypatch):
    """n = 50: min. p = 1/51 ~ 0.0196 -> bei 730 Tagen (alpha 0.01) unbestehbar, bei 729 nicht."""
    seed4 = Config().gates.seed4
    monkeypatch.setattr(walkforward, "walkforward_value", _seed_fake(lambda i: 0.0, seed4))
    full, sp, cfg = _alpha_case(790, perm4=50)
    long = gate4(full, sp, "tsmom", cfg, real_value=1.0, progress=False)
    assert long.passed is False and long.n_perm_done == 0 and long.perm_values is None
    assert long.reason == ("Gate 4 mit n=50 Permutationen nicht bestehbar (min. p = 0.0196 >= alpha 0.01, "
                           "OOS 730.0 Tage >= 730.0; mindestens 100 Permutationen noetig)")
    full, sp, cfg = _alpha_case(789, perm4=50)
    short = gate4(full, sp, "tsmom", cfg, real_value=1.0, progress=False)
    assert short.passed is True and short.n_perm_done == 50 and short.p_value == 1.0 / 51.0


def test_gate4_oos_days_with_dropped_last_fold():
    """Letzte Fold < 1/3 Schritt wird verworfen und zaehlt nicht zur OOS-Spanne."""
    cfg = _cfg(perm4=19)  # alpha 0.05 bei OOS < 730 -> unbestehbar, nur oos_days wird bestimmt
    for wf_days, expected in ((93, 90.0), (97, 97.0), (90, 90.0)):
        full = _full(720 + 6 * wf_days, 3)
        sp = split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
        res = gate4(full, sp, "tsmom", cfg, progress=False)
        assert res.metrics["oos_days"] == expected == ref_oos_days(full, sp.dev_end, cfg)
        folds, dropped = walkforward.fold_bounds(full.df.index, sp.dev_end, cfg.train_days, cfg.gates.wf_step_days,
                                                 cfg.gates.wf_last_fold_min_frac, 4.0)
        assert bool(dropped) == (wf_days == 93) and len(folds) == (6 if wf_days != 97 else 7)
        assert "OOS %.1f Tage < 730.0" % expected in res.reason


# ---------------------------------------------------------------------------
# Unbestehbar-Vorabpruefung, frueher Abbruch
# ---------------------------------------------------------------------------
def test_gate4_unpassable_precheck_does_no_work(monkeypatch):
    for mod, name in ((permute, "permute_bars"), (engine, "returns_matrix"),
                      (walkforward, "walkforward_value"), (walkforward, "run_walkforward")):
        monkeypatch.setattr(mod, name, _forbidden)
    full, sp, cfg = _case(perm4=19)  # OOS 90 Tage -> alpha 0.05, min. p = 1/20 = 0.05
    res = gate4(full, sp, "tsmom", cfg, progress=False)
    assert res.gate == 4 and res.passed is False and res.n_perm == 19 and res.n_perm_done == 0
    assert res.p_value is None and res.perm_values is None and res.early_stopped is False
    assert res.reason == ("Gate 4 mit n=19 Permutationen nicht bestehbar (min. p = 0.0500 >= alpha 0.05, "
                          "OOS 90.0 Tage < 730.0; mindestens 20 Permutationen noetig)")
    assert res.metrics["min_p"] == 0.05 and res.metrics["alpha"] == 0.05 and res.metrics["oos_days"] == 90.0
    assert res.metrics["real"] is None and res.metrics["hits"] is None


def test_gate4_early_stop_blockwise_with_fake_values(monkeypatch):
    full, sp, cfg = _case(perm4=39, chunk=5, alpha_short=0.2)
    seed4 = cfg.gates.seed4
    # Treffer bei jedem dritten Index: nach 20 Permutationen 7 Treffer -> (1+7)/40 = 0.2 >= alpha
    monkeypatch.setattr(walkforward, "walkforward_value", _seed_fake(lambda i: 2.0 if i % 3 == 0 else 0.5, seed4))
    calls = []
    res = gate4(full, sp, "tsmom", cfg, real_value=1.0, progress=lambda d, n, el: calls.append((d, n)))
    assert calls == [(5, 39), (10, 39), (15, 39), (20, 39)]
    assert res.early_stopped is True and res.passed is False and res.n_perm_done == 20
    assert np.array_equal(res.perm_values, [2.0 if i % 3 == 0 else 0.5 for i in range(20)])
    assert res.p_value == 8.0 / 40.0 and res.metrics["hits"] == 7
    assert res.reason == ("p >= 0.2000 nach 20 von 39 Permutationen - nicht mehr bestehbar (alpha 0.2, "
                          "OOS 90.0 Tage < 730.0; 7 Permutationen >= realer WF-Wert 1.0000)")


def _expected_stop(values, real, n, chunk, alpha):
    for b1 in range(chunk, n, chunk):
        hits = int(np.count_nonzero(values[:b1] >= real))
        if (1.0 + hits) / (1.0 + n) >= alpha:
            return b1, hits
    return n, int(np.count_nonzero(values >= real))


EARLY = dict(n=1260, seed=3, perm4=19, chunk=4, alpha_short=0.35)


def test_gate4_early_stop_real_chain_matches_full_run():
    full, sp, _ = _case(n=EARLY["n"], seed=EARLY["seed"])
    n, chunk, alpha = EARLY["perm4"], EARLY["chunk"], EARLY["alpha_short"]
    whole = gate4(full, sp, "tsmom", _cfg(perm4=n, chunk=n, alpha_short=alpha), progress=False)
    assert whole.early_stopped is False and whole.n_perm_done == n
    stop, hits = _expected_stop(whole.perm_values, whole.metrics["real"], n, chunk, alpha)
    assert stop < n, "Testfall muss frueh abbrechen"
    res = gate4(full, sp, "tsmom", _cfg(perm4=n, chunk=chunk, alpha_short=alpha), progress=False)
    assert res.early_stopped is True and res.n_perm_done == stop and stop % chunk == 0
    assert np.array_equal(res.perm_values, whole.perm_values[:stop])
    assert res.p_value == (1.0 + hits) / (1.0 + n) >= alpha and whole.p_value >= res.p_value


# ---------------------------------------------------------------------------
# Parallel (spawn-Pool) == seriell, sauberes Schliessen
# ---------------------------------------------------------------------------
def test_gate4_workers_1_equals_2_bitwise():
    full, sp, _ = _case(seed=6, edge=0.3)
    r1 = gate4(full, sp, "ema_cross", _cfg(perm4=6, chunk=3, alpha_short=0.5, workers=1), progress=False)
    r2 = gate4(full, sp, "ema_cross", _cfg(perm4=6, chunk=3, alpha_short=0.5, workers=2), progress=False)
    assert r1.n_perm_done == r2.n_perm_done == 6
    assert np.array_equal(_bits(r1.perm_values), _bits(r2.perm_values))
    assert r1.p_value == r2.p_value and r1.metrics == r2.metrics and r1.reason == r2.reason
    assert multiprocessing.active_children() == []


def test_gate4_early_stop_same_blocks_workers_1_and_2():
    full, sp, _ = _case(n=EARLY["n"], seed=EARLY["seed"])
    kw = dict(perm4=EARLY["perm4"], chunk=EARLY["chunk"], alpha_short=EARLY["alpha_short"])
    r1 = gate4(full, sp, "tsmom", _cfg(workers=1, **kw), progress=False)
    calls = []
    r2 = gate4(full, sp, "tsmom", _cfg(workers=2, **kw), progress=lambda d, n, el: calls.append(d))
    assert r1.early_stopped and r2.early_stopped and r1.n_perm_done == r2.n_perm_done == calls[-1]
    assert np.array_equal(_bits(r1.perm_values), _bits(r2.perm_values)) and r1.p_value == r2.p_value
    assert r1.reason == r2.reason
    assert multiprocessing.active_children() == []


@pytest.mark.parametrize("workers", [1, 2])
def test_gate4_worker_exception_propagates_and_pool_closed(workers):
    full, sp, cfg = _case(perm4=6, chunk=6, alpha_short=0.5, workers=workers)
    with pytest.raises(RuntimeError, match="boom in WF-Permutation"):
        gate4(full, sp, BOOM4, cfg, progress=False)
    assert multiprocessing.active_children() == []


def test_gate4_keyboard_interrupt_closes_pool():
    full, sp, cfg = _case(perm4=8, chunk=4, alpha_short=0.5, workers=2)

    def interrupt(done, n, elapsed):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        gate4(full, sp, "tsmom", cfg, progress=interrupt)
    assert multiprocessing.active_children() == []


def test_wf_worker_state_needs_initializer():
    saved = gates._WF_WORKER_STATE
    gates._WF_WORKER_STATE = None
    try:
        with pytest.raises(RuntimeError, match="Gate 4: Worker nicht initialisiert"):
            gates._wf_perm_value(1)
    finally:
        gates._WF_WORKER_STATE = saved


# ---------------------------------------------------------------------------
# Plant / Null (SPEC §11 sinngemaess fuer Gate 4)
# ---------------------------------------------------------------------------
PLANT = dict(n=2520, train_days=240, step=30, perm4=24)  # 180 Tage OOS -> alpha 0.05, min. p 0.04


@pytest.mark.parametrize("seed", [1, 2])
def test_gate4_plant_trend_passes(seed):
    full, sp, cfg = _case(n=PLANT["n"], seed=seed, edge=0.8, train_days=PLANT["train_days"], step=PLANT["step"],
                          perm4=PLANT["perm4"], chunk=8)
    res = gate4(full, sp, "tsmom", cfg, progress=False)
    assert res.metrics["oos_days"] == 180.0 and res.metrics["alpha"] == 0.05
    assert res.passed is True and res.reason == "" and res.p_value < 0.05
    assert res.metrics["hits"] == 0 and (res.perm_values < res.metrics["real"]).all()


def test_gate4_null_not_systematically_small():
    """Zufallsmarkt, 8 Seeds, ohne fruehen Abbruch (exakte p): Falsch-Positive hoechstens
    Binomial(8, 0.05) (P(>= 3) ~ 0.6 %), Mittel der p nahe 0.5 statt nahe 0."""
    ps = []
    for seed in range(1, 9):
        full, sp, cfg = _case(n=PLANT["n"], seed=seed, edge=None, train_days=PLANT["train_days"],
                              step=PLANT["step"], perm4=PLANT["perm4"])
        res = gate4(full, sp, "tsmom", cfg, progress=False)
        assert res.early_stopped is False and res.n_perm_done == PLANT["perm4"]
        ps.append(res.p_value)
        if not res.passed:
            assert res.reason.isascii() and res.reason.startswith("p = ")
    assert sum(p < 0.05 for p in ps) <= 2, ps
    assert float(np.mean(ps)) >= 0.3, ps


# ---------------------------------------------------------------------------
# Fortschritt, Eingaben
# ---------------------------------------------------------------------------
def test_gate4_default_progress_on_stderr(capsys):
    full, sp, cfg = _case(perm4=4, chunk=2, alpha_short=0.5)
    gate4(full, sp, "tsmom", cfg, real_value=1e9, progress=None)
    err = capsys.readouterr().err
    lines = [l for l in err.splitlines() if l.strip()]
    assert len(lines) == 2 and err.isascii()
    assert re.match(r"^Gate 4: 2/4 Permutationen \(tsmom\), \d+\.\d s, Rest ca\. .+$", lines[0])
    assert re.match(r"^Gate 4: 4/4 Permutationen \(tsmom\), \d+\.\d s, Rest ca\. 0 s$", lines[1])
    gate4(full, sp, "tsmom", cfg, real_value=1e9, progress=False)
    assert capsys.readouterr().err == ""
    with pytest.raises(ValueError, match="Gate 4: progress"):
        gate4(full, sp, "tsmom", cfg, real_value=1e9, progress="ja")


def test_gate4_input_validation():
    full, sp, cfg = _case(perm4=5, alpha_short=0.5)
    for attr, value in (("perm4", 0), ("workers", 0)):
        bad = _cfg(perm4=5, alpha_short=0.5)
        setattr(bad, attr, value)
        with pytest.raises(ValueError):
            gate4(full, sp, "tsmom", bad, real_value=1.0, progress=False)
    for attr, value in (("g4_alpha_short", 1.5), ("g4_alpha_long", 0.0), ("chunk_size", 0),
                        ("g4_long_oos_days", 0)):
        bad = _cfg(perm4=5, alpha_short=0.5)
        setattr(bad.gates, attr, value)
        with pytest.raises(ValueError):
            gate4(full, sp, "tsmom", bad, real_value=1.0, progress=False)
    # Split passt nicht zu den Bars
    other = _full(1300, 1)
    with pytest.raises(ValueError, match="Split"):
        gate4(other, sp, "tsmom", cfg, real_value=1.0, progress=False)
    shifted = Bars(make_synthetic("4h", 1260, 1, None, start="2020-01-01"), "SYN", "4h", "synthetic")
    with pytest.raises(ValueError, match="Split"):
        gate4(shifted, sp, "tsmom", cfg, real_value=1.0, progress=False)


def test_spec_warnings_g4_reexported():
    cfg = Config()
    assert gates.spec_warnings_g4(cfg) == [] and gates.SPEC_PERM4 == 200
    cfg.perm4 = 50
    assert gates.spec_warnings_g4(cfg) == ["nur 50 Gate-4-Permutationen (SPEC: >= 200)"]


# ---------------------------------------------------------------------------
# Gesamtkette run_gates
# ---------------------------------------------------------------------------
def _install_fakes(monkeypatch, fail_at, log):
    """gate1/gate2/gate3/gate4 durch Fakes ersetzen; fail_at = erstes durchfallendes Gate (oder None)."""
    def make(num):
        def fake(*args, **kw):
            log.append((num, args, kw))
            passed = fail_at != num
            extra = {}
            if num == 1:
                extra = {"sweep": SimpleNamespace(value_at=1.23), "chosen_params": {"n": 5}}
            if num == 3:
                extra = {"wf": SimpleNamespace(value=1.37), "chosen_params": {"n": 10}}
            return GateResult(gate=num, name="fake%d" % num, passed=passed,
                              reason="" if passed else "fake-Durchfall %d" % num, **extra)
        return fake

    monkeypatch.setattr(gates, "gate1", make(1))
    monkeypatch.setattr(gates, "gate2", make(2))
    monkeypatch.setattr(walkforward, "gate3", make(3))
    monkeypatch.setattr(gates, "gate4", make(4))


@pytest.mark.parametrize("fail_at, expected", [(1, [1]), (2, [1, 2]), (3, [1, 2, 3]), (4, [1, 2, 3, 4]),
                                                (None, [1, 2, 3, 4])])
def test_run_gates_order_and_stop_at_first_failure(monkeypatch, fail_at, expected):
    full, sp, cfg = _case()
    log = []
    _install_fakes(monkeypatch, fail_at, log)
    progress = lambda d, n, el: None  # noqa: E731
    res = run_gates(full, sp, "tsmom", cfg, progress=progress)
    assert [r.gate for r in res] == expected == [entry[0] for entry in log]
    assert [r.passed for r in res] == [r.gate != fail_at for r in res]
    D = sp.dev_end
    for num, args, kw in log:
        if num in (1, 2):   # Gate 1 + 2 nur auf dem Entwicklungsfenster: (dev, template, cfg)
            dev = args[0]
            assert len(dev) == D and dev is not full
            pd.testing.assert_frame_equal(dev.df, full.df.iloc[:D])
            assert args[1].name == "tsmom" and args[2] is cfg
        else:               # Gate 3 + 4 auf der vollen Serie: (full, split, template, cfg)
            assert args[0] is full and args[1] is sp
            assert args[2].name == "tsmom" and args[3] is cfg
    by_gate = {num: (args, kw) for num, args, kw in log}
    if 2 in by_gate:
        assert by_gate[2][1]["real_value"] == 1.23 and by_gate[2][1]["progress"] is progress
    if 4 in by_gate:
        assert by_gate[4][1]["real_value"] == 1.37 and by_gate[4][1]["progress"] is progress
        assert res[3].wf is res[2].wf and res[3].chosen_params == {"n": 10}


E2E = dict(n=3480, seed=1, edge=0.5, train_days=400, step=30, perm2=19, g2_alpha=0.1, perm4=24, chunk=25)


def test_run_gates_end_to_end_plant_gate12_unchanged():
    full, sp, cfg = _case(n=E2E["n"], seed=E2E["seed"], edge=E2E["edge"], train_days=E2E["train_days"],
                          step=E2E["step"], perm2=E2E["perm2"], g2_alpha=E2E["g2_alpha"], perm4=E2E["perm4"],
                          chunk=E2E["chunk"])
    res = run_gates(full, sp, "tsmom", cfg, progress=False)
    assert [r.gate for r in res] == [1, 2, 3, 4]
    assert all(r.passed for r in res), [(r.gate, r.reason) for r in res]
    g1, g2, g3, g4 = res
    # Gate 1 + 2 bitgleich zu run_gates_1_2 auf dev_bars (Phase 4a unveraendert)
    ref = run_gates_1_2(dev_bars(full, sp), "tsmom", cfg, progress=False)
    assert [r.gate for r in ref] == [1, 2]
    for a, b in zip(ref, (g1, g2)):
        assert a.metrics == b.metrics and a.reason == b.reason and a.chosen_params == b.chosen_params
    assert np.array_equal(_bits(ref[1].perm_values), _bits(g2.perm_values)) and ref[1].p_value == g2.p_value
    # Gate 4 bekommt real aus Gate 3 und rechnet wie allein
    assert g3.wf is not None and g4.metrics["real"] == g3.wf.value
    assert g4.wf is g3.wf and g4.chosen_params == g3.chosen_params
    assert g4.metrics["oos_days"] == g3.wf.oos_days == ref_oos_days(full, sp.dev_end, cfg)
    alone = gate4(full, sp, "tsmom", cfg, progress=False)
    assert np.array_equal(_bits(alone.perm_values), _bits(g4.perm_values)) and alone.p_value == g4.p_value
    assert alone.metrics == g4.metrics


def test_run_gates_real_gate1_failure_stops(monkeypatch):
    monkeypatch.setattr(walkforward, "gate3", _forbidden)
    monkeypatch.setattr(gates, "gate4", _forbidden)
    full, sp, cfg = _case(n=1260, seed=1, edge=None, perm2=19, g2_alpha=0.1)
    res = run_gates(full, sp, "tsmom", cfg, progress=False)
    assert res[-1].passed is False and len(res) <= 2 and res[-1].reason
