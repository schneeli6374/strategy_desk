"""Black-Box-Tests Phase 4a (SPEC §6, §11; Vertrag Phase 4a), nur aus SPEC und Vertrag.

Geprueft werden permute.py, gates.py und split.py ausschliesslich ueber ihre
Vertrags-API; der Quelltext dieser Module wurde fuer diese Tests NICHT gelesen.
Erwartungswerte stammen aus eigenen Referenzrechnungen mit den fertigen Modulen der
Phasen 1-3 (engine.returns_matrix, sweep.sweep_matrix, metrics.perf_stats).

1. Permutation (SPEC §6 "Permutationsverfahren (exakt)"): eigene Referenz direkt aus
   dem Vertragstext (Log-Preise, default_rng(seed), erst p1 fuer die Gaps, dann p2 fuer
   das Tripel (rh, rl, rc), sequenzieller Neuaufbau) und alle Invarianten.
2. Gate 2: p = (1 + #{perm >= real}) / (1 + n) selbst nachgerechnet (real = value_at
   der Plateau-Wahl, perm_i = dasselbe auf permute_bars(dev, 1, seed + i)), inkl.
   Unbestehbar-Pruefung, deterministischem fruehem Abbruch und workers 1 vs 2.
3. Gate 1: Schwellen gegen perf_stats an der Plateau-Wahl, inkl. "verdaechtig perfekt".
4. Null-Test (SPEC §11): reiner Zufallsmarkt -> keine systematisch kleinen p-Werte.
5. Plant-Test (SPEC §11): eingepflanzter Trend -> Trendfolger besteht Gate 2.
6. Datenaufteilung (split.split_dev_wf / dev_bars): Grenzen, insufficient_data,
   WF-Bereich fuer Gate 1/2 unsichtbar.

Statistische Begruendung Null-Test (siehe test_null_*): make_synthetic(edge=None) hat
i.i.d. Bars (Gap = 0, Tripel (rh, rl, rc) und Volumen je Bar unabhaengig gleichverteilt).
Die Bar-Permutation ab Bar 1 erzeugt daher Reihen mit exakt derselben Verteilung wie
die echte Reihe (Austauschbarkeit). Weil die Permutationen unabhaengig von den Daten
gezogen werden, ist der Rang des echten Werts unter {real, perm_1..perm_n} gleich-
verteilt (Gleichstand zaehlt konservativ fuer die Permutation), also gilt fuer jeden
Lauf P(p <= k/(n+1)) <= k/(n+1) exakt, unabhaengig von Template, Gitter und
Plateau-Wahl. Mit n = 99 und alpha = 0.05 ist die Zahl der Falsch-Positiven ueber N
unabhaengige Seeds hoechstens Binomial(N, 0.05)-verteilt. Der fruehe Abbruch aendert
daran nichts: p_final < alpha impliziert (1 + hits_teil) / (1 + n) < alpha nach jedem
Block, solche Laeufe brechen also nie ab; abgebrochene Laeufe haben p >= alpha.
"""
from __future__ import annotations

import math
import re
import time

import numpy as np
import pandas as pd
import pytest

from strategy_desk import engine, metrics, strategies
from strategy_desk.config import Config
from strategy_desk.data import Bars, make_synthetic
from strategy_desk.net import DataError
from strategy_desk.sweep import sweep_matrix

pytestmark = pytest.mark.filterwarnings("error")

RTOL = 1e-12          # Referenz-Permutation vs. permute_ohlc (nur Float-Rundung erlaubt)
RTOL_VALUE = 1e-9     # Zielwerte auf (bis auf Rundung) gleichen Preisreihen
TF = "4h"
BAR = pd.Timedelta(hours=4)


def _permute():
    return pytest.importorskip("strategy_desk.permute")


def _gates():
    return pytest.importorskip("strategy_desk.gates")


def _split():
    return pytest.importorskip("strategy_desk.split")


# ---------------------------------------------------------------------------
# Daten-Helfer
# ---------------------------------------------------------------------------
def _syn(n, seed, edge=None, start=None):
    """Synthetische 4h-Bars (make_synthetic, Phase 1)."""
    return Bars(make_synthetic(TF, n, seed, edge, start=start), "SYN", TF, "synthetic")


def _index(n, start="2022-01-01"):
    start_ms = int(pd.Timestamp(start, tz="UTC").value // 1_000_000)
    ms = start_ms + np.arange(n, dtype=np.int64) * 4 * 3600 * 1000
    return pd.DatetimeIndex(pd.to_datetime(ms, unit="ms", utc=True), name="t")


def _ohlc(n=400, seed=0):
    """Zufalls-OHLC mit echten Gaps (open != close[i-1]) und Dochten der Laenge 0.

    Aufbau in Log-Preisen: lo[i] = lc[i-1] + gap, lc = lo + rc, lh = lo + max(rc, 0) + wh,
    ll = lo + min(rc, 0) - wl. Bei wh = 0 ist high == max(open, close) bitgenau (strengster
    Fall fuer die Invariante high >= max(open, close)), analog low.
    """
    rng = np.random.default_rng(1000 + seed)
    gap = rng.normal(0.0, 0.002, n)
    rc = rng.normal(0.0, 0.01, n)
    wh = np.abs(rng.normal(0.0, 0.003, n))
    wl = np.abs(rng.normal(0.0, 0.003, n))
    wh[::7] = 0.0
    wl[::5] = 0.0
    lo = np.empty(n)
    prev = math.log(20000.0)
    for i in range(n):
        lo[i] = prev + gap[i]
        prev = lo[i] + rc[i]
    lc = lo + rc
    o = np.exp(lo)
    c = np.exp(lc)
    h = np.exp(lo + (np.maximum(rc, 0.0) + wh))
    lw = np.exp(lo + (np.minimum(rc, 0.0) - wl))
    v = np.exp(rng.normal(7.0, 0.5, n))
    assert (h >= np.maximum(o, c)).all() and (lw <= np.minimum(o, c)).all()
    return o, h, lw, c, v


def _ohlc_bars(n=400, seed=0):
    o, h, lw, c, v = _ohlc(n, seed)
    df = pd.DataFrame({"open": o, "high": h, "low": lw, "close": c, "volume": v}, index=_index(n))
    return Bars(df, "TEST", TF, "csv")


def _cfg(**gates):
    cfg = Config()
    for k, v in gates.items():
        setattr(cfg.gates, k, v)
    return cfg


# ---------------------------------------------------------------------------
# Referenzimplementierung (direkt aus dem Vertragstext)
# ---------------------------------------------------------------------------
def ref_permute(o, h, lw, c, start, seed):
    """Vertrag permute.py, Schritt fuer Schritt:

    gap[i] = lo[i] - lc[i-1]; rh/rl/rc relativ zu lo[i] (i in [start, n));
    rng = default_rng(seed); p1 = rng.permutation(m), dann p2 = rng.permutation(m);
    gap' = gap[p1], (rh', rl', rc') = Tripel[p2]; sequenziell lo'[i] = lc'[i-1] + gap'[i],
    lh' = lo' + rh', ll' = lo' + rl', lc' = lo' + rc', lc'[start-1] = lc[start-1].
    Rueckgabe exp(...) ab start, davor die Originalwerte. Zusaetzlich p2 (fuer Volumen).
    """
    o, h, lw, c = (np.asarray(x, dtype=np.float64) for x in (o, h, lw, c))
    n = len(c)
    m = n - start
    lo, lh, ll, lc = np.log(o), np.log(h), np.log(lw), np.log(c)
    gap = lo[start:] - lc[start - 1:-1]
    rh = lh[start:] - lo[start:]
    rl = ll[start:] - lo[start:]
    rc = lc[start:] - lo[start:]
    rng = np.random.default_rng(seed)
    p1 = rng.permutation(m)
    p2 = rng.permutation(m)
    g_, rh_, rl_, rc_ = gap[p1], rh[p2], rl[p2], rc[p2]
    no, nh, nl, nc = o.copy(), h.copy(), lw.copy(), c.copy()
    prev = lc[start - 1]
    for j in range(m):
        i = start + j
        x = prev + g_[j]
        no[i] = math.exp(x)
        nh[i] = math.exp(x + rh_[j])
        nl[i] = math.exp(x + rl_[j])
        prev = x + rc_[j]
        nc[i] = math.exp(prev)
    return no, nh, nl, nc, p2


def ref_permute_bars(bars, start, seed):
    df = bars.df
    o, h, lw, c, p2 = ref_permute(df["open"], df["high"], df["low"], df["close"], start, seed)
    v = df["volume"].to_numpy(dtype=np.float64).copy()
    v[start:] = v[start:][p2]
    nd = pd.DataFrame({"open": o, "high": h, "low": lw, "close": c, "volume": v}, index=df.index.copy())
    return Bars(nd, bars.symbol, bars.tf, bars.source)


def ref_sweep(bars, tpl, cfg):
    grid, shape = tpl.grid()
    R = engine.returns_matrix(bars, tpl.position_fn, grid, cfg.engine)
    return sweep_matrix(R, grid, shape, cfg.engine.objective, bars.bars_per_year, cfg.engine,
                        cfg.sweep, tpl.name)


def ref_value(bars, tpl, cfg):
    """Wert der Plateau-Wahl (SweepResult.value_at) - fuer echte Daten und Permutationen gleich."""
    return ref_sweep(bars, tpl, cfg).value_at


def ref_gate2(dev, tpl, cfg, real=None):
    """Gate 2 laut Vertrag inkl. Bloecken zu chunk_size und fruehem Abbruch.

    Rueckgabe dict: real, values (berechnete Permutationswerte in Index-Reihenfolge),
    done, hits, p, early (Abbruch VOR dem letzten Block), cond_final (Abbruchbedingung nach
    dem letzten Block wahr - ob dann early_stopped gesetzt wird, laesst der Vertrag offen).
    """
    n = cfg.perm2
    alpha = cfg.gates.g2_alpha
    chunk = cfg.gates.chunk_size
    if real is None:
        real = ref_value(dev, tpl, cfg)
    vals = []
    early = False
    cond = False
    while len(vals) < n:
        for i in range(len(vals), min(len(vals) + chunk, n)):
            vals.append(ref_value(ref_permute_bars(dev, 1, cfg.gates.seed + i), tpl, cfg))
        hits = int(np.count_nonzero(np.asarray(vals) >= real))
        cond = (1.0 + hits) / (1.0 + n) >= alpha
        if cond and len(vals) < n:
            early = True
            break
    hits = int(np.count_nonzero(np.asarray(vals) >= real))
    return {"real": real, "values": np.asarray(vals), "done": len(vals), "hits": hits,
            "p": (1.0 + hits) / (1.0 + n), "early": early, "cond_final": cond and not early}


def _check_gate2_against_ref(res, ref, cfg):
    n = cfg.perm2
    assert res.gate == 2
    assert res.n_perm == n
    assert res.n_perm_done == ref["done"]
    assert res.metrics["real"] == pytest.approx(ref["real"], rel=RTOL_VALUE)
    pv = np.asarray(res.perm_values, dtype=np.float64)
    assert pv.ndim == 1 and len(pv) >= ref["done"]
    np.testing.assert_allclose(pv[:ref["done"]], ref["values"], rtol=RTOL_VALUE, atol=0)
    if not ref["early"]:
        assert len(pv) == n
    assert res.p_value == ref["p"]
    assert res.metrics["p_value"] == ref["p"]
    assert res.metrics["hits"] == ref["hits"]
    assert res.metrics["n_perm"] == n
    assert res.metrics["n_perm_done"] == ref["done"]
    if ref["early"]:
        assert res.early_stopped
        assert not res.passed
    else:
        if not ref["cond_final"]:
            assert not res.early_stopped
        assert res.passed == (ref["p"] < cfg.gates.g2_alpha)
    if res.passed:
        assert res.reason == ""
    else:
        assert res.reason
    done = pv[:ref["done"]]
    assert res.metrics["perm_mean"] == pytest.approx(float(np.mean(done)), rel=1e-9)
    assert res.metrics["perm_max"] == pytest.approx(float(np.max(done)), rel=1e-9)
    std = res.metrics["perm_std"]
    assert (std == pytest.approx(float(np.std(done, ddof=0)), rel=1e-9)
            or std == pytest.approx(float(np.std(done, ddof=1)), rel=1e-9))
    assert isinstance(res.seconds, float) and res.seconds >= 0.0


# ===========================================================================
# 1. Permutation (SPEC §6)
# ===========================================================================
@pytest.mark.parametrize("start,seed", [(1, 3), (1, 4), (150, 7), (399, 11)])
def test_permute_ohlc_matches_reference(start, seed):
    perm = _permute()
    o, h, lw, c, _ = _ohlc(400, seed)
    out = perm.permute_ohlc(o, h, lw, c, start, seed)
    ref = ref_permute(o, h, lw, c, start, seed)
    assert len(out) == 4
    for got, exp in zip(out, ref[:4]):
        got = np.asarray(got)
        assert got.dtype == np.float64 and got.shape == (400,)
        np.testing.assert_allclose(got, exp, rtol=RTOL, atol=0)


def test_permute_ohlc_order_p1_gaps_then_p2_triplet():
    """Vertauschte Ziehreihenfolge (p2 fuer Gaps) wuerde andere Preise liefern."""
    perm = _permute()
    o, h, lw, c, _ = _ohlc(300, 5)
    out_c = np.asarray(perm.permute_ohlc(o, h, lw, c, 1, 99)[3])
    # Gegenprobe: Referenz mit vertauschter Reihenfolge der Ziehungen
    lo, lc = np.log(o), np.log(c)
    gap = lo[1:] - lc[:-1]
    rc = lc[1:] - lo[1:]
    rng = np.random.default_rng(99)
    q1, q2 = rng.permutation(299), rng.permutation(299)
    swapped = np.exp(lc[0] + np.cumsum(gap[q2] + rc[q1]))
    assert not np.allclose(out_c[1:], swapped, rtol=1e-6)
    np.testing.assert_allclose(out_c, ref_permute(o, h, lw, c, 1, 99)[3], rtol=RTOL, atol=0)


@pytest.mark.parametrize("start", [1, 2, 150, 399])
@pytest.mark.parametrize("seed", [0, 21])
def test_permute_invariants(start, seed):
    perm = _permute()
    o, h, lw, c, _ = _ohlc(400, seed)
    keep = [x.copy() for x in (o, h, lw, c)]
    po, ph, pl, pc = (np.asarray(x) for x in perm.permute_ohlc(o, h, lw, c, start, seed))
    # Eingabe unveraendert
    for a, b in zip((o, h, lw, c), keep):
        assert np.array_equal(a, b)
    # Bars vor start bitgenau unveraendert (Originalwerte, nicht exp(log(x)))
    for got, orig in zip((po, ph, pl, pc), keep):
        assert np.array_equal(got[:start], orig[:start])
    # gleicher Startpreis (close[start-1]) und Endpreis (close[-1])
    assert pc[start - 1] == c[start - 1]
    assert pc[-1] == pytest.approx(c[-1], rel=RTOL)
    # OHLC-Konsistenz fuer ALLE Bars
    assert (ph >= np.maximum(po, pc)).all()
    assert (pl <= np.minimum(po, pc)).all()
    assert np.isfinite(po).all() and (pl > 0).all()
    # Multimengen der Komponenten: Gaps fuer sich, Tripel (rh, rl, rc) gemeinsam
    def comps(oo, hh, ll, cc):
        lo, lh, lL, lc = np.log(oo), np.log(hh), np.log(ll), np.log(cc)
        return (lo[start:] - lc[start - 1:-1], lh[start:] - lo[start:], lL[start:] - lo[start:],
                lc[start:] - lo[start:], lc)
    g0, rh0, rl0, rc0, lc0 = comps(*keep)
    g1, rh1, rl1, rc1, lc1 = comps(po, ph, pl, pc)
    np.testing.assert_allclose(np.sort(g1), np.sort(g0), rtol=0, atol=1e-12)
    i0, i1 = np.argsort(rc0), np.argsort(rc1)
    for a0, a1 in ((rc0, rc1), (rh0, rh1), (rl0, rl1)):
        np.testing.assert_allclose(a1[i1], a0[i0], rtol=0, atol=1e-12)
    # gleicher Mittelwert/Std der Komponenten-Returns (folgt aus den Multimengen)
    for a0, a1 in ((g0, g1), (rh0, rh1), (rl0, rl1), (rc0, rc1)):
        assert np.mean(a1) == pytest.approx(np.mean(a0), rel=1e-9, abs=1e-13)
        assert np.std(a1) == pytest.approx(np.std(a0), rel=1e-9, abs=1e-13)
    # Mittelwert der Close-zu-Close-Log-Returns ab start identisch (Summe bleibt)
    r0 = lc0[start:] - lc0[start - 1:-1]
    r1 = lc1[start:] - lc1[start - 1:-1]
    assert np.mean(r1) == pytest.approx(np.mean(r0), rel=1e-9, abs=1e-13)
    # Std der Close-zu-Close-Returns NICHT exakt invariant (gap und rc unabhaengig gemischt)
    if len(r0) >= 100:
        assert np.std(r1) == pytest.approx(np.std(r0), rel=0.10)


def test_permute_synthetic_gate4_style_start():
    """Auch auf make_synthetic-Daten und mit Start mitten in der Reihe (Gate-4-Art)."""
    perm = _permute()
    b = _syn(2000, 5, 0.5)
    o, h, lw, c = b.open, b.high, b.low, b.close
    for start in (1, 1200):
        out = perm.permute_ohlc(o, h, lw, c, start, 3)
        ref = ref_permute(o, h, lw, c, start, 3)
        for got, exp in zip(out, ref[:4]):
            np.testing.assert_allclose(np.asarray(got), exp, rtol=RTOL, atol=0)
        assert np.array_equal(np.asarray(out[3])[:start], c[:start])
        assert np.asarray(out[3])[-1] == pytest.approx(c[-1], rel=RTOL)


def test_permute_deterministic_and_seed_dependent():
    perm = _permute()
    o, h, lw, c, _ = _ohlc(300, 2)
    a = perm.permute_ohlc(o, h, lw, c, 1, 42)
    b = perm.permute_ohlc(o, h, lw, c, 1, 42)
    d = perm.permute_ohlc(o, h, lw, c, 1, 43)
    for x, y in zip(a, b):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    assert not np.array_equal(np.asarray(a[3]), np.asarray(d[3]))
    # echte Permutation: die Reihe aendert sich
    assert not np.allclose(np.asarray(a[3])[1:-1], c[1:-1], rtol=1e-6)


@pytest.mark.parametrize("start", [0, -1, 300, 301])
def test_permute_invalid_start_raises_valueerror(start):
    perm = _permute()
    o, h, lw, c, _ = _ohlc(300, 1)
    with pytest.raises(ValueError):
        perm.permute_ohlc(o, h, lw, c, start, 1)


def test_permute_too_short_raises_valueerror():
    perm = _permute()
    one = np.array([100.0])
    with pytest.raises(ValueError):
        perm.permute_ohlc(one, one, one, one, 1, 1)


@pytest.mark.parametrize("col,value", [(3, 0.0), (0, -5.0), (1, np.nan), (2, np.inf)])
def test_permute_bad_prices_raise_dataerror(col, value):
    perm = _permute()
    arrs = [x.copy() for x in _ohlc(200, 3)[:4]]
    arrs[col][100] = value
    with pytest.raises(DataError):
        perm.permute_ohlc(*arrs, 1, 1)


def test_perm_seed_is_base_plus_index():
    perm = _permute()
    assert perm.perm_seed(12345, 0) == 12345
    assert perm.perm_seed(12345, 7) == 12352
    assert perm.perm_seed(1, 999) == 1000


@pytest.mark.parametrize("start", [1, 120])
def test_permute_bars_new_object_meta_volume_and_cache(start):
    perm = _permute()
    b = _ohlc_bars(400, 4)
    df_before = b.df.copy()
    tpl = strategies.get("donchian")
    tpl.position_fn(b, {"n": 20})      # fuellt den Indikator-Cache des Originals
    assert b.cache
    pb = perm.permute_bars(b, start, 77)
    assert isinstance(pb, Bars) and pb is not b and pb.df is not b.df
    assert pb.cache is not b.cache
    pd.testing.assert_frame_equal(b.df, df_before)           # Original unveraendert
    pd.testing.assert_index_equal(pb.df.index, b.df.index)
    assert (pb.symbol, pb.tf, pb.source) == (b.symbol, b.tf, b.source)
    assert pb.meta.get("role") == "perm"
    assert pb.meta.get("seed") == 77
    assert pb.meta.get("start") == start
    ref = ref_permute_bars(b, start, 77)
    for col in ("open", "high", "low", "close"):
        np.testing.assert_allclose(pb.df[col].to_numpy(), ref.df[col].to_numpy(), rtol=RTOL, atol=0)
    # Volumen wandert mit dem Tripel (p2), vor start unveraendert
    assert np.array_equal(pb.df["volume"].to_numpy(), ref.df["volume"].to_numpy())
    # eigener Cache: Indikatoren auf der Permutation = frisch berechnet
    fresh = Bars(pb.df.copy(), pb.symbol, pb.tf, pb.source)
    for name, params in (("donchian", {"n": 20}), ("ema_cross", {"fast": 10, "mult": 2.0}),
                         ("tsmom", {"n": 20})):
        t = strategies.get(name)
        assert np.array_equal(t.position_fn(pb, params), t.position_fn(fresh, params))


# ===========================================================================
# 2. Gate 2: p-Wert-Kette selbst nachgerechnet
# ===========================================================================
def test_gate2_chain_matches_reference_pf():
    gates = _gates()
    cfg = _cfg(g2_alpha=0.5, chunk_size=50, seed=777)
    cfg.perm2 = 20
    dev = _syn(1000, 7, 0.5)
    tpl = strategies.get("tsmom")
    res = gates.gate2(dev, tpl, cfg, progress=False)
    ref = ref_gate2(dev, tpl, cfg)
    assert ref["real"] == ref_sweep(dev, tpl, cfg).value_at
    _check_gate2_against_ref(res, ref, cfg)
    # p-Wert-Formel explizit: (1 + #{perm >= real}) / (1 + n)
    pv = np.asarray(res.perm_values, dtype=np.float64)
    k = int(np.count_nonzero(pv >= res.metrics["real"]))
    assert res.p_value == (1.0 + k) / (1.0 + 20)
    assert res.p_value == metrics.p_value(res.metrics["real"], pv)


def test_gate2_chain_2d_grid_sharpe_objective():
    """2D-Gitter (ema_cross) und Ziel sharpe: gleiches Ziel/Gitter fuer echt und Permutation."""
    gates = _gates()
    cfg = _cfg(g2_alpha=0.6, chunk_size=4, seed=31)
    cfg.perm2 = 8
    cfg.engine.objective = "sharpe"
    dev = _syn(900, 3, 0.5)
    tpl = strategies.get("ema_cross")
    res = gates.gate2(dev, tpl, cfg, progress=False)
    ref = ref_gate2(dev, tpl, cfg)
    _check_gate2_against_ref(res, ref, cfg)


def test_gate2_early_stop_deterministic():
    """Bloecke zu chunk_size; nach Block 2 (20 von 40) nicht mehr bestehbar -> Abbruch."""
    gates = _gates()
    cfg = _cfg(g2_alpha=0.1, chunk_size=10, seed=777)
    cfg.perm2 = 40
    dev = _syn(1000, 4, None)
    tpl = strategies.get("tsmom")
    ref = ref_gate2(dev, tpl, cfg)
    assert ref["early"] and ref["done"] == 20        # Voraussetzung des Falls (Referenz)
    res = gates.gate2(dev, tpl, cfg, progress=False)
    _check_gate2_against_ref(res, ref, cfg)
    assert res.p_value == (1.0 + ref["hits"]) / 41.0   # untere Schranke
    assert "nach 20 von 40 Permutationen" in res.reason
    assert "nicht mehr bestehbar" in res.reason


def test_gate2_passes_without_early_stop_and_progress_callback():
    gates = _gates()
    cfg = _cfg(g2_alpha=0.1, chunk_size=10, seed=777)
    cfg.perm2 = 40
    dev = _syn(1000, 4, 0.5)
    tpl = strategies.get("tsmom")
    ref = ref_gate2(dev, tpl, cfg)
    assert ref["hits"] == 0 and not ref["early"]       # Voraussetzung des Falls
    calls = []
    res = gates.gate2(dev, tpl, cfg, progress=lambda i, n, s: calls.append((i, n, s)))
    _check_gate2_against_ref(res, ref, cfg)
    assert res.passed and res.reason == ""
    assert res.p_value == pytest.approx(1.0 / 41.0, rel=1e-15)
    assert calls, "progress-Callback wurde nie aufgerufen"
    done = [c[0] for c in calls]
    assert done == sorted(done) and done[-1] == 40
    assert all(c[1] == 40 and c[2] >= 0.0 for c in calls)


def test_gate2_uses_given_real_value():
    gates = _gates()
    cfg = _cfg(g2_alpha=0.5, chunk_size=5, seed=5)
    cfg.perm2 = 10
    dev = _syn(800, 2, None)
    tpl = strategies.get("tsmom")
    # sehr hoher realer Wert -> keine Treffer, alle 10 gerechnet, p = 1/11
    hi = gates.gate2(dev, tpl, cfg, real_value=1e9, progress=False)
    ref_hi = ref_gate2(dev, tpl, cfg, real=1e9)
    _check_gate2_against_ref(hi, ref_hi, cfg)
    assert hi.metrics["real"] == 1e9 and hi.p_value == pytest.approx(1.0 / 11.0, rel=1e-15)
    # sehr niedriger realer Wert -> nach dem ersten Block (5 Treffer) nicht mehr bestehbar
    lo = gates.gate2(dev, tpl, cfg, real_value=-1e9, progress=False)
    ref_lo = ref_gate2(dev, tpl, cfg, real=-1e9)
    assert ref_lo["early"] and ref_lo["done"] == 5
    _check_gate2_against_ref(lo, ref_lo, cfg)
    assert lo.p_value == pytest.approx(6.0 / 11.0, rel=1e-15)


def test_gate2_unpassable_fails_immediately():
    """1/(1+n) >= alpha -> sofort nicht bestanden, keine Rechnung (n=99, alpha=0.01: min. p = alpha)."""
    gates = _gates()
    cfg = _cfg()                       # g2_alpha = 0.01 (SPEC: p < 1 %)
    cfg.perm2 = 99
    dev = _syn(3000, 1, 0.75)
    t0 = time.perf_counter()
    res = gates.gate2(dev, strategies.get("tsmom"), cfg, progress=False)
    assert time.perf_counter() - t0 < 2.0
    assert res.gate == 2 and not res.passed
    assert res.n_perm_done == 0
    assert "nicht bestehbar" in res.reason and "n=99" in res.reason


def test_gate2_workers_1_and_2_identical():
    """workers 1 vs 2: bitgleiche Permutationswerte, gleicher Abbruchpunkt (SPEC §0, §3)."""
    gates = _gates()
    tpl = strategies.get("tsmom")
    # (a) frueher Abbruch nach Block 2 von 4
    cfg1 = _cfg(g2_alpha=0.1, chunk_size=10, seed=777)
    cfg1.perm2 = 40
    dev = _syn(1000, 4, None)
    r1 = gates.gate2(dev, tpl, cfg1, progress=False)
    cfg2 = _cfg(g2_alpha=0.1, chunk_size=10, seed=777)
    cfg2.perm2 = 40
    cfg2.workers = 2
    r2 = gates.gate2(_syn(1000, 4, None), tpl, cfg2, progress=False)
    # (b) ohne Abbruch, letzter Block unvollstaendig (7 = 3 + 3 + 1)
    cfg3 = _cfg(g2_alpha=0.5, chunk_size=3, seed=9)
    cfg3.perm2 = 7
    dev_b = _syn(800, 4, 0.5)
    r3 = gates.gate2(dev_b, tpl, cfg3, progress=False)
    cfg4 = _cfg(g2_alpha=0.5, chunk_size=3, seed=9)
    cfg4.perm2 = 7
    cfg4.workers = 2
    r4 = gates.gate2(_syn(800, 4, 0.5), tpl, cfg4, progress=False)
    for a, b in ((r1, r2), (r3, r4)):
        assert a.n_perm_done == b.n_perm_done
        assert a.early_stopped == b.early_stopped
        assert a.p_value == b.p_value
        assert a.passed == b.passed
        assert a.metrics["real"] == b.metrics["real"]
        assert np.array_equal(np.asarray(a.perm_values), np.asarray(b.perm_values))
    assert r1.early_stopped and r1.n_perm_done == 20
    assert r3.n_perm_done == 7
    _check_gate2_against_ref(r4, ref_gate2(dev_b, tpl, cfg3), cfg3)


# ===========================================================================
# 3. Gate 1
# ===========================================================================
NUM = r"(-?\d+(?:\.\d+)?)"
PATTERNS = {
    "pf_low": re.compile(r"(?<![A-Za-z])PF " + NUM + r" < " + NUM),
    "sharpe_low": re.compile(r"Sharpe " + NUM + r" < " + NUM),
    "trades": re.compile(r"nur (\d+) Trades < (\d+)"),
    "pf_perfect": re.compile(r"verdaechtig perfekt: PF " + NUM + r" > " + NUM),
    "sharpe_perfect": re.compile(r"verdaechtig perfekt: Sharpe " + NUM + r" > " + NUM),
}


def _close_to_printed(text, value):
    """Gedruckte Zahl passt zum Wert (Toleranz = halbe letzte Stelle)."""
    dec = len(text.split(".")[1]) if "." in text else 0
    return abs(float(text) - value) <= 0.5 * 10.0 ** (-dec) + 1e-9


def ref_gate1(dev, tpl, cfg):
    grid, shape = tpl.grid()
    R, P = engine.returns_matrix(dev, tpl.position_fn, grid, cfg.engine, return_positions=True)
    sw = sweep_matrix(R, grid, shape, cfg.engine.objective, dev.bars_per_year, cfg.engine,
                      cfg.sweep, tpl.name)
    k = sw.chosen_idx
    st = metrics.perf_stats(R[k], P[k], dev.bars_per_year, cfg.engine.pf_cap)
    nt = metrics.count_trades(P[k])
    g = cfg.gates
    kinds = []
    if st["pf"] < g.g1_min_pf:
        kinds.append(("pf_low", st["pf"], g.g1_min_pf))
    if st["sharpe"] < g.g1_min_sharpe:
        kinds.append(("sharpe_low", st["sharpe"], g.g1_min_sharpe))
    if nt < g.g1_min_trades:
        kinds.append(("trades", nt, g.g1_min_trades))
    if not sw.plateau_ok:
        kinds.extend(("plateau", r, None) for r in sw.reasons)
    if st["pf"] > g.g1_max_pf:
        kinds.append(("pf_perfect", st["pf"], g.g1_max_pf))
    if st["sharpe"] > g.g1_max_sharpe:
        kinds.append(("sharpe_perfect", st["sharpe"], g.g1_max_sharpe))
    passed = (st["pf"] >= g.g1_min_pf and st["sharpe"] >= g.g1_min_sharpe and nt >= g.g1_min_trades
              and sw.plateau_ok and st["pf"] <= g.g1_max_pf and st["sharpe"] <= g.g1_max_sharpe)
    return sw, st, nt, kinds, passed


def _check_gate1(res, dev, tpl, cfg):
    sw, st, nt, kinds, passed = ref_gate1(dev, tpl, cfg)
    assert res.gate == 1
    assert isinstance(res.passed, (bool, np.bool_)) and bool(res.passed) == passed
    assert res.chosen_params == sw.chosen_params
    assert res.sweep is not None and res.sweep.chosen_idx == sw.chosen_idx
    m = res.metrics
    for key in ("pf", "sharpe", "total_return", "max_drawdown"):
        assert m[key] == pytest.approx(st[key], rel=RTOL, abs=1e-15), key
    assert m["n_trades"] == nt == st["n_trades"]
    assert m["value_at"] == pytest.approx(sw.value_at, rel=RTOL)
    assert m["objective"] == cfg.engine.objective
    if sw.ratio is None:
        assert m["plateau_ratio"] is None
    else:
        assert m["plateau_ratio"] == pytest.approx(sw.ratio, rel=RTOL)
    assert m["frac_pf_gt_1"] == pytest.approx(sw.frac_pf_gt_1, rel=RTOL)
    reason = res.reason
    if passed:
        assert reason == ""
        return kinds
    pos = []
    for kind, value, thr in kinds:
        if kind == "plateau":
            assert value in reason, "Plateau-Grund fehlt: %r in %r" % (value, reason)
            pos.append(reason.index(value))
            continue
        mt = PATTERNS[kind].search(reason)
        assert mt, "Grund %s fehlt in %r" % (kind, reason)
        assert _close_to_printed(mt.group(1), value), (kind, mt.group(0), value)
        assert _close_to_printed(mt.group(2), thr), (kind, mt.group(0), thr)
        pos.append(mt.start())
        if kind.endswith("perfect"):
            assert "Leak" in reason
    assert pos == sorted(pos), "Gruende nicht in fester Reihenfolge: %r" % reason
    present = {k for k, _, _ in kinds}
    for kind, pat in PATTERNS.items():
        if kind not in present:
            assert not pat.search(reason), "unerwarteter Grund %s in %r" % (kind, reason)
    if sw.plateau_ok:
        assert "glueckliche Spitze" not in reason and "profitable Zellen" not in reason
    return kinds


GATE1_CASES = [
    # (Template, edge, seed, erwartete Gruende laut eigener Rechnung)
    ("tsmom", None, 1, {"pf_low", "sharpe_low", "plateau"}),
    ("tsmom", None, 2, {"trades"}),
    ("tsmom", 0.5, 3, set()),
    ("tsmom", 0.75, 1, {"sharpe_perfect"}),
    ("tsmom", 2.0, 2, {"pf_perfect", "sharpe_perfect"}),
    ("donchian", 0.5, 1, set()),
    ("ema_cross", 0.5, 1, {"pf_low"}),
]


@pytest.mark.parametrize("name,edge,seed,expected", GATE1_CASES)
def test_gate1_thresholds_against_own_computation(name, edge, seed, expected):
    gates = _gates()
    cfg = Config()
    dev = _syn(3000, seed, edge)
    tpl = strategies.get(name)
    res = gates.gate1(dev, tpl, cfg)
    kinds = _check_gate1(res, dev, tpl, cfg)
    assert {k for k, _, _ in kinds} == expected       # Fall deckt das Beabsichtigte ab


def test_gate1_sharpe_objective():
    gates = _gates()
    cfg = Config()
    cfg.engine.objective = "sharpe"
    dev = _syn(3000, 3, 0.5)
    tpl = strategies.get("tsmom")
    _check_gate1(gates.gate1(dev, tpl, cfg), dev, tpl, cfg)


def test_gate1_boundaries_inclusive_and_manipulated_thresholds():
    gates = _gates()
    dev = _syn(3000, 3, 0.5)
    tpl = strategies.get("tsmom")
    _, st, nt, _, _ = ref_gate1(dev, tpl, Config())
    # Grenzen sind inklusiv: pf >= min, pf <= max, sharpe analog, n_trades >= min
    cfg = _cfg(g1_min_pf=st["pf"], g1_max_pf=st["pf"], g1_min_sharpe=st["sharpe"],
               g1_max_sharpe=st["sharpe"], g1_min_trades=nt)
    res = gates.gate1(dev, tpl, cfg)
    assert res.passed and res.reason == ""
    # ein Trade zu wenig
    cfg = _cfg(g1_min_trades=nt + 1)
    res = gates.gate1(dev, tpl, cfg)
    assert not res.passed
    assert "nur %d Trades < %d" % (nt, nt + 1) in res.reason
    _check_gate1(res, dev, tpl, cfg)
    # alle drei Untergrenzen verletzt -> alle Gruende in fester Reihenfolge
    cfg = _cfg(g1_min_pf=10.0, g1_max_pf=20.0, g1_min_sharpe=50.0, g1_max_sharpe=60.0,
               g1_min_trades=10 ** 6)
    kinds = _check_gate1(gates.gate1(dev, tpl, cfg), dev, tpl, cfg)
    assert [k for k, _, _ in kinds] == ["pf_low", "sharpe_low", "trades"]
    # verdaechtig perfekt (PF und Sharpe knapp ueber den Obergrenzen)
    cfg = _cfg(g1_min_pf=0.5, g1_max_pf=float(np.nextafter(st["pf"], -np.inf)), g1_min_sharpe=0.0,
               g1_max_sharpe=float(np.nextafter(st["sharpe"], -np.inf)))
    kinds = _check_gate1(gates.gate1(dev, tpl, cfg), dev, tpl, cfg)
    assert [k for k, _, _ in kinds] == ["pf_perfect", "sharpe_perfect"]
    # Plateau-Check verletzt (Quote < 0.99) -> Plateau-Grund aus SweepResult.reasons
    cfg = Config()
    cfg.sweep.min_plateau_ratio = 0.99
    kinds = _check_gate1(gates.gate1(dev, tpl, cfg), dev, tpl, cfg)
    assert [k for k, _, _ in kinds] == ["plateau"]
    assert "einzelne glueckliche Spitze" in gates.gate1(dev, tpl, cfg).reason


def test_prepare_matrix_is_returns_matrix_over_full_grid():
    gates = _gates()
    dev = _syn(700, 2, 0.5)
    tpl = strategies.get("ema_cross")
    cfg = Config()
    R, grid, shape = gates.prepare_matrix(dev, tpl, cfg.engine)
    g_ref, s_ref = tpl.grid()
    assert list(grid) == g_ref and tuple(shape) == s_ref
    assert np.array_equal(R, engine.returns_matrix(dev, tpl.position_fn, g_ref, cfg.engine))


def test_run_gates_1_2_order_and_stop_at_first_failure():
    gates = _gates()
    tpl = strategies.get("tsmom")
    cfg = _cfg(g2_alpha=0.5, chunk_size=50, seed=4242)
    cfg.perm2 = 12
    # Gate 1 faellt durch (nur 28 Trades) -> Gate 2 wird nicht gerechnet
    out = gates.run_gates_1_2(_syn(3000, 2, None), tpl, cfg, progress=False)
    assert [g.gate for g in out] == [1] and not out[0].passed
    # Gate 1 bestanden -> Gate 2 mit real = value_at aus Gate 1
    dev = _syn(3000, 3, 0.5)
    out = gates.run_gates_1_2(dev, tpl, cfg, progress=False)
    assert [g.gate for g in out] == [1, 2]
    g1, g2 = out
    assert g1.passed
    assert g2.metrics["real"] == g1.metrics["value_at"]
    _check_gate2_against_ref(g2, ref_gate2(dev, tpl, cfg), cfg)


# ===========================================================================
# 4. Null-Test (SPEC §11)
# ===========================================================================
NULL_CASES = [("tsmom", s) for s in range(1, 21)] + [("donchian", s) for s in range(101, 109)]
NULL_N = 99
NULL_ALPHA = 0.05
NULL_MAX_POS = 4


def test_null_gate2_no_systematic_small_p_values():
    """Reiner Zufallsmarkt: Falsch-Positiv-Rate nahe alpha, p-Werte nicht systematisch klein.

    Begruendung (siehe Modul-Docstring): pro Lauf P(p < 0.05) = P(p <= 0.04) <= 0.04 exakt,
    die Laeufe (verschiedene Daten-Seeds) sind unabhaengig -> #Positive <= Bin(28, 0.05)
    stochastisch. Grenze 4: P(Bin(28, 0.05) >= 5) = 1.2 %, d. h. eine korrekte
    Implementierung faellt nur mit ~1 % Wahrscheinlichkeit (bei den festen Seeds hier
    deterministisch: die eigene Referenz liefert 3 von 28, tsmom 1/20, donchian 2/8).
    Eine fehlerhafte Permutation (z. B. die Kosten/Struktur verschlechtert oder den
    Rang verzerrt) liefert dagegen viele kleine p-Werte.
    Mittelwert: als unverzerrte Schaetzung je Lauf hits / n_perm_done (der gemeldete p-Wert
    ist bei fruehem Abbruch nur eine untere Schranke). Unter H0 ca. 0.5, Std des Mittels
    ueber 28 Laeufe ca. 0.29 / sqrt(28) = 0.055 -> Grenze 0.25 liegt > 4 Std darunter
    (Referenz: 0.47).
    Laufzeit: chunk_size 25 -> die meisten Nulllaeufe brechen nach 25 Permutationen ab.
    """
    gates = _gates()
    cfg = _cfg(g2_alpha=NULL_ALPHA, chunk_size=25)
    cfg.perm2 = NULL_N
    ps, est, lines = [], [], []
    for name, seed in NULL_CASES:
        tpl = strategies.get(name)
        dev = _syn(3000, seed, None)
        res = gates.gate2(dev, tpl, cfg, progress=False)
        real = res.metrics["real"]
        assert real == pytest.approx(ref_value(dev, tpl, cfg), rel=RTOL_VALUE)
        pv = np.asarray(res.perm_values, dtype=np.float64)[:res.n_perm_done]
        hits = int(np.count_nonzero(pv >= real))
        assert res.p_value == (1.0 + hits) / (1.0 + NULL_N)
        assert res.passed == (res.p_value < NULL_ALPHA)
        if res.p_value < NULL_ALPHA:
            assert res.n_perm_done == NULL_N and not res.early_stopped
        ps.append(res.p_value)
        est.append(hits / float(len(pv)))
        lines.append("%s/%d p=%.3f done=%d" % (name, seed, res.p_value, res.n_perm_done))
    n_pos = sum(p < NULL_ALPHA for p in ps)
    assert n_pos <= NULL_MAX_POS, "zu viele Falsch-Positive (%d/%d): %s" % (n_pos, len(ps), lines)
    assert float(np.mean(est)) > 0.25, "p-Werte systematisch klein: %s" % lines


# ===========================================================================
# 5. Plant-Test (SPEC §11)
# ===========================================================================
PLANT_CASES = [("tsmom", s) for s in range(1, 7)] + [("donchian", s) for s in (101, 102)]


def test_plant_trend_passes_gate2():
    """Eingepflanzter Trend (edge 0.75): Trendfolger besteht Gate 2 mit kleinem p.

    Kalibrierung mit der eigenen Referenz (3000 x 4h): Plateau-PF der echten Reihe
    1.30-1.65, Maximum ueber 99 neu optimierte Permutationen 1.13-1.32 -> p = 1/100 in
    allen 8 Laeufen. Verlangt: p <= 0.02 (hoechstens 1 Treffer) in mindestens 7 von 8.
    """
    gates = _gates()
    cfg = _cfg(g2_alpha=0.05, chunk_size=25)
    cfg.perm2 = 99
    good, lines = 0, []
    for name, seed in PLANT_CASES:
        tpl = strategies.get(name)
        dev = _syn(3000, seed, 0.75)
        res = gates.gate2(dev, tpl, cfg, progress=False)
        pv = np.asarray(res.perm_values, dtype=np.float64)[:res.n_perm_done]
        assert res.p_value == (1.0 + np.count_nonzero(pv >= res.metrics["real"])) / 100.0
        if res.p_value <= 0.02:
            assert res.passed and res.n_perm_done == 99
            good += 1
        lines.append("%s/%d p=%.3f" % (name, seed, res.p_value))
    assert good >= 7, "Plant-Test: zu wenige kleine p-Werte: %s" % lines


# ===========================================================================
# 6. Datenaufteilung (SPEC §6)
# ===========================================================================
def _split_bars(n, drop=None, seed=8, edge=None):
    df = make_synthetic(TF, n, seed, edge, start="2021-03-01")
    if drop is not None:
        df = df.drop(df.index[drop[0]:drop[1]])
    return Bars(df, "SYN", TF, "synthetic")


def _expected_D(bars, train_days):
    t = bars.df.index
    return int(t.searchsorted(t[0] + pd.Timedelta(days=train_days), side="left"))


@pytest.mark.parametrize("drop", [None, (595, 606)])
def test_split_boundaries(drop):
    split = _split()
    b = _split_bars(900, drop)
    sp = split.split_dev_wf(b, 100, 30)
    t = b.df.index
    n = len(b)
    D = _expected_D(b, 100)
    if drop is None:
        assert D == 600                     # 100 Tage x 6 Bars, t0 + 100 d liegt genau auf Bar 600
    else:
        assert D == 595                     # erste Bar nach der Luecke
    assert t[D] >= t[0] + pd.Timedelta(days=100) > t[D - 1]
    assert sp.n_total == n
    assert sp.dev_end == D and sp.n_dev == D and sp.n_wf == n - D
    assert pd.Timestamp(sp.dev_start_time) == t[0]
    assert pd.Timestamp(sp.dev_end_time) == t[D - 1]
    assert pd.Timestamp(sp.wf_start_time) == t[D]
    assert pd.Timestamp(sp.wf_end_time) == t[-1]
    wf_span = (t[-1] - t[D] + BAR) / pd.Timedelta(days=1)
    dev_span = (t[D - 1] - t[0] + BAR) / pd.Timedelta(days=1)
    assert abs(float(sp.wf_days) - wf_span) <= 1.0
    assert abs(float(sp.dev_days) - dev_span) <= 1.0


def test_split_wf_min_days_boundary_and_insufficient_data():
    split = _split()
    # WF-Spanne genau 30 Tage (180 Bars x 4h inkl. letzter Bar) -> ok
    sp = split.split_dev_wf(_split_bars(780), 100, 30)
    assert sp.dev_end == 600 and sp.n_wf == 180
    # eine Bar weniger -> WF-Spanne < 30 Tage -> insufficient_data
    for n, td in ((779, 100), (600, 100), (601, 100), (500, 100)):
        with pytest.raises(DataError) as ei:
            split.split_dev_wf(_split_bars(n), td, 30)
        assert str(ei.value).startswith("insufficient_data:"), str(ei.value)
        if hasattr(split, "InsufficientData"):
            assert isinstance(ei.value, split.InsufficientData)
            assert issubclass(split.InsufficientData, DataError)


def test_dev_bars_is_exactly_dev_range_new_object():
    split = _split()
    b = _split_bars(900)
    tpl = strategies.get("donchian")
    tpl.position_fn(b, {"n": 20})               # Cache des Originals fuellen
    sp = split.split_dev_wf(b, 100, 30)
    dev = split.dev_bars(b, sp)
    assert isinstance(dev, Bars) and dev is not b
    assert len(dev) == sp.dev_end == 600
    pd.testing.assert_frame_equal(dev.df, b.df.iloc[:600])
    assert (dev.symbol, dev.tf, dev.source) == (b.symbol, b.tf, b.source)
    assert dev.meta.get("role") == "dev"
    assert dev.cache is not b.cache and not dev.cache
    assert not np.shares_memory(dev.df["close"].to_numpy(), b.df["close"].to_numpy())


def test_gates_on_dev_unaffected_by_wf_prices():
    """Gate 1 + 2 sehen den WF-Bereich nicht: Preise ab D (inkl. close[D]) veraendern -> gleiche Ergebnisse."""
    split = _split()
    gates = _gates()
    tpl = strategies.get("tsmom")
    b1 = _split_bars(1240, seed=12, edge=0.5)
    sp1 = split.split_dev_wf(b1, 167, 30)
    D = sp1.dev_end
    assert D == _expected_D(b1, 167) and D < len(b1)
    df2 = b1.df.copy()
    rng = np.random.default_rng(3)
    factor = np.exp(np.cumsum(rng.normal(0.0, 0.05, len(df2) - D)))
    factor[0] *= 1.3
    for col in ("open", "high", "low", "close"):
        vals = df2[col].to_numpy(dtype=np.float64).copy()
        vals[D:] = vals[D:] * factor
        df2[col] = vals
    b2 = Bars(df2, b1.symbol, b1.tf, b1.source)
    sp2 = split.split_dev_wf(b2, 167, 30)
    assert sp2.dev_end == D
    dev1, dev2 = split.dev_bars(b1, sp1), split.dev_bars(b2, sp2)
    pd.testing.assert_frame_equal(dev1.df, dev2.df)
    cfg = _cfg(g2_alpha=0.5, chunk_size=50, seed=99)
    cfg.perm2 = 10
    a1, a2 = gates.gate1(dev1, tpl, cfg), gates.gate1(dev2, tpl, cfg)
    assert a1.metrics == a2.metrics and a1.passed == a2.passed and a1.reason == a2.reason
    assert a1.chosen_params == a2.chosen_params
    _check_gate1(a1, Bars(b1.df.iloc[:D].copy(), "SYN", TF, "synthetic"), tpl, cfg)
    g1, g2 = gates.gate2(dev1, tpl, cfg, progress=False), gates.gate2(dev2, tpl, cfg, progress=False)
    assert g1.p_value == g2.p_value
    assert np.array_equal(np.asarray(g1.perm_values), np.asarray(g2.perm_values))
