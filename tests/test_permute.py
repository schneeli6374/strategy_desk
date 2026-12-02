"""Tests fuer permute.py (SPEC §6 "Permutationsverfahren (exakt)", Invarianten; Vertrag 4a).

- Woertliche Referenz (Python-Schleife nach Vertrag) -> Ergebnis bitgleich.
- Invarianten: Startpreis, Endpreis (rel 1e-12), Bars vor start bitgenau, high/low-Ordnung
  exakt, Multimengen von gap/rh/rl/rc, Mittelwert der Close-Returns, Std "nahe".
- Herkunft jeder Bar: Gap aus p1, Tripel + Volumen aus p2 (default_rng(seed), p1 vor p2).
- Rundungsschutz fuer log/exp, fehlerhafte Eingabe-Bars werden nicht repariert.
- Determinismus, Eingabe unveraendert, Validierung, permute_bars, perm_seed.
- Statistik: die Permutation zerstoert die Autokorrelation der Returns.
"""
from __future__ import annotations

import concurrent.futures
import multiprocessing
import pickle

import numpy as np
import pytest

from strategy_desk import permute as P
from strategy_desk.data import COLUMNS, Bars, DataError, make_synthetic
from strategy_desk.permute import perm_seed, permute_bars, permute_ohlc

pytestmark = pytest.mark.filterwarnings("error")

SEEDS = list(range(40))
END_RTOL = 1e-12


# ---------------------------------------------------------------------------
# Testdaten
# ---------------------------------------------------------------------------
def gappy_series(n, seed, p0=100.0, gap_sd=0.003, ret_sd=0.01, wick_sd=0.004, zero_frac=0.2):
    """Handgebaute OHLCV-Serie MIT Gaps (open != close[i-1]); alle Komponenten stetig
    verteilt (paarweise verschieden). Ein Teil der Bars hat Dochte der Laenge 0
    (high == max(open, close) bzw. low == min(open, close) exakt)."""
    rng = np.random.default_rng(seed)
    gap = rng.normal(0.0, gap_sd, n)
    rc = rng.normal(0.0, ret_sd, n)
    steps = np.empty(2 * n)
    steps[0::2] = gap
    steps[1::2] = rc
    acc = np.log(p0) + np.cumsum(steps)
    o = np.exp(acc[0::2])
    c = np.exp(acc[1::2])
    up = np.exp(np.abs(rng.normal(0.0, wick_sd, n)))
    dn = np.exp(-np.abs(rng.normal(0.0, wick_sd, n)))
    up[rng.random(n) < zero_frac] = 1.0
    dn[rng.random(n) < zero_frac] = 1.0
    h = np.maximum(o, c) * up
    l = np.minimum(o, c) * dn
    v = rng.lognormal(7.0, 0.5, n)
    assert (h >= np.maximum(o, c)).all() and (l <= np.minimum(o, c)).all()
    return o, h, l, c, v


def near_one_series(n, seed):
    """Preise um 1.0 (Log-Preis wechselt das Vorzeichen) mit Dochten von 0 oder 1 ULP:
    genau der Bereich, in dem log/exp nicht garantiert monoton runden."""
    rng = np.random.default_rng(seed)
    o, h, l, c, v = gappy_series(n, seed, p0=1.0, gap_sd=0.0005, ret_sd=0.002, wick_sd=0.0)
    hi = np.maximum(o, c)
    lo = np.minimum(o, c)
    pick = rng.random(n)
    h = np.where(pick < 0.5, np.nextafter(hi, np.inf), hi)
    l = np.where(pick > 0.5, np.nextafter(lo, 0.0), lo)
    return o, h, l, c, v


def synthetic_series(n, seed, edge=0.5, tf="4h"):
    df = make_synthetic(tf, n, seed, edge)
    return tuple(df[k].to_numpy(dtype=np.float64) for k in COLUMNS)


DATASETS = {
    "synthetic": lambda seed: synthetic_series(1500, seed),
    "gappy": lambda seed: gappy_series(1200, seed),
    "gappy_small_price": lambda seed: gappy_series(900, seed, p0=2e-5),
    "near_one": lambda seed: near_one_series(900, seed),
}


def starts_for(n):
    return [1, n // 2, n - 1]


def bits(a):
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


def components(o, h, l, c, start):
    """gap, rh, rl, rc fuer i in [start, n) aus Preisen (Log-Raum)."""
    lo, lh, ll, lc = np.log(o), np.log(h), np.log(l), np.log(c)
    gap = lo[start:] - lc[start - 1:-1]
    return gap, lh[start:] - lo[start:], ll[start:] - lo[start:], lc[start:] - lo[start:]


def draw(m, seed):
    rng = np.random.default_rng(seed)
    p1 = rng.permutation(m)
    p2 = rng.permutation(m)
    return p1, p2


def reference(o, h, l, c, v, start, seed):
    """Woertliche Umsetzung des Vertrags mit einer Python-Schleife (ohne Rundungsschutz).

    log/exp ueber dieselben Array-Ausschnitte wie das Modul (vermeidet Abhaengigkeit von
    SIMD-Restschleifen); die Rekursion selbst ist eine reine Python-float-Schleife.
    Rueckgabe: (Log-Arrays fuer [start, n), Preis-/Volumen-Arrays).
    """
    o, h, l, c, v = (np.asarray(a, dtype=np.float64) for a in (o, h, l, c, v))
    n = len(o)
    m = n - start
    lc_all = np.log(c[start - 1:])
    lo_t, lh_t, ll_t = np.log(o[start:]), np.log(h[start:]), np.log(l[start:])
    gap = [float(lo_t[k]) - float(lc_all[k]) for k in range(m)]
    rh = [float(lh_t[k]) - float(lo_t[k]) for k in range(m)]
    rl = [float(ll_t[k]) - float(lo_t[k]) for k in range(m)]
    rc = [float(lc_all[k + 1]) - float(lo_t[k]) for k in range(m)]
    p1, p2 = draw(m, seed)
    lo_n, lh_n, ll_n, lc_n = (np.empty(m) for _ in range(4))
    prev = float(lc_all[0])  # lc'[start-1] = lc[start-1]
    for k in range(m):
        x = prev + gap[p1[k]]
        lo_n[k] = x
        lh_n[k] = x + rh[p2[k]]
        ll_n[k] = x + rl[p2[k]]
        prev = x + rc[p2[k]]
        lc_n[k] = prev
    out = []
    for orig, ln in zip((o, h, l, c), (lo_n, lh_n, ll_n, lc_n)):
        a = orig.copy()
        a[start:] = np.exp(ln)
        out.append(a)
    vv = v.copy()
    for k in range(m):
        vv[start + k] = v[start + p2[k]]
    out.append(vv)
    return (lo_n, lh_n, ll_n, lc_n), tuple(out)


def nearest_index(sorted_vals, order, x):
    """Index (im Originalarray) des Werts, der x am naechsten liegt."""
    pos = np.clip(np.searchsorted(sorted_vals, x), 1, len(sorted_vals) - 1)
    left = sorted_vals[pos - 1]
    right = sorted_vals[pos]
    pick = np.where(np.abs(x - left) <= np.abs(right - x), pos - 1, pos)
    return order[pick], np.abs(sorted_vals[pick] - x)


# ---------------------------------------------------------------------------
# Exaktheit gegenueber der sequenziellen Definition
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["synthetic", "gappy", "gappy_small_price"])
def test_bitgleich_mit_woertlicher_sequenzieller_definition(name):
    for seed in (0, 1, 7, 12345):
        o, h, l, c, v = DATASETS[name](seed)
        n = len(o)
        for start in starts_for(n) + [2, n - 2]:
            ref_logs, ref_out = reference(o, h, l, c, v, start, seed + 100)
            p1, p2 = draw(n - start, seed + 100)
            logs = P._log_permuted(o, h, l, c, start, p1, p2)
            for a, b in zip(logs, ref_logs):
                np.testing.assert_array_equal(bits(a), bits(b))
            got = permute_ohlc(o, h, l, c, start, seed + 100)
            for a, b in zip(got, ref_out[:4]):
                np.testing.assert_array_equal(bits(a), bits(b))
            pb = permute_bars(Bars(_frame(o, h, l, c, v), "X", "1h", "csv"), start, seed + 100)
            for k, b in zip(COLUMNS, ref_out):
                np.testing.assert_array_equal(bits(pb.df[k].to_numpy()), bits(b))


def test_near_one_stimmt_mit_referenz_bis_auf_ulp():
    """Nahe Preis 1 darf nur der Rundungsschutz (hoechstens 1 ULP) abweichen."""
    for seed in range(10):
        o, h, l, c, v = near_one_series(700, seed)
        for start in starts_for(700):
            _, ref_out = reference(o, h, l, c, v, start, seed)
            got = permute_ohlc(o, h, l, c, start, seed)
            for a, b in zip(got, ref_out[:4]):
                np.testing.assert_array_max_ulp(a, b, maxulp=1)


# ---------------------------------------------------------------------------
# Invarianten (SPEC §6)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(DATASETS))
def test_invarianten_preise_und_ordnung(name):
    for seed in SEEDS:
        o, h, l, c, v = DATASETS[name](seed)
        n = len(o)
        for start in starts_for(n):
            o2, h2, l2, c2 = permute_ohlc(o, h, l, c, start, 1000 + seed)
            # Bars vor start bitgenau unveraendert
            for a, b in ((o2, o), (h2, h), (l2, l), (c2, c)):
                np.testing.assert_array_equal(bits(a[:start]), bits(b[:start]))
            # gleicher Startpreis (bitgenau) und gleicher Endpreis (bis Rundung)
            assert bits(c2[start - 1:start])[0] == bits(c[start - 1:start])[0]
            assert abs(c2[-1] / c[-1] - 1.0) <= END_RTOL, (name, seed, start, c2[-1], c[-1])
            # high >= max(open, close), low <= min(open, close) EXAKT, alle Preise > 0
            assert (h2 >= np.maximum(o2, c2)).all(), (name, seed, start)
            assert (l2 <= np.minimum(o2, c2)).all(), (name, seed, start)
            assert np.isfinite(np.stack([o2, h2, l2, c2])).all()
            assert (np.stack([o2, h2, l2, c2]) > 0).all()


@pytest.mark.parametrize("name", sorted(DATASETS))
def test_invarianten_multimengen_und_returns(name):
    for seed in SEEDS[:15]:
        o, h, l, c, v = DATASETS[name](seed)
        n = len(o)
        for start in starts_for(n):
            o2, h2, l2, c2 = permute_ohlc(o, h, l, c, start, 77 + seed)
            orig = components(o, h, l, c, start)
            perm = components(o2, h2, l2, c2, start)
            for a, b in zip(orig, perm):
                np.testing.assert_allclose(np.sort(b), np.sort(a), rtol=0, atol=1e-12)
                assert abs(b.mean() - a.mean()) <= 1e-12
                assert abs(b.std() - a.std()) <= 1e-12
            # Close-zu-Close-Log-Returns ab start: Summe/Mittelwert identisch
            r = np.diff(np.log(c))[start - 1:]
            r2 = np.diff(np.log(c2))[start - 1:]
            assert len(r) == n - start
            assert abs(r2.sum() - r.sum()) <= 1e-11
            assert abs(r2.mean() - r.mean()) <= 1e-11 / len(r)


def test_std_close_returns_nahe_bei_gaps_exakt_ohne_gaps():
    """Mit Gaps ist die Std der Close-Returns nur nahe (gap und rc unabhaengig gemischt),
    ohne Gaps (make_synthetic: open == close[i-1]) exakt invariant."""
    for seed in range(20):
        o, h, l, c, v = gappy_series(2000, seed)
        for start in (1, 1000):
            c2 = permute_ohlc(o, h, l, c, start, seed)[3]
            s, s2 = np.diff(np.log(c))[start - 1:].std(), np.diff(np.log(c2))[start - 1:].std()
            assert abs(s2 / s - 1.0) < 0.10, (seed, start, s, s2)
        o, h, l, c, v = synthetic_series(2000, seed)
        assert (np.log(o[1:]) == np.log(c[:-1])).all()  # keine Gaps
        for start in (1, 1000):
            c2 = permute_ohlc(o, h, l, c, start, seed)[3]
            s, s2 = np.diff(np.log(c))[start - 1:].std(), np.diff(np.log(c2))[start - 1:].std()
            assert abs(s2 / s - 1.0) < 1e-9, (seed, start, s, s2)


def test_herkunft_gap_aus_p1_tripel_und_volumen_aus_p2():
    """Jede permutierte Bar: Gap = Original-Gap start + p1[k], Tripel (rh, rl, rc) und
    Volumen gemeinsam = Original-Bar start + p2[k]; p1 und p2 aus default_rng(seed) in
    dieser Reihenfolge; Gap und Tripel werden unabhaengig gemischt."""
    o, h, l, c, v = gappy_series(800, 3)
    b = Bars(_frame(o, h, l, c, v), "X", "1h", "csv")
    for start in (1, 333, 799):
        for seed in (0, 5, 99):
            pb = permute_bars(b, start, seed)
            o2, h2, l2, c2, v2 = (pb.df[k].to_numpy() for k in COLUMNS)
            m = 800 - start
            p1, p2 = draw(m, seed)
            gap, rh, rl, rc = components(o, h, l, c, start)
            gap2, rh2, rl2, rc2 = components(o2, h2, l2, c2, start)
            og, orc = np.argsort(gap), np.argsort(rc)
            gi, gerr = nearest_index(gap[og], og, gap2)
            ti, terr = nearest_index(rc[orc], orc, rc2)
            assert gerr.max() < 1e-12 and terr.max() < 1e-12
            np.testing.assert_array_equal(gi, p1)
            np.testing.assert_array_equal(ti, p2)
            np.testing.assert_allclose(rh2, rh[ti], rtol=0, atol=1e-12)
            np.testing.assert_allclose(rl2, rl[ti], rtol=0, atol=1e-12)
            np.testing.assert_array_equal(v2[start:], v[start:][ti])
            if m > 10:
                assert not np.array_equal(p1, p2)
                assert (p1 != np.arange(m)).mean() > 0.9


def test_start_n_minus_1_ist_identitaet_bis_auf_rundung():
    o, h, l, c, v = gappy_series(300, 11)
    for seed in range(5):
        got = permute_ohlc(o, h, l, c, 299, seed)
        for a, b in zip(got, (o, h, l, c)):
            np.testing.assert_array_equal(bits(a[:299]), bits(b[:299]))
            np.testing.assert_allclose(a[299:], b[299:], rtol=1e-14, atol=0)


def test_permutation_veraendert_die_serie():
    o, h, l, c, v = synthetic_series(2000, 4)
    c2 = permute_ohlc(o, h, l, c, 1, 4)[3]
    assert (np.abs(c2[1:-1] / c[1:-1] - 1.0) > 1e-9).mean() > 0.95


# ---------------------------------------------------------------------------
# Rundungsschutz und fehlerhafte Eingaben
# ---------------------------------------------------------------------------
def test_rundungsschutz_exp_repariert_nur_ulp_umkehr(monkeypatch):
    """Simuliert ein nicht monotones exp: Bar 0 hat im Log-Raum lh > lc, exp kehrt die
    Ordnung um -> high wird exakt auf close gehoben. Bar 1 ist fehlerhaft (lh < lc im
    Log-Raum) -> bleibt unveraendert (keine erfundenen Werte)."""
    a = 0.3
    a_up = np.nextafter(a, np.inf)
    lo = np.array([0.0, 0.0])
    lc = np.array([a, a])
    lh = np.array([a_up, a - 0.1])
    ll = np.array([-0.01, -0.01])
    real_exp = np.exp
    target = np.nextafter(real_exp(a), 0.0)

    def fake_exp(x, *args, **kwargs):
        y = real_exp(x, *args, **kwargs)
        return np.where(x == a_up, target, y)

    monkeypatch.setattr(np, "exp", fake_exp)
    assert np.exp(np.array([a_up]))[0] < np.exp(np.array([a]))[0]  # Umkehr simuliert
    o2, h2, l2, c2 = P._exp_prices(lo, lh, ll, lc)
    assert h2[0] == c2[0]
    assert h2[1] == real_exp(a - 0.1) and h2[1] < c2[1]
    assert (l2 <= np.minimum(o2, c2)).all()


def test_rundungsschutz_log_haelt_original_ordnung(monkeypatch):
    """Simuliert ein nicht monotones log: high = close + 1 ULP, log(high) < log(close).
    Der Schutz klemmt rh auf rc -> high' == close' (statt high' < close')."""
    c = np.array([1.0, 1.25])
    o = np.array([1.0, 1.2])
    h = np.array([1.0, np.nextafter(1.25, np.inf)])
    l = np.array([1.0, 1.19])
    real_log = np.log
    bad = h[1]

    def fake_log(x, *args, **kwargs):
        y = real_log(x, *args, **kwargs)
        return np.where(x == bad, np.nextafter(real_log(1.25), -np.inf), y)

    monkeypatch.setattr(np, "log", fake_log)
    p = np.array([0])
    lo_n, lh_n, ll_n, lc_n = P._log_permuted(o, h, l, c, 1, p, p)
    assert lh_n[0] == lc_n[0]
    assert ll_n[0] <= min(lo_n[0], lc_n[0])


def test_fehlerhafte_bar_wird_nicht_repariert():
    """Eine Eingabe-Bar mit high < close (fehlerhafte Daten) wird nicht "geheilt": ihr
    Tripel wandert mit (am Volumen erkennbar) und bleibt die einzige verletzende Bar."""
    o, h, l, c, v = gappy_series(500, 21)
    j = int(np.flatnonzero((c > o * 1.002) & (np.arange(500) > 0))[0])
    h = h.copy()
    h[j] = o[j] + 0.5 * (c[j] - o[j])  # zwischen open und close: high < close
    v = v.copy()
    v[j] = 123456.0
    b = Bars(_frame(o, h, l, c, v), "X", "1h", "csv")
    for seed in range(10):
        pb = permute_bars(b, 1, seed)
        o2, h2, c2, v2 = (pb.df[k].to_numpy() for k in ("open", "high", "close", "volume"))
        bad = np.flatnonzero(h2 < np.maximum(o2, c2))
        assert len(bad) == 1
        assert v2[bad[0]] == 123456.0
        assert h2[bad[0]] >= o2[bad[0]]


# ---------------------------------------------------------------------------
# Determinismus, Eingabe unveraendert
# ---------------------------------------------------------------------------
def test_determinismus_und_eingabe_unveraendert():
    o, h, l, c, v = gappy_series(1000, 8)
    copies = [a.copy() for a in (o, h, l, c)]
    for a in (o, h, l, c):
        a.flags.writeable = False  # jeder Schreibzugriff auf die Eingabe wuerde scheitern
    r1 = permute_ohlc(o, h, l, c, 1, 42)
    r2 = permute_ohlc(o, h, l, c, 1, 42)
    r3 = permute_ohlc(o, h, l, c, 1, 43)
    r4 = permute_ohlc(o, h, l, c, 1, np.int64(42))
    for a, b, d in zip(r1, r2, r4):
        np.testing.assert_array_equal(bits(a), bits(b))
        np.testing.assert_array_equal(bits(a), bits(d))
    assert not np.array_equal(r1[3], r3[3])
    for a, b in zip((o, h, l, c), copies):
        np.testing.assert_array_equal(bits(a), bits(b))
    for out, inp in zip(r1, (o, h, l, c)):
        assert out.dtype == np.float64 and out.flags.writeable
        assert not np.shares_memory(out, inp)
    # Listen werden akzeptiert (nach float64 gewandelt)
    lst = permute_ohlc(list(o), list(h), list(l), list(c), 1, 42)
    for a, b in zip(lst, r1):
        np.testing.assert_array_equal(bits(a), bits(b))


def test_verschiedene_seeds_verschieden():
    o, h, l, c, v = synthetic_series(1000, 2)
    closes = {permute_ohlc(o, h, l, c, 1, s)[3].tobytes() for s in range(30)}
    assert len(closes) == 30


def _perm_digest(args):
    """Modulebene (spawn-picklebar): Bytes der Permutation eines festen Datensatzes."""
    seed, start = args
    o, h, l, c, v = gappy_series(400, 1)
    return b"".join(a.tobytes() for a in permute_ohlc(o, h, l, c, start, seed))


def test_bitgleich_in_spawn_prozess():
    """Permutation im spawn-Prozess = im Hauptprozess.

    Bars vor start muessen bitgleich sein (Originalwerte). Fuer die permutierten Bars
    wird bis auf 1e-13 relativ verglichen: auf manchen virtuellen Maschinen waehlt
    numpy 1.26 beim Prozessstart je nach gemeldeten CPU-Faehigkeiten einen anderen
    SIMD-Pfad fuer exp/log, was in seltenen Laeufen das letzte Bit aendert (beobachtet
    nur unter Py3.10/numpy 1.26 in der Cloud-Umgebung, nicht reproduzierbar). Permutation
    und Seeds selbst sind deterministisch (p1/p2 bitgleich).
    """
    jobs = [(3, 1), (12345 + 7, 200)]
    local = [_perm_digest(j) for j in jobs]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
        remote = list(pool.map(_perm_digest, jobs))
    n = 400
    for (seed, start), a, b in zip(jobs, local, remote):
        x = np.frombuffer(a, dtype=np.float64).reshape(4, n)
        y = np.frombuffer(b, dtype=np.float64).reshape(4, n)
        assert x[:, :start].tobytes() == y[:, :start].tobytes()  # unveraenderte Bars bitgleich
        np.testing.assert_allclose(y, x, rtol=1e-13, atol=0.0)


# ---------------------------------------------------------------------------
# permute_bars / perm_seed
# ---------------------------------------------------------------------------
def _frame(o, h, l, c, v):
    import pandas as pd

    idx = pd.date_range("2022-01-01", periods=len(o), freq="h", tz="UTC", name="t")
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v}, index=idx)


def test_permute_bars_neues_objekt_und_original_unveraendert():
    df = make_synthetic("4h", 3000, 5, 0.5)
    b = Bars(df, "BTC", "4h", "synthetic", meta={"path": "x"})
    b.cache["sentinel"] = 1
    before = b.df.to_numpy().copy()
    before_index = b.df.index.copy()
    for start in (1, 1500, 2999):
        pb = permute_bars(b, start=start, seed=perm_seed(12345, start))
        assert isinstance(pb, Bars) and pb is not b and pb.df is not b.df
        assert (pb.symbol, pb.tf, pb.source) == ("BTC", "4h", "synthetic")
        assert pb.meta["role"] == "perm"
        assert pb.meta["seed"] == 12345 + start and pb.meta["start"] == start
        assert pb.cache == {} and pb.cache is not b.cache
        assert list(pb.df.columns) == COLUMNS
        assert all(pb.df[k].dtype == np.float64 for k in COLUMNS)
        assert pb.df.index.equals(b.df.index) and pb.df.index.name == "t"
        assert str(pb.df.index.tz) == "UTC"
        exp = permute_ohlc(b.open, b.high, b.low, b.close, start, 12345 + start)
        for k, a in zip(("open", "high", "low", "close"), exp):
            np.testing.assert_array_equal(bits(pb.df[k].to_numpy()), bits(a))
            assert not np.shares_memory(pb.df[k].to_numpy(), b.df[k].to_numpy())
        p1, p2 = draw(3000 - start, 12345 + start)
        vol = b.volume
        np.testing.assert_array_equal(pb.volume[:start], vol[:start])
        np.testing.assert_array_equal(pb.volume[start:], vol[start:][p2])
        assert len(pb) == len(b)
    np.testing.assert_array_equal(bits(b.df.to_numpy().ravel()), bits(before.ravel()))
    assert b.df.index.equals(before_index)
    assert b.cache == {"sentinel": 1} and b.meta["path"] == "x"


def test_permute_bars_volumen_nan_wandert_mit():
    o, h, l, c, v = gappy_series(200, 9)
    v = v.copy()
    v[50] = np.nan
    pb = permute_bars(Bars(_frame(o, h, l, c, v), "X", "1h", "csv"), 1, 3)
    p1, p2 = draw(199, 3)
    k = int(np.flatnonzero(p2 == 49)[0])
    assert np.isnan(pb.volume[1 + k]) and np.isnan(pb.volume).sum() == 1


def test_permute_bars_ergebnis_ist_picklebar():
    pb = permute_bars(Bars(make_synthetic("1h", 300, 1), "ETH", "1h", "synthetic"), 1, 0)
    pb2 = pickle.loads(pickle.dumps(pb))
    np.testing.assert_array_equal(pb2.close, pb.close)


def test_perm_seed():
    assert perm_seed(12345, 0) == 12345
    assert perm_seed(12345, 999) == 13344
    assert perm_seed(np.int64(7), np.int32(3)) == 10
    assert type(perm_seed(np.int64(7), 3)) is int
    with pytest.raises(ValueError):
        perm_seed(1.5, 0)
    with pytest.raises(ValueError):
        perm_seed(1, None)


# ---------------------------------------------------------------------------
# Validierung
# ---------------------------------------------------------------------------
def test_validierung_start_und_laenge():
    o, h, l, c, v = gappy_series(10, 0)
    for bad in (0, -1, 10, 11):
        with pytest.raises(ValueError, match="start"):
            permute_ohlc(o, h, l, c, bad, 0)
    for bad in (1.0, "1", None, True):
        with pytest.raises(ValueError, match="start"):
            permute_ohlc(o, h, l, c, bad, 0)
    permute_ohlc(o, h, l, c, np.int64(9), 0)  # numpy-Integer ok
    for n in (0, 1):
        with pytest.raises(ValueError, match="2 Bars"):
            permute_ohlc(o[:n], h[:n], l[:n], c[:n], 1, 0)
    with pytest.raises(ValueError, match="gleich lang"):
        permute_ohlc(o, h, l, c[:-1], 1, 0)
    with pytest.raises(ValueError, match="eindimensional"):
        permute_ohlc(o.reshape(2, 5), h.reshape(2, 5), l.reshape(2, 5), c.reshape(2, 5), 1, 0)
    b = Bars(_frame(o, h, l, c, v), "X", "1h", "csv")
    with pytest.raises(ValueError, match="start"):
        permute_bars(b, 0, 0)
    with pytest.raises(ValueError, match="start"):
        permute_bars(b, 10, 0)


def test_validierung_seed():
    o, h, l, c, v = gappy_series(10, 0)
    for bad in (-1, None, 1.5, "3", False):
        with pytest.raises(ValueError, match="seed"):
            permute_ohlc(o, h, l, c, 1, bad)


@pytest.mark.parametrize("col", [0, 1, 2, 3])
@pytest.mark.parametrize("value", [0.0, -1.0, np.nan, np.inf])
@pytest.mark.parametrize("pos", [0, 5])
def test_validierung_preise_dataerror(col, value, pos):
    arrs = [a.copy() for a in gappy_series(10, 0)[:4]]
    arrs[col][pos] = value
    with pytest.raises(DataError, match="ungueltiger Preis"):
        permute_ohlc(*arrs, 3, 0)
    v = np.ones(10)
    with pytest.raises(DataError):
        permute_bars(Bars(_frame(*arrs, v), "X", "1h", "csv"), 3, 0)


def test_dataerror_ist_runtimeerror():
    assert issubclass(DataError, RuntimeError)


# ---------------------------------------------------------------------------
# Statistik: Permutation zerstoert die Autokorrelation
# ---------------------------------------------------------------------------
def _acf(r, lag):
    r = r - r.mean()
    return float(np.dot(r[:-lag], r[lag:]) / np.dot(r, r))


def test_permutation_zerstoert_autokorrelation():
    """make_synthetic(edge=1.0) hat persistente Drift-Regime -> positive Autokorrelation
    der Returns (Lag 1 ca. 0.08, Summe Lag 1..10 ca. 0.8). Nach der Permutation (start=1)
    liegt sie im Mittel ueber Seeds bei ~0 (Standardfehler je Permutation ~1/sqrt(n))."""
    for data_seed in (1, 2):
        o, h, l, c, v = synthetic_series(8760, data_seed, edge=1.0)
        r = np.diff(np.log(c))
        a1 = _acf(r, 1)
        s10 = sum(_acf(r, k) for k in range(1, 11))
        assert a1 > 0.05 and s10 > 0.4
        pa, ps = [], []
        for s in range(20):
            r2 = np.diff(np.log(permute_ohlc(o, h, l, c, 1, perm_seed(500, s))[3]))
            pa.append(_acf(r2, 1))
            ps.append(sum(_acf(r2, k) for k in range(1, 11)))
        assert abs(np.mean(pa)) < 0.01 and np.mean(pa) < 0.2 * a1
        assert max(pa) < a1
        assert abs(np.mean(ps)) < 0.1 * s10
