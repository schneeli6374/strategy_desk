"""Black-Box-Tests Phase 4b (SPEC §6, §11, §13; Vertrag Phase 4b), nur aus SPEC und Vertrag.

Geprueft werden walkforward.py (fold_bounds, run_walkforward, walkforward_value, gate3)
sowie gates.gate4 und gates.run_gates ausschliesslich ueber ihre Vertrags-API; der
Quelltext dieser Teile wurde fuer diese Tests NICHT gelesen. Erwartungswerte stammen aus
einer eigenen Referenzimplementierung direkt aus dem Vertragstext, gebaut nur aus den
fertigen Modulen der Phasen 1-4a (engine.returns_matrix/unit_returns, sweep.sweep_matrix,
metrics, permute.permute_bars, split.split_dev_wf).

1. Walk-forward-Referenz (Vertrag "Exakte Walk-forward-Definition"): zeitbasierte
   Fold-Grenzen, 1/3-Regel fuer die letzte Fold, Trainingsfenster R[:, a_k:b_k-1], Wahl per
   sweep_matrix, zusammengesetzte Positionsreihe, OOS-Returns ueber engine.unit_returns.
   Vergleich mit run_walkforward auf mehreren Serien/Templates (inkl. 2D-Gitter).
2. SPEC §11: Folds ueberlappen nicht und luecken nicht; OOS-Daten (Bars >= b_k) aendern die
   Wahl der Fold k nie (fuer jede Fold, drei Arten von Stoerung, mit Nachweis, dass ein
   Trainingsfenster mit nur EINEM Return zu viel die Wahl sehr wohl aendern wuerde);
   Mindestlaenge der letzten Fold (genau 1/3 -> behalten, knapp darunter -> verworfen).
3. Gate 3: Schwellen inklusiv (">=") und Gruende in fester Reihenfolge gegen eigene Rechnung.
4. Gate 4: Bars < D bitgleich in jeder Permutation, p-Wert gegen eigene Rechnung (real =
   WF-Wert, perm_i = WF-Wert auf permute_bars(full, D, seed4 + i)), fruehe Abbrueche,
   alpha-Wechsel exakt bei 730 Tagen OOS, Unbestehbar-Vorabpruefung, workers 1 == 2.
5. run_gates: Reihenfolge 1 -> 2 -> 3 -> 4, Abbruch beim ersten Durchfall, Gate 4 nutzt real
   aus Gate 3.
6. Plant/Null: Trend-Edge + Trendfolger besteht Gate 3 in der Mehrheit; Zufallsmarkt liefert
   in Gate 4 keine systematisch kleinen p-Werte.

Statistische Begruendung Null-Test Gate 4 (test_null_gate4_*): make_synthetic(edge=None)
erzeugt i.i.d. Bars (Gap = 0 exakt, Tripel (rh, rl, rc) und Volumen je Bar unabhaengig
gleichverteilt). Gate 4 permutiert nur die Bars ab D mit einer von den Daten unabhaengigen
Zufallspermutation; die Bars vor D bleiben gleich. Fuer eine i.i.d.-Folge hat die permutierte
Folge dieselbe gemeinsame Verteilung wie die echte, also sind (real, perm_1..perm_n)
austauschbar und der Rang des echten Werts ist gleichverteilt (Gleichstand zaehlt konservativ
fuer die Permutation). Daher gilt je Lauf exakt P(p <= k/(n+1)) <= k/(n+1), unabhaengig von
Template, Gitter, Plateau-Wahl und Fold-Aufteilung. Mit n = 39 und Schwelle 0.1 ist die Zahl
der "kleinen" p-Werte ueber N = 6 unabhaengige Seeds hoechstens Binomial(6, 0.1)-verteilt:
P(>= 3) = 0.0159. Zusaetzlich: mittleres p ueber 6 Laeufe hat unter H0 Erwartung 0.5125 und
Std ca. 0.289/sqrt(6) = 0.118; Schranke mean(p) >= 0.2 liegt ca. 2.7 Std darunter
(P < 0.5 %, Normalapproximation). Eine kaputte Kette (z. B. echte Daten anders behandelt
als Permutationen, Lookahead nur auf echten Daten) liefert p ~ 1/40 in fast jedem Lauf und
faellt durch beide Schranken.

Plant Gate 3 (test_plant_gate3_*): make_synthetic(edge=0.5) hat persistente Drift-Regime
(im Mittel ca. 120 Bars); tsmom/ema_cross verdienen im Mittel |mu| je Bar abzueglich
Verzoegerung und Kosten (Kalibrierung laut data.make_synthetic: edge=0.5 -> Sharpe ca.
2..3.5, PF ca. 1.15..1.25 auf 4h-Daten; Schwellen Gate 3: PF 1.10, Sharpe 0.5). Mit der
eigenen Referenz bestehen alle 5 Seeds je Template (OOS-Sharpe 2.3..4.9); verlangt wird
nur die Mehrheit (>= 4 von 5), damit der Test nicht an einem einzelnen Seed haengt.
"""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd
import pytest

from strategy_desk import engine, metrics, strategies
from strategy_desk.config import Config, bars_per_year, tf_hours
from strategy_desk.data import Bars, make_synthetic
from strategy_desk.net import DataError
from strategy_desk.sweep import sweep_matrix

pytestmark = pytest.mark.filterwarnings("error")

DAY = pd.Timedelta(days=1)
RTOL = 1e-12


def _wf():
    return pytest.importorskip("strategy_desk.walkforward")


def _gates():
    gates = pytest.importorskip("strategy_desk.gates")
    if not hasattr(gates, "gate4") or not hasattr(gates, "run_gates"):
        pytest.skip("gates.gate4 / gates.run_gates noch nicht vorhanden")
    return gates


def _split_mod():
    return pytest.importorskip("strategy_desk.split")


def _permute():
    return pytest.importorskip("strategy_desk.permute")


def _quiet(*args, **kwargs):
    """Fortschritts-Callback, der nichts ausgibt (beliebige Signatur)."""
    return None


# ---------------------------------------------------------------------------
# Daten- und Config-Helfer
# ---------------------------------------------------------------------------
def _syn(tf, n, seed, edge=None, start="2021-01-01"):
    """Synthetische Bars (make_synthetic, Phase 1) mit festem Start (regelmaessiger Index)."""
    return Bars(make_synthetic(tf, n, seed, edge, start=start), "SYN", tf, "synthetic")


def _bars_from_arrays(like, o, h, lw, c, v, index=None):
    idx = like.df.index.copy() if index is None else index
    df = pd.DataFrame({"open": o, "high": h, "low": lw, "close": c, "volume": v}, index=idx)
    return Bars(df, like.symbol, like.tf, like.source)


def _drop_rows(bars, rows):
    """Neues Bars-Objekt ohne die angegebenen Zeilen (Luecke im Zeitindex)."""
    keep = np.ones(len(bars), dtype=bool)
    keep[np.asarray(rows)] = False
    df = bars.df.iloc[np.flatnonzero(keep)].copy(deep=True)
    return Bars(df, bars.symbol, bars.tf, bars.source)


def _cfg(train_days=120, step=20, wf_min=60, perm4=20, objective="pf", **gates):
    cfg = Config()
    cfg.train_days = train_days
    cfg.perm4 = perm4
    cfg.engine.objective = objective
    cfg.gates.wf_step_days = step
    cfg.gates.wf_min_days = wf_min
    for k, v in gates.items():
        if k.startswith("sweep_"):
            setattr(cfg.sweep, k[len("sweep_"):], v)
        else:
            setattr(cfg.gates, k, v)
    return cfg.validate()


def _times(n, tf="4h", start="2022-01-01"):
    start_ms = int(pd.Timestamp(start, tz="UTC").value // 1_000_000)
    ms = start_ms + np.arange(n, dtype=np.int64) * int(tf_hours(tf) * 3600 * 1000)
    return pd.DatetimeIndex(pd.to_datetime(ms, unit="ms", utc=True), name="t")


# ---------------------------------------------------------------------------
# Referenzimplementierung (direkt aus dem Vertragstext)
# ---------------------------------------------------------------------------
class NoFold(Exception):
    pass


def ref_fold_bounds(times, D, train_days, step_days, last_min_frac, bar_hours):
    """b_0 = D; e_k = erster Index mit T >= T_{b_k} + step (oder n); b_{k+1} = e_k;
    a_k = erster Index mit T >= T_{b_k} - train_days. Letzte Fold nur behalten, wenn
    T_{e-1} - T_b + Bar-Laenge >= last_min_frac * step Tage."""
    times = pd.DatetimeIndex(times)
    n = len(times)
    bar = pd.Timedelta(hours=bar_hours)
    out = []
    b = int(D)
    while b < n:
        e = int(times.searchsorted(times[b] + pd.Timedelta(days=step_days), side="left"))
        a = int(times.searchsorted(times[b] - pd.Timedelta(days=train_days), side="left"))
        out.append((a, b, e))
        b = e
    dropped = False
    if out:
        a, b, e = out[-1]
        span_days = (times[e - 1] - times[b] + bar) / DAY
        if span_days < last_min_frac * step_days:
            out.pop()
            dropped = True
    if not out:
        raise NoFold()
    return out, dropped


def ref_walkforward(full, D, tpl, cfg, R=None, P=None, leak=0):
    """Walk-forward laut Vertrag. leak > 0 nur fuer die Gegenprobe (Trainingsfenster
    R[:, a_k : b_k - 1 + leak], also leak Returns zu viel - NICHT vertragskonform)."""
    grid, shape = tpl.grid()
    if R is None or P is None:
        R, P = engine.returns_matrix(full, tpl.position_fn, grid, cfg.engine, return_positions=True)
    g = cfg.gates
    bh = tf_hours(full.tf)
    bounds, dropped = ref_fold_bounds(full.times, D, cfg.train_days, g.wf_step_days,
                                      g.wf_last_fold_min_frac, bh)
    bpy = bars_per_year(full.tf)
    cap = cfg.engine.pf_cap
    obj = cfg.engine.objective
    n = len(full)
    pos_s = np.zeros(n, dtype=np.float64)
    folds = []
    for k, (a, b, e) in enumerate(bounds):
        Rtr = R[:, a:b - 1 + leak]
        if Rtr.shape[1] < 2:
            raise DataError("weniger als 2 Trainings-Returns")
        sw = sweep_matrix(Rtr, grid, shape, obj, bpy, cfg.engine, cfg.sweep, tpl.name)
        c = int(sw.chosen_idx)
        pos_s[b - 1:e - 1] = P[c, b - 1:e - 1]
        folds.append({"k": k, "a": a, "b": b, "e": e, "c": c, "params": dict(sw.chosen_params),
                      "value_train": sw.value_at, "plateau_ok": bool(sw.plateau_ok)})
    r_full = engine.unit_returns(full.close, pos_s, cfg.engine, full.tf)
    b0, e_last = bounds[0][1], bounds[-1][2]
    oos = r_full[b0 - 1:e_last - 1]
    oos_pos = pos_s[b0 - 1:e_last - 1]
    for f in folds:
        fr = r_full[f["b"] - 1:f["e"] - 1]
        f["log_sum"] = float(metrics.total_log_return(fr))
        f["ret"] = math.expm1(f["log_sum"])
        f["pf"] = float(metrics.profit_factor(fr, cap))
        f["sharpe"] = float(metrics.sharpe(fr, bpy))
        f["profitable"] = f["log_sum"] > 0.0
    stats = metrics.perf_stats(oos, oos_pos, bpy, cap)
    stats["profitable_folds_frac"] = sum(1 for f in folds if f["profitable"]) / len(folds)
    stats["n_folds"] = len(folds)
    times = full.times
    oos_days = (times[e_last - 1] - times[b0] + pd.Timedelta(hours=bh)) / DAY
    return {"bounds": bounds, "dropped": dropped, "folds": folds, "pos_s": pos_s,
            "oos": oos, "oos_pos": oos_pos, "stats": stats, "b0": b0, "e_last": e_last,
            "value": metrics.metric(oos, obj, bpy, cap), "oos_days": float(oos_days),
            "R": R, "P": P}


def ref_gate3_kinds(stats, g):
    """Verletzte Kriterien in fester Reihenfolge (leer = bestanden)."""
    kinds = []
    if not stats["pf"] >= g.g3_min_pf:
        kinds.append("pf")
    if not stats["sharpe"] >= g.g3_min_sharpe:
        kinds.append("sharpe")
    if not math.expm1(stats["total_log_return"]) > 0.0:
        kinds.append("ret")
    if not stats["profitable_folds_frac"] >= g.g3_min_profitable_folds:
        kinds.append("folds")
    return kinds


def ref_gate4(full, D, tpl, cfg, real=None):
    """Gate 4 laut Vertrag inkl. Unbestehbar-Pruefung, Bloecken und fruehem Abbruch."""
    perm = _permute()
    g = cfg.gates
    n = int(cfg.perm4)
    wf = ref_walkforward(full, D, tpl, cfg)
    if real is None:
        real = wf["value"]
    alpha = g.g4_alpha_short if wf["oos_days"] < g.g4_long_oos_days else g.g4_alpha_long
    out = {"real": real, "alpha": alpha, "oos_days": wf["oos_days"], "n": n}
    if 1.0 / (1.0 + n) >= alpha:
        out.update(unpassable=True, values=np.zeros(0), done=0, early=False, passed=False)
        return out
    vals = []
    early = False
    cond = False
    while len(vals) < n:
        for i in range(len(vals), min(len(vals) + g.chunk_size, n)):
            pb = perm.permute_bars(full, D, perm.perm_seed(g.seed4, i))
            vals.append(ref_walkforward(pb, D, tpl, cfg)["value"])
        hits = int(np.count_nonzero(np.asarray(vals) >= real))
        cond = (1.0 + hits) / (1.0 + n) >= alpha
        if cond and len(vals) < n:
            early = True
            break
    hits = int(np.count_nonzero(np.asarray(vals) >= real))
    p = (1.0 + hits) / (1.0 + n)
    out.update(unpassable=False, values=np.asarray(vals), done=len(vals), hits=hits, p=p,
               early=early, cond_final=cond and not early, passed=(not early) and p < alpha)
    return out


# ---------------------------------------------------------------------------
# Vergleich Implementierung <-> Referenz
# ---------------------------------------------------------------------------
def _bounds_of(res):
    return [(int(f.a), int(f.b), int(f.e)) for f in res.folds]


def _check_wf(res, ref, full, cfg):
    times = full.times
    bpy = bars_per_year(full.tf)
    assert _bounds_of(res) == ref["bounds"]
    assert bool(res.dropped_last) == ref["dropped"]
    assert int(res.D) == ref["b0"]
    assert res.objective == cfg.engine.objective
    assert len(res.folds) == len(ref["folds"])
    for f, rf in zip(res.folds, ref["folds"]):
        a, b, e = rf["a"], rf["b"], rf["e"]
        assert int(f.k) == rf["k"]
        assert f.train_start_time == times[a]
        assert f.train_end_time == times[b - 1]
        assert f.oos_start_time == times[b]
        assert f.oos_end_time == times[e - 1]
        assert int(f.n_train_returns) == b - 1 - a
        assert int(f.n_oos) == e - b
        assert int(f.chosen_idx) == rf["c"], "Fold %d: andere Parameterwahl" % rf["k"]
        assert dict(f.params) == rf["params"]
        assert bool(f.plateau_ok) == rf["plateau_ok"]
        assert f.value_train == pytest.approx(rf["value_train"], rel=RTOL, abs=1e-15)
        assert f.oos_log_return == pytest.approx(rf["log_sum"], rel=1e-12, abs=1e-12)
        assert f.oos_return == pytest.approx(rf["ret"], rel=1e-12, abs=1e-12)
        assert f.oos_pf == pytest.approx(rf["pf"], rel=1e-9, abs=1e-12)
        assert f.oos_sharpe == pytest.approx(rf["sharpe"], rel=1e-9, abs=1e-9)
        if abs(rf["log_sum"]) > 1e-9:
            assert bool(f.profitable) == rf["profitable"]
    oos = np.asarray(res.oos_returns, dtype=np.float64)
    assert oos.shape == ref["oos"].shape == (ref["e_last"] - ref["b0"],)
    np.testing.assert_array_equal(oos, ref["oos"])          # bitgleich (elementweise Engine)
    assert len(res.oos_positions) == len(oos)
    pd.testing.assert_index_equal(pd.DatetimeIndex(res.oos_times),
                                  pd.DatetimeIndex(times[ref["b0"]:ref["e_last"]]), check_names=False)
    st, rst = res.stats, ref["stats"]
    for key in ("pf", "sharpe", "total_return", "total_log_return", "max_drawdown", "mean", "std"):
        assert st[key] == pytest.approx(rst[key], rel=RTOL, abs=1e-15), key
    assert int(st["n_bars"]) == rst["n_bars"] == len(oos)
    assert int(st["n_folds"]) == rst["n_folds"]
    assert st["profitable_folds_frac"] == pytest.approx(rst["profitable_folds_frac"], rel=1e-15)
    assert res.value == pytest.approx(ref["value"], rel=RTOL, abs=1e-15)
    assert res.value == metrics.metric(oos, cfg.engine.objective, bpy, cfg.engine.pf_cap)
    assert float(res.oos_days) == pytest.approx(ref["oos_days"], rel=1e-12)


# ===========================================================================
# 1. fold_bounds und run_walkforward gegen die Referenz
# ===========================================================================
@pytest.mark.parametrize("n,D,train,step,tf", [
    (2000, 720, 120, 20, "4h"),     # 1280 WF-Bars = 213.3 Tage -> letzte Fold 13.3 Tage (>= 6.67)
    (2000, 720, 30, 7, "4h"),       # Trainingsfenster kuerzer als Dev (a_k > 0 schon in Fold 0)
    (3000, 2880, 120, 30, "1h"),    # 120 Bars WF = 5 Tage < 10 -> keine Fold -> InsufficientData
    (900, 300, 300, 30, "1d"),      # 600 Tage = 20 Folds genau, nichts verworfen
    (905, 300, 300, 30, "1d"),      # letzte Fold 5 Tage < 10 -> verworfen
])
def test_fold_bounds_matches_reference(n, D, train, step, tf):
    wf = _wf()
    times = _times(n, tf)
    try:
        exp, dropped = ref_fold_bounds(times, D, train, step, 1.0 / 3.0, tf_hours(tf))
    except NoFold:
        split = _split_mod()
        with pytest.raises(split.InsufficientData):
            wf.fold_bounds(times, D, train, step, 1.0 / 3.0, tf_hours(tf))
        return
    got, got_dropped = wf.fold_bounds(times, D, train, step, 1.0 / 3.0, tf_hours(tf))
    assert [tuple(int(x) for x in f) for f in got] == exp
    assert bool(got_dropped) == dropped


def test_fold_bounds_time_based_with_gaps_in_index():
    """Grenzen sind zeitbasiert (nicht Bar-Zaehlung): Luecken im Index verschieben e_k/a_k."""
    wf = _wf()
    times = _times(2400, "4h")
    keep = np.ones(2400, dtype=bool)
    keep[1000:1090] = False          # 15 Tage fehlen im WF-Bereich
    keep[300:330] = False            # 5 Tage fehlen im Trainingsbereich
    keep[2290:2300] = False
    t = times[keep]
    D = int(t.searchsorted(times[720]))
    exp, dropped = ref_fold_bounds(t, D, 60, 20, 1.0 / 3.0, 4.0)
    got, got_dropped = wf.fold_bounds(t, D, 60, 20, 1.0 / 3.0, 4.0)
    got = [tuple(int(x) for x in f) for f in got]
    assert got == exp and bool(got_dropped) == dropped
    # zur Sicherheit: die Referenz unterscheidet sich hier von einer reinen Bar-Zaehlung
    assert any(e - b != 120 for (_, b, e) in exp[:-1])
    for a, b, e in got:
        assert t[e - 1] < t[b] + pd.Timedelta(days=20) <= (t[e] if e < len(t) else t[-1] + pd.Timedelta(days=1e4))
        assert t[a] >= t[b] - pd.Timedelta(days=60) and (a == 0 or t[a - 1] < t[b] - pd.Timedelta(days=60))


@pytest.mark.parametrize("tf,step,bars_kept,bars_dropped", [
    ("4h", 30, 60, 59),     # 1/3 * 30 Tage = 10 Tage = 60 Bars a 4h
    ("4h", 15, 30, 29),     # 5 Tage = 30 Bars
    ("1d", 30, 10, 9),      # 10 Tage = 10 Bars a 1d
    ("1h", 3, 24, 23),      # 1 Tag = 24 Bars a 1h
])
def test_last_fold_one_third_rule_boundary(tf, step, bars_kept, bars_dropped):
    """Letzte Fold mit Spanne genau 1/3 Schritt -> behalten; eine Bar weniger -> verworfen."""
    wf = _wf()
    per_step = int(round(step * 24 / tf_hours(tf)))
    D = 3 * per_step
    for tail, keep in ((bars_kept, True), (bars_dropped, False)):
        n = D + 4 * per_step + tail
        times = _times(n, tf)
        exp, dropped = ref_fold_bounds(times, D, step, step, 1.0 / 3.0, tf_hours(tf))
        assert len(exp) == (5 if keep else 4) and dropped == (not keep)   # Referenz-Voraussetzung
        got, got_dropped = wf.fold_bounds(times, D, step, step, 1.0 / 3.0, tf_hours(tf))
        got = [tuple(int(x) for x in f) for f in got]
        assert got == exp, "tail=%d" % tail
        assert bool(got_dropped) == (not keep)
        assert got[-1][2] == (n if keep else n - tail)


def test_fold_bounds_no_fold_possible_raises_insufficient_data():
    wf = _wf()
    split = _split_mod()
    times = _times(800, "4h")
    with pytest.raises(split.InsufficientData):          # WF-Bereich 59 Bars < 10 Tage
        wf.fold_bounds(times, 800 - 59, 30, 30, 1.0 / 3.0, 4.0)
    with pytest.raises(split.InsufficientData):          # kein WF-Bar
        wf.fold_bounds(times, 800, 30, 30, 1.0 / 3.0, 4.0)


WF_CASES = [
    # (template, tf, n, seed, edge, train, step, objective)
    ("tsmom", "4h", 2000, 11, 0.5, 120, 20, "pf"),
    ("donchian", "1h", 3600, 12, 0.75, 60, 10, "pf"),
    ("ema_cross", "4h", 1900, 13, 0.5, 120, 15, "pf"),        # 2D-Gitter 10 x 6
    ("ema_cross", "4h", 1900, 14, None, 90, 30, "sharpe"),    # 2D, Ziel sharpe, Zufallsmarkt
    ("rsi_revert", "4h", 1600, 15, None, 100, 20, "pf"),      # 2D 5 x 5
    ("zscore_revert", "1d", 700, 16, 0.5, 365, 30, "sharpe"),  # 1d, Trainingsfenster = Dev
]


@pytest.mark.parametrize("name,tf,n,seed,edge,train,step,obj", WF_CASES)
def test_run_walkforward_matches_reference(name, tf, n, seed, edge, train, step, obj):
    wf = _wf()
    split = _split_mod()
    full = _syn(tf, n, seed, edge)
    cfg = _cfg(train_days=train, step=step, wf_min=30, objective=obj)
    sp = split.split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
    D = sp.dev_end
    tpl = strategies.get(name)
    ref = ref_walkforward(full, D, tpl, cfg)
    assert len(ref["folds"]) >= 3
    res = wf.run_walkforward(full, D, tpl, cfg)
    _check_wf(res, ref, full, cfg)
    # Folds ueberlappen nicht und luecken nicht (SPEC §11)
    bnd = _bounds_of(res)
    assert bnd[0][1] == D
    for (a1, b1, e1), (a2, b2, e2) in zip(bnd, bnd[1:]):
        assert b2 == e1
    assert all(a <= b - 3 and b < e for a, b, e in bnd)
    # Positionsreihe der OOS-Bars = zusammengesetzte Reihe pos_s[b0-1 : e_last-1]
    # (oos_positions[j] gehoert zu oos_returns[j]; r[t] nutzt pos[t])
    np.testing.assert_array_equal(np.asarray(res.oos_positions, dtype=np.float64), ref["oos_pos"])


def test_run_walkforward_fold0_uses_whole_dev_window_when_train_equals_dev():
    """train_days = Dev-Laenge -> a_0 = 0 und Trainings-Returns = R[:, 0:D-1]."""
    wf = _wf()
    split = _split_mod()
    full = _syn("4h", 1500, 21, 0.5)
    cfg = _cfg(train_days=150, step=20, wf_min=30)
    sp = split.split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
    res = wf.run_walkforward(full, sp.dev_end, strategies.get("tsmom"), cfg)
    f0 = res.folds[0]
    assert (int(f0.a), int(f0.b)) == (0, sp.dev_end)
    assert int(f0.n_train_returns) == sp.dev_end - 1
    tpl = strategies.get("tsmom")
    grid, shape = tpl.grid()
    dev = split.dev_bars(full, sp)
    R_dev = engine.returns_matrix(dev, tpl.position_fn, grid, cfg.engine)
    sw = sweep_matrix(R_dev[:, :sp.dev_end - 1], grid, shape, "pf", bars_per_year("4h"),
                      cfg.engine, cfg.sweep, tpl.name)
    assert int(f0.chosen_idx) == sw.chosen_idx


def test_run_walkforward_reuses_R_P_and_walkforward_value_identical():
    wf = _wf()
    full = _syn("4h", 1800, 22, 0.5)
    cfg = _cfg(train_days=100, step=20, wf_min=30)
    tpl = strategies.get("ema_cross")
    D = 600
    grid, _ = tpl.grid()
    R, P = engine.returns_matrix(full, tpl.position_fn, grid, cfg.engine, return_positions=True)
    a = wf.run_walkforward(full, D, tpl, cfg)
    b = wf.run_walkforward(full, D, tpl, cfg, R=R, P=P)
    assert _bounds_of(a) == _bounds_of(b)
    assert [int(f.chosen_idx) for f in a.folds] == [int(f.chosen_idx) for f in b.folds]
    np.testing.assert_array_equal(np.asarray(a.oos_returns), np.asarray(b.oos_returns))
    assert a.value == b.value
    v = wf.walkforward_value(full, D, tpl, cfg)
    assert isinstance(v, float)
    assert v == a.value                                    # bitgleich laut Vertrag
    # Determinismus: zweiter Lauf auf frischem Bars-Objekt identisch
    c = wf.run_walkforward(_syn("4h", 1800, 22, 0.5), D, tpl, cfg)
    np.testing.assert_array_equal(np.asarray(a.oos_returns), np.asarray(c.oos_returns))
    _check_wf(a, ref_walkforward(full, D, tpl, cfg), full, cfg)


def test_run_walkforward_dropped_last_fold_is_not_oos():
    """Verworfene letzte Fold: ihre Bars zaehlen nicht als OOS (oos_returns endet bei e_last-1)."""
    wf = _wf()
    cfg = _cfg(train_days=60, step=30, wf_min=30)
    D = 360
    n = D + 3 * 180 + 59                   # 3 volle Folds + 59 Bars (< 10 Tage) Rest
    full = _syn("4h", n, 23, 0.5)
    tpl = strategies.get("tsmom")
    ref = ref_walkforward(full, D, tpl, cfg)
    assert ref["dropped"] and ref["e_last"] == n - 59
    res = wf.run_walkforward(full, D, tpl, cfg)
    assert res.dropped_last
    assert len(res.folds) == 3
    assert len(res.oos_returns) == 3 * 180
    assert float(res.oos_days) == pytest.approx(90.0, rel=1e-12)
    _check_wf(res, ref, full, cfg)
    # mit einer Bar mehr (60 = genau 10 Tage) wird die Fold behalten
    full2 = _syn("4h", n + 1, 23, 0.5)
    res2 = wf.run_walkforward(full2, D, tpl, cfg)
    assert not res2.dropped_last and len(res2.folds) == 4
    assert len(res2.oos_returns) == 3 * 180 + 60
    assert float(res2.oos_days) == pytest.approx(100.0, rel=1e-12)
    _check_wf(res2, ref_walkforward(full2, D, tpl, cfg), full2, cfg)


def test_run_walkforward_irregular_index_matches_reference():
    wf = _wf()
    base = _syn("4h", 2100, 24, 0.5)
    full = _drop_rows(base, list(range(950, 1010)) + list(range(1500, 1530)))
    cfg = _cfg(train_days=90, step=20, wf_min=30)
    D = 540
    tpl = strategies.get("donchian")
    ref = ref_walkforward(full, D, tpl, cfg)
    res = wf.run_walkforward(full, D, tpl, cfg)
    _check_wf(res, ref, full, cfg)


def test_run_walkforward_cost_at_fold_boundaries():
    """Fee/Slippage an Fold-Grenzen: OOS-Return an Bar b_k - 1 = Return der zusammen-
    gesetzten Reihe (Umsatz relativ zur Position der Vorfold), Einstieg an b_0 - 1 aus flat."""
    wf = _wf()
    full = _syn("4h", 1900, 13, 0.5)
    cfg = _cfg(train_days=120, step=15, wf_min=30)
    tpl = strategies.get("ema_cross")
    D = 720
    ref = ref_walkforward(full, D, tpl, cfg)
    res = wf.run_walkforward(full, D, tpl, cfg)
    oos = np.asarray(res.oos_returns, dtype=np.float64)
    close = full.close
    lr = np.log(close[1:] / close[:-1])
    cost = cfg.engine.cost_per_side
    f = cfg.engine.funding_per_bar(full.tf)
    pos_s = ref["pos_s"]
    b0 = ref["b0"]
    checked_switch = False
    for fold in ref["folds"]:
        t = fold["b"] - 1
        prev = pos_s[t - 1]
        exp = pos_s[t] * lr[t] - abs(pos_s[t] - prev) * cost - pos_s[t] * f
        assert oos[t - (b0 - 1)] == pytest.approx(exp, rel=1e-12, abs=1e-15)
        R_row = ref["R"][fold["c"], t]
        if fold["k"] > 0 and ref["P"][fold["c"], t - 1] != prev:
            checked_switch = True
            assert oos[t - (b0 - 1)] != R_row          # nicht einfach die R-Zeile
    first = ref["folds"][0]
    assert pos_s[b0 - 2] == 0.0
    assert oos[0] == pytest.approx(pos_s[b0 - 1] * lr[b0 - 1] - abs(pos_s[b0 - 1]) * cost
                                   - pos_s[b0 - 1] * f, rel=1e-12, abs=1e-15)
    assert first["b"] == b0
    assert checked_switch, "Testdaten ohne Positionswechsel an einer Fold-Grenze"


def test_run_walkforward_less_than_two_training_returns_is_data_error():
    """< 2 Trainings-Returns -> DataError; genau 2 sind erlaubt (1d: train_days=3 -> b-1-a = 2)."""
    wf = _wf()
    full = _syn("1d", 300, 25, 0.5)
    tpl = strategies.get("tsmom")
    for train in (1, 2):
        cfg = _cfg(train_days=train, step=30, wf_min=30)
        with pytest.raises(DataError):
            wf.run_walkforward(full, 150, tpl, cfg)
    cfg = _cfg(train_days=3, step=30, wf_min=30)
    res = wf.run_walkforward(full, 150, tpl, cfg)
    assert all(int(f.n_train_returns) == 2 for f in res.folds)
    _check_wf(res, ref_walkforward(full, 150, tpl, cfg), full, cfg)


# ===========================================================================
# 2. SPEC §11: OOS-Daten nie zur Parameterwahl derselben Fold
# ===========================================================================
def _perturb_from(full, k, mode):
    """Veraendert alle Bars mit Index >= k, Bars < k bleiben bitgleich."""
    o, h, lw, c, v = (x.copy() for x in (full.open, full.high, full.low, full.close, full.volume))
    if mode == "jump":           # Sprung +60 % am Close von Bar k (und alles danach)
        fac = np.full(len(c) - k, 1.6)
    elif mode == "crash":        # -40 % und danach starker Abwaertstrend
        fac = 0.6 * np.exp(-0.01 * np.arange(len(c) - k))
    elif mode == "perm":
        return _permute().permute_bars(full, k, 4242 + k)
    else:
        raise ValueError(mode)
    for arr in (o, h, lw, c):
        arr[k:] = arr[k:] * fac
    v[k:] = v[k:] * 3.0
    return _bars_from_arrays(full, o, h, lw, c, v)


@pytest.mark.parametrize("name,obj", [("ema_cross", "pf"), ("tsmom", "sharpe"), ("donchian", "pf")])
def test_oos_bars_never_change_choice_of_same_fold(name, obj):
    """Fuer jede Fold k: Bars >= b_k veraendert -> Wahl der Folds 0..k unveraendert
    (Trainings-Returns r[a_k .. b_k-2] haengen nur von Bars <= b_k-1 ab)."""
    wf = _wf()
    full = _syn("4h", 1700, 31, 0.5)
    cfg = _cfg(train_days=90, step=20, wf_min=30, objective=obj)
    D = 540
    tpl = strategies.get(name)
    base = wf.run_walkforward(full, D, tpl, cfg)
    ref = ref_walkforward(full, D, tpl, cfg)
    assert [int(f.chosen_idx) for f in base.folds] == [f["c"] for f in ref["folds"]]
    leak_sensitive = False
    for k, fold in enumerate(ref["folds"]):
        b = fold["b"]
        for mode in ("jump", "crash", "perm"):
            pert = _perturb_from(full, b, mode)
            assert np.array_equal(pert.df.iloc[:b].to_numpy(), full.df.iloc[:b].to_numpy())
            assert not np.array_equal(pert.close[b:], full.close[b:])
            res = wf.run_walkforward(pert, D, tpl, cfg)
            for j in range(k + 1):
                assert int(res.folds[j].chosen_idx) == int(base.folds[j].chosen_idx), (
                    "Fold %d: Wahl aendert sich, wenn Bars >= b_%d (%s) veraendert werden"
                    % (j, k, mode))
                assert res.folds[j].params == base.folds[j].params
                assert res.folds[j].value_train == base.folds[j].value_train
            # Gegenprobe: ein Trainingsfenster mit nur EINEM Return zu viel (r[b_k-1],
            # haengt von close[b_k] ab) wuerde hier die Wahl aendern -> der Test ist scharf.
            if not leak_sensitive:
                c0 = ref_walkforward(full, D, tpl, cfg, leak=1)["folds"][k]["c"]
                c1 = ref_walkforward(pert, D, tpl, cfg, leak=1)["folds"][k]["c"]
                leak_sensitive = c0 != c1
    assert leak_sensitive, "Stoerungen zu schwach, um ein Off-by-one-Leck zu erkennen"


# ===========================================================================
# 3. Gate 3
# ===========================================================================
NUM = r"(-?\d+(?:\.\d+)?)"
G3_PATTERNS = {
    "pf": re.compile(r"WF-PF " + NUM + r" < " + NUM),
    "sharpe": re.compile(r"WF-Sharpe " + NUM + r" < " + NUM),
    "ret": re.compile(r"WF-Gesamtreturn " + NUM + r" ?% <= 0"),
    "folds": re.compile(r"nur " + NUM + r" ?% profitable Folds < " + NUM + r" ?%"),
}


def _close_to_printed(text, value):
    dec = len(text.split(".")[1]) if "." in text else 0
    return abs(float(text) - value) <= 0.5 * 10 ** (-dec) + 1e-9


def _check_gate3(res, full, sp, tpl, cfg):
    ref = ref_walkforward(full, sp.dev_end, tpl, cfg)
    st = ref["stats"]
    kinds = ref_gate3_kinds(st, cfg.gates)
    assert res.gate == 3
    assert res.name == "Walk-forward"
    assert res.passed == (not kinds)
    _check_wf(res.wf, ref, full, cfg)
    assert res.chosen_params == ref["folds"][-1]["params"]
    for key in ("pf", "sharpe", "total_return"):
        assert res.metrics[key] == pytest.approx(st[key], rel=RTOL, abs=1e-15)
    assert res.metrics["value"] == pytest.approx(ref["value"], rel=RTOL, abs=1e-15)
    assert res.metrics["objective"] == cfg.engine.objective
    assert float(res.metrics["oos_days"]) == pytest.approx(ref["oos_days"], rel=1e-12)
    if not kinds:
        assert res.reason == ""
        return kinds
    pos = []
    g = cfg.gates
    for kind in kinds:
        m = G3_PATTERNS[kind].search(res.reason)
        assert m, "Grund fuer %s fehlt in %r" % (kind, res.reason)
        pos.append(m.start())
        if kind == "pf":
            assert _close_to_printed(m.group(1), st["pf"]) and _close_to_printed(m.group(2), g.g3_min_pf)
        elif kind == "sharpe":
            assert _close_to_printed(m.group(1), st["sharpe"])
            assert _close_to_printed(m.group(2), g.g3_min_sharpe)
        elif kind == "ret":
            assert _close_to_printed(m.group(1), 100.0 * st["total_return"])
        else:
            assert _close_to_printed(m.group(1), 100.0 * st["profitable_folds_frac"])
            assert _close_to_printed(m.group(2), 100.0 * g.g3_min_profitable_folds)
    assert pos == sorted(pos), "Gruende nicht in fester Reihenfolge: %r" % res.reason
    for kind in set(G3_PATTERNS) - set(kinds):
        assert not G3_PATTERNS[kind].search(res.reason), "falscher Grund %s in %r" % (kind, res.reason)
    return kinds


G3_CASES = [
    # (template, seed, edge, objective, overrides)
    ("tsmom", 41, 1.0, "pf", {}),
    ("ema_cross", 42, 1.0, "sharpe", {"sweep_min_plateau_ratio": 1.0}),   # Plateau nur informativ
    ("tsmom", 43, None, "pf", {}),
    ("rsi_revert", 44, 0.75, "pf", {}),
    ("donchian", 45, None, "sharpe", {"g3_min_pf": 1.0, "g3_min_sharpe": -5.0}),
]


@pytest.mark.parametrize("name,seed,edge,obj,over", G3_CASES)
def test_gate3_matches_reference(name, seed, edge, obj, over):
    wf = _wf()
    split = _split_mod()
    full = _syn("4h", 2000, seed, edge)
    cfg = _cfg(train_days=120, step=20, wf_min=60, objective=obj, **over)
    sp = split.split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
    tpl = strategies.get(name)
    res = wf.gate3(full, sp, tpl, cfg)
    kinds = _check_gate3(res, full, sp, tpl, cfg)
    if over.get("sweep_min_plateau_ratio") == 1.0:
        # plateau_ok ist in Gate 3 nur informativ: keine Fold hat ein ok-Plateau, bestanden
        assert not any(bool(f.plateau_ok) for f in res.wf.folds)
        assert res.passed and not kinds


def test_gate3_thresholds_are_inclusive():
    """PF/Sharpe/profitable Folds: Grenzwert genau getroffen -> bestanden (">="),
    naechstgroessere Gleitkommazahl -> genau dieser Grund."""
    wf = _wf()
    split = _split_mod()
    full = _syn("4h", 2000, 41, 1.0)
    tpl = strategies.get("tsmom")
    cfg = _cfg(train_days=120, step=20, wf_min=60)
    sp = split.split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
    first = wf.gate3(full, sp, tpl, cfg)
    st = first.wf.stats
    assert st["total_return"] > 0 and st["profitable_folds_frac"] < 1.0   # Voraussetzungen
    exact = {"g3_min_pf": st["pf"], "g3_min_sharpe": st["sharpe"],
             "g3_min_profitable_folds": st["profitable_folds_frac"]}
    cfg_eq = _cfg(train_days=120, step=20, wf_min=60, **exact)
    res_eq = wf.gate3(full, sp, tpl, cfg_eq)
    assert res_eq.passed and res_eq.reason == ""
    for key, kind in (("g3_min_pf", "pf"), ("g3_min_sharpe", "sharpe"),
                      ("g3_min_profitable_folds", "folds")):
        over = dict(exact)
        over[key] = float(np.nextafter(exact[key], np.inf))
        cfg_hi = _cfg(train_days=120, step=20, wf_min=60, **over)
        res_hi = wf.gate3(full, sp, tpl, cfg_hi)
        assert not res_hi.passed, key
        assert G3_PATTERNS[kind].search(res_hi.reason), (key, res_hi.reason)
        for other in set(G3_PATTERNS) - {kind}:
            assert not G3_PATTERNS[other].search(res_hi.reason), (key, res_hi.reason)


def test_gate3_negative_total_return_and_all_reasons_in_order():
    wf = _wf()
    split = _split_mod()
    tpl = strategies.get("tsmom")
    cfg = _cfg(train_days=120, step=20, wf_min=60, g3_min_pf=5.0, g3_min_sharpe=10.0,
               g3_min_profitable_folds=1.0)
    found = None
    for seed in range(50, 60):
        full = _syn("4h", 2000, seed, None)
        sp = split.split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
        ref = ref_walkforward(full, sp.dev_end, tpl, cfg)
        if ref["stats"]["total_return"] < 0 and ref["stats"]["profitable_folds_frac"] < 1.0:
            found = (full, sp)
            break
    assert found is not None, "kein Zufallsmarkt mit negativem WF-Return gefunden"
    full, sp = found
    res = wf.gate3(full, sp, tpl, cfg)
    kinds = _check_gate3(res, full, sp, tpl, cfg)
    assert kinds == ["pf", "sharpe", "ret", "folds"]


# ===========================================================================
# 4. Gate 4
# ===========================================================================
def _check_gate4(res, ref, cfg):
    n = cfg.perm4
    assert res.gate == 4
    assert res.name == "WF-Permutation"
    assert res.n_perm == n
    assert res.metrics["real"] == pytest.approx(ref["real"], rel=RTOL, abs=1e-15)
    assert res.metrics["alpha"] == ref["alpha"]
    assert float(res.metrics["oos_days"]) == pytest.approx(ref["oos_days"], rel=1e-12)
    if ref["unpassable"]:
        assert not res.passed and res.n_perm_done == 0
        return
    assert res.n_perm_done == ref["done"]
    pv = np.asarray(res.perm_values, dtype=np.float64)
    assert pv.ndim == 1 and len(pv) >= ref["done"]
    np.testing.assert_allclose(pv[:ref["done"]], ref["values"], rtol=RTOL, atol=1e-15)
    if not ref["early"]:
        assert len(pv) == n
    assert res.p_value == ref["p"]
    assert res.metrics["p_value"] == ref["p"]
    assert res.metrics["hits"] == ref["hits"]
    assert res.metrics["n_perm"] == n and res.metrics["n_perm_done"] == ref["done"]
    # p-Formel explizit aus den gemeldeten Werten
    k = int(np.count_nonzero(pv[:ref["done"]] >= res.metrics["real"]))
    assert res.p_value == (1.0 + k) / (1.0 + n)
    if ref["early"]:
        assert res.early_stopped and not res.passed
    else:
        if not ref["cond_final"]:
            assert not res.early_stopped
        assert res.passed == (ref["p"] < ref["alpha"])
    assert (res.reason == "") == res.passed
    done = pv[:ref["done"]]
    assert res.metrics["perm_mean"] == pytest.approx(float(np.mean(done)), rel=1e-9, abs=1e-12)
    assert res.metrics["perm_max"] == pytest.approx(float(np.max(done)), rel=1e-12)
    assert res.metrics["min_p"] == pytest.approx(1.0 / (1.0 + n), rel=1e-15)


def test_gate4_permutations_keep_bars_before_D_bitwise():
    """Eigene Pruefung mit denselben Seeds perm_seed(seed4, i): Bars < D bitgleich, Bars >= D
    permutiert, Trainings-Returns von Fold 0 (nur Bars <= D-1) identisch zu echt."""
    perm = _permute()
    split = _split_mod()
    full = _syn("4h", 1500, 51, 0.5)
    cfg = _cfg(train_days=120, step=20, wf_min=60, perm4=20)
    sp = split.split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
    D = sp.dev_end
    tpl = strategies.get("ema_cross")
    real = ref_walkforward(full, D, tpl, cfg)
    a0 = real["folds"][0]["a"]
    for i in range(cfg.perm4):
        pb = perm.permute_bars(full, D, perm.perm_seed(cfg.gates.seed4, i))
        assert perm.perm_seed(cfg.gates.seed4, i) == 54321 + i
        assert np.array_equal(pb.df.iloc[:D].to_numpy(), full.df.iloc[:D].to_numpy())
        pd.testing.assert_index_equal(pb.df.index, full.df.index)
        assert not np.array_equal(pb.close[D:], full.close[D:])
        if i < 4:
            rp = ref_walkforward(pb, D, tpl, cfg)
            assert rp["bounds"] == real["bounds"]
            np.testing.assert_array_equal(rp["R"][:, a0:D - 1], real["R"][:, a0:D - 1])
            assert rp["folds"][0]["c"] == real["folds"][0]["c"]


def test_gate4_p_value_matches_reference_and_uses_start_D(monkeypatch):
    gates = _gates()
    split = _split_mod()
    perm = _permute()
    full = _syn("4h", 1500, 52, None)
    cfg = _cfg(train_days=120, step=20, wf_min=60, perm4=24, chunk_size=10,
               g4_alpha_short=0.99, g4_alpha_long=0.99)
    sp = split.split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
    tpl = strategies.get("tsmom")
    ref = ref_gate4(full, sp.dev_end, tpl, cfg)
    assert not ref["early"] and 0 < ref["hits"] < 24          # nichttrivialer Fall (Referenz)
    calls = []
    orig = perm.permute_bars

    def spy(bars, start, seed):
        calls.append((len(bars), int(start), int(seed)))
        return orig(bars, start, seed)

    monkeypatch.setattr(perm, "permute_bars", spy)
    if hasattr(gates, "permute_bars"):
        monkeypatch.setattr(gates, "permute_bars", spy)
    res = gates.gate4(full, sp, tpl, cfg, progress=_quiet)
    _check_gate4(res, ref, cfg)
    assert res.p_value == metrics.p_value(res.metrics["real"], np.asarray(res.perm_values))
    if calls:
        assert all(c[0] == len(full) and c[1] == sp.dev_end for c in calls), calls[:3]
        assert sorted(c[2] for c in calls) == [54321 + i for i in range(24)]


def test_gate4_given_real_value_and_early_stop():
    gates = _gates()
    split = _split_mod()
    full = _syn("4h", 1500, 53, None)
    tpl = strategies.get("tsmom")
    cfg = _cfg(train_days=120, step=20, wf_min=60, perm4=40, chunk_size=10, g4_alpha_short=0.2)
    sp = split.split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
    # sehr niedriger realer Wert -> nach Block 1 (10 Treffer) nicht mehr bestehbar
    ref = ref_gate4(full, sp.dev_end, tpl, cfg, real=-1e9)
    assert ref["early"] and ref["done"] == 10
    res = gates.gate4(full, sp, tpl, cfg, real_value=-1e9, progress=_quiet)
    _check_gate4(res, ref, cfg)
    assert res.p_value == pytest.approx(11.0 / 41.0, rel=1e-15)
    assert "nach 10 von 40 Permutationen" in res.reason        # Format wie Gate 2
    assert "nicht mehr bestehbar" in res.reason
    # sehr hoher realer Wert -> keine Treffer, alle 40 gerechnet, p = 1/41 < 0.2
    ref_hi = ref_gate4(full, sp.dev_end, tpl, cfg, real=1e9)
    res_hi = gates.gate4(full, sp, tpl, cfg, real_value=1e9, progress=_quiet)
    _check_gate4(res_hi, ref_hi, cfg)
    assert res_hi.passed and res_hi.p_value == pytest.approx(1.0 / 41.0, rel=1e-15)


def test_gate4_alpha_switch_exactly_at_730_days_and_unpassable_precheck():
    """OOS-Spanne 730 Tage -> alpha_long (0.01), 729 Tage -> alpha_short (0.05).
    n = 50: 1/51 >= 0.01 -> bei 730 Tagen unbestehbar (keine Rechnung), bei 729 nicht.
    n = 19: 1/20 = 0.05 >= 0.05 -> unbestehbar (Grenzfall inklusiv), n = 20 nicht."""
    gates = _gates()
    split = _split_mod()
    tpl = strategies.get("tsmom")
    out = {}
    for n_bars, oos_days in ((850, 730.0), (849, 729.0)):
        full = _syn("1d", n_bars, 54, None)
        for n_perm in (19, 20, 50):
            cfg = _cfg(train_days=120, step=73, wf_min=365, perm4=n_perm, chunk_size=10)
            sp = split.split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
            assert sp.dev_end == 120
            ref_wf = ref_walkforward(full, sp.dev_end, tpl, cfg)
            assert ref_wf["oos_days"] == oos_days and not ref_wf["dropped"]
            res = gates.gate4(full, sp, tpl, cfg, progress=_quiet)
            assert res.gate == 4 and res.n_perm == n_perm
            expect_alpha = 0.01 if oos_days >= 730 else 0.05
            assert res.metrics["alpha"] == expect_alpha
            assert float(res.metrics["oos_days"]) == pytest.approx(oos_days, rel=1e-12)
            out[(oos_days, n_perm)] = res
    for n_perm in (19, 20, 50):                       # 730 Tage: alpha 0.01 -> alle unbestehbar
        r = out[(730.0, n_perm)]
        assert not r.passed and r.n_perm_done == 0
        assert "nicht bestehbar" in r.reason and "n=%d" % n_perm in r.reason
    r = out[(729.0, 19)]                              # 1/20 == 0.05 -> unbestehbar
    assert not r.passed and r.n_perm_done == 0
    assert "nicht bestehbar" in r.reason and "n=19" in r.reason
    for n_perm in (20, 50):                           # 729 Tage, alpha 0.05 -> gerechnet
        r = out[(729.0, n_perm)]
        assert r.n_perm_done > 0
        assert r.metrics["alpha"] == 0.05


def test_gate4_workers_1_and_2_identical():
    """workers 1 vs 2: bitgleiche Permutationswerte, gleicher Abbruchpunkt (SPEC §0)."""
    gates = _gates()
    split = _split_mod()
    tpl = strategies.get("tsmom")
    full = _syn("4h", 1500, 55, None)
    # (a) frueher Abbruch nach Block 2 (16 von 21), (b) alle 21 (Bloecke 8 + 8 + 5)
    for alpha, early, done in ((0.3, True, 16), (0.5, False, 21)):
        res = []
        for workers in (1, 2):
            cfg = _cfg(train_days=120, step=20, wf_min=60, perm4=21, chunk_size=8,
                       g4_alpha_short=alpha)
            cfg.workers = workers
            sp = split.split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
            res.append(gates.gate4(_syn("4h", 1500, 55, None), sp, tpl, cfg, progress=_quiet))
        a, b = res
        assert a.n_perm_done == b.n_perm_done == done
        assert a.early_stopped == b.early_stopped == early
        assert a.p_value == b.p_value and a.passed == b.passed
        assert a.metrics["real"] == b.metrics["real"]
        assert np.array_equal(np.asarray(a.perm_values), np.asarray(b.perm_values))
        cfg = _cfg(train_days=120, step=20, wf_min=60, perm4=21, chunk_size=8, g4_alpha_short=alpha)
        sp = split.split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
        ref = ref_gate4(full, sp.dev_end, tpl, cfg)
        assert ref["early"] == early and ref["done"] == done     # Referenz-Voraussetzung
        _check_gate4(b, ref, cfg)


def test_gate4_progress_callback_and_default_stderr_line(capsys):
    """Fortschritt je Block (Callback wie Gate 2: (fertig, n, Sekunden)); Standard: ASCII-Zeile
    auf stderr mit Restzeit-Schaetzung ("Gate 4: 50/200 Permutationen, 31 s, Rest ca. 95 s")."""
    gates = _gates()
    split = _split_mod()
    tpl = strategies.get("tsmom")
    full = _syn("4h", 1500, 55, 0.5)
    cfg = _cfg(train_days=120, step=20, wf_min=60, perm4=21, chunk_size=8, g4_alpha_short=0.5)
    sp = split.split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
    calls = []
    res = gates.gate4(full, sp, tpl, cfg, progress=lambda i, n, sec: calls.append((i, n, sec)))
    assert res.n_perm_done == 21
    done = [c[0] for c in calls]
    assert done and done == sorted(done) and done[-1] == 21
    assert all(c[1] == 21 and c[2] >= 0.0 for c in calls)
    capsys.readouterr()
    gates.gate4(full, sp, tpl, cfg)                  # progress=None -> Standardausgabe
    err = capsys.readouterr().err
    assert "Gate 4" in err and "21/21" in err and "Rest" in err, err
    assert err.isascii()


# ===========================================================================
# 5. run_gates: Reihenfolge und Abbruch
# ===========================================================================
EASY_G1 = {"g1_min_pf": 1.0, "g1_min_sharpe": 0.0, "g1_min_trades": 1, "g1_max_pf": 20.0,
           "g1_max_sharpe": 100.0}


def _chain_cfg(**over):
    kw = dict(train_days=120, step=20, wf_min=60, perm4=20, chunk_size=10, g2_alpha=0.1,
              sweep_min_frac_pf_gt_1=0.0, sweep_min_plateau_ratio=0.0)
    kw.update(EASY_G1)
    kw.update(over)
    cfg = _cfg(**kw)
    cfg.perm2 = 20
    return cfg


def test_run_gates_stops_after_gate1_failure():
    gates = _gates()
    split = _split_mod()
    full = _syn("4h", 1500, 61, 0.75)
    tpl = strategies.get("tsmom")
    cfg = _chain_cfg(g1_min_trades=10 ** 6)
    sp = split.split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
    out = gates.run_gates(full, sp, tpl, cfg, progress=_quiet)
    assert [r.gate for r in out] == [1]
    assert not out[0].passed and out[0].reason
    # Gate 1 laeuft auf dev_bars (identisch zum direkten Aufruf auf dem Entwicklungsfenster)
    direct = gates.gate1(split.dev_bars(full, sp), tpl, cfg)
    assert out[0].metrics["pf"] == direct.metrics["pf"]
    assert out[0].chosen_params == direct.chosen_params


def test_run_gates_stops_after_gate2_failure():
    gates = _gates()
    split = _split_mod()
    full = _syn("4h", 1500, 61, 0.75)
    tpl = strategies.get("tsmom")
    cfg = _chain_cfg(g2_alpha=0.01)
    cfg.perm2 = 5                                   # 1/6 >= 0.01 -> Gate 2 unbestehbar
    sp = split.split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
    out = gates.run_gates(full, sp, tpl, cfg, progress=_quiet)
    assert [r.gate for r in out] == [1, 2]
    assert out[0].passed and not out[1].passed


def test_run_gates_stops_after_gate3_failure():
    gates = _gates()
    split = _split_mod()
    full = _syn("4h", 1500, 61, 0.75)
    tpl = strategies.get("tsmom")
    cfg = _chain_cfg(g3_min_pf=19.0)
    sp = split.split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
    out = gates.run_gates(full, sp, tpl, cfg, progress=_quiet)
    assert [r.gate for r in out] == [1, 2, 3]
    assert out[0].passed and out[1].passed and not out[2].passed
    assert G3_PATTERNS["pf"].search(out[2].reason)
    _check_gate3(out[2], full, sp, tpl, cfg)
    # Gate 2 laeuft auf dev_bars
    direct = gates.gate2(split.dev_bars(full, sp), tpl, cfg, progress=_quiet)
    assert out[1].p_value == direct.p_value
    assert np.array_equal(np.asarray(out[1].perm_values), np.asarray(direct.perm_values))


def test_run_gates_all_four_and_gate4_uses_real_from_gate3():
    gates = _gates()
    split = _split_mod()
    full = _syn("4h", 1500, 61, 0.75)
    tpl = strategies.get("tsmom")
    cfg = _chain_cfg()
    sp = split.split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
    out = gates.run_gates(full, sp, tpl, cfg, progress=_quiet)
    assert [r.gate for r in out] == [1, 2, 3, 4]
    assert all(r.passed for r in out[:3])
    g3, g4 = out[2], out[3]
    assert g3.wf is not None
    assert g4.metrics["real"] == g3.wf.value
    ref = ref_gate4(full, sp.dev_end, tpl, cfg)
    _check_gate4(g4, ref, cfg)
    assert g4.passed                                # Trend-Edge: Gate 4 bestanden (Plant)


# ===========================================================================
# 6. Plant / Null
# ===========================================================================
PLANT_SEEDS = (71, 72, 73, 74, 75)


@pytest.mark.parametrize("name", ["tsmom", "ema_cross"])
def test_plant_gate3_majority_passes(name):
    """Eingepflanzter Trend (edge=0.5) + Trendfolger -> Gate 3 in der Mehrheit bestanden;
    bei jedem Seed stimmt das Urteil mit der Referenz ueberein."""
    wf = _wf()
    split = _split_mod()
    tpl = strategies.get(name)
    cfg = _cfg(train_days=180, step=20, wf_min=200)
    passed = 0
    for seed in PLANT_SEEDS:
        full = _syn("4h", 6 * (180 + 240), seed, 0.5)
        sp = split.split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
        res = wf.gate3(full, sp, tpl, cfg)
        ref = ref_walkforward(full, sp.dev_end, tpl, cfg)
        assert res.passed == (not ref_gate3_kinds(ref["stats"], cfg.gates))
        passed += bool(res.passed)
    assert passed >= 4, "nur %d von %d Plant-Laeufen bestehen Gate 3" % (passed, len(PLANT_SEEDS))


NULL_RUNS = [("tsmom", 81), ("tsmom", 82), ("tsmom", 83),
             ("donchian", 84), ("donchian", 85), ("donchian", 86)]


def test_null_gate4_p_not_systematically_small():
    """Zufallsmarkt: p-Werte von Gate 4 nicht systematisch klein (Begruendung im Modul-Docstring)."""
    gates = _gates()
    split = _split_mod()
    cfg = _cfg(train_days=90, step=20, wf_min=100, perm4=39, chunk_size=50,
               g4_alpha_short=0.1, g4_alpha_long=0.1)
    ps = []
    for name, seed in NULL_RUNS:
        full = _syn("4h", 6 * (90 + 120), seed, None)
        sp = split.split_dev_wf(full, cfg.train_days, cfg.gates.wf_min_days)
        res = gates.gate4(full, sp, strategies.get(name), cfg, progress=_quiet)
        assert res.n_perm_done == 39 and not res.early_stopped
        pv = np.asarray(res.perm_values, dtype=np.float64)
        assert res.p_value == metrics.p_value(res.metrics["real"], pv)
        ps.append(res.p_value)
    small = sum(1 for p in ps if p < 0.1)
    assert small <= 2, "zu viele kleine p-Werte auf Zufallsdaten: %r" % ps
    assert float(np.mean(ps)) >= 0.2, "p-Werte auf Zufallsdaten systematisch klein: %r" % ps
