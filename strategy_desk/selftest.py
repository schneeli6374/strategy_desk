"""Selbsttest: die 6 Pflichttests aus SPEC §11 ohne pytest (Befehl `selftest`).

Laeuft komplett im Speicher (keine Dateien, kein Netz, keine Prozesse), nur mit den
Modulen der Phasen 1-7 plus numpy/pandas - also auch dort, wo pytest fehlt (iPad/a-Shell).
Alle Daten und Permutationen haben feste Seeds -> deterministisch. Dieselben Pruefungen
laufen in der pytest-Suite ueber tests/test_selftest.py.

Die 6 Tests (je eine Funktion check_*(full=False) -> CheckResult):

1. Kausalitaet (check_causality): fuer jedes Template (strategies.names()) mit Standard-,
   Rand- (erster/letzter Gitterwert jeder Achse) und Mittel-Parametern gilt
   position_fn(bars[:k]) == position_fn(bars)[:k] bitgenau, fuer viele k inkl. der
   Warm-up-Grenze (erste Position != 0 und jeder ganzzahlige Parameterwert +-1), dazu
   "Zukunft aendern (Preise ab Bar j) aendert Positionen vor j nicht".
2. Permutations-Invarianten (check_permutation, SPEC §6): Bars vor start bitgleich,
   gleicher Start-/Endpreis (rel 1e-12), high >= max(open, close), low <= min(open, close),
   Multimengen der Komponenten (Gaps; Tripel High/Low/Close relativ zum Open gemeinsam),
   damit gleicher Mittelwert/Std je Komponente, gleicher Mittelwert der Close-Returns,
   gleicher Seed -> bitgleich, anderer Seed -> andere Reihe; Volumen wandert mit.
3. Buchhaltung (check_accounting): konstante Long-Position ohne Kosten summiert exakt zu
   ln(End/Start) (Toleranz wie pytest.approx(rel=1e-12): |x - soll| <= max(1e-12*|soll|,
   1e-12)), Short zu -ln(End/Start), auf mehreren Serien/Timeframes.
4. Null-Test (check_null): reiner Zufallsmarkt make_synthetic(edge=None), Gate 2 mit
   alpha 0.05. Begruendung: make_synthetic(edge=None) hat i.i.d. Bars (Gap 0), die
   Bar-Permutation ab Bar 1 ist daher austauschbar mit der echten Reihe; der Rang des
   echten Werts unter {real, perm_1..n} ist gleichverteilt (Gleichstand zaehlt fuer die
   Permutation) -> je Lauf P(p < alpha) <= alpha exakt, unabhaengig von Template, Gitter
   und Plateau-Wahl; der fruehe Abbruch aendert daran nichts (Laeufe mit p < alpha brechen
   nie ab). Die Laeufe (verschiedene Daten-Seeds) sind unabhaengig -> #Falsch-Positive
   <= Binomial(N, q) stochastisch, q = P(p < 0.05):
     reduziert: N = 40 Laeufe x 99 Perm.: p < 0.05 <=> hits <= 3 -> q = 0.04;
                Grenze 4: P(Bin(40, 0.04) >= 5) = 2.1 %.
     --full:    N = 60 Laeufe x 199 Perm.: p < 0.05 <=> hits <= 8 -> q = 0.045;
                Grenze 6: P(Bin(60, 0.045) >= 7) = 1.8 %.
   Eine korrekte Implementierung faellt also nur mit ~1-2 % Wahrscheinlichkeit (bei den
   festen Seeds hier deterministisch). Zusaetzlich: unverzerrte Rang-Schaetzung
   hits/n_done je Lauf, im Mittel unter H0 ca. 0.5 (Std des Mittels ca. 0.29/sqrt(N),
   <= 0.05); verlangt > 0.25 (mehr als 4 Std darunter = "systematisch klein").
5. Plant-Test (check_plant): make_synthetic mit eingepflanztem Trend (edge 0.75), Trend-
   folger tsmom/donchian; verlangt p <= 0.02 (hoechstens 1 bzw. 3 Treffer) in der grossen
   Mehrheit: reduziert >= 5 von 6 Laeufen (99 Perm.), --full >= 10 von 12 (199 Perm.).
   Unter H0 waere P(p <= 0.02) <= 0.02 je Lauf, 5 von 6 also < 1e-7: der Test trennt
   klar. Kalibrierung (tests/test_gates_spec.py): echter Plateau-PF 1.30-1.65, Maximum
   ueber 99 neu optimierte Permutationen 1.13-1.32 -> p = 1/(n+1) in allen Laeufen.
6. Walk-forward (check_walkforward): Folds aus fold_bounds ueberlappen nicht und haben
   keine Luecke (b_0 = D, b_{k+1} = e_k, jeder OOS-Bar genau einmal, Trainingsfenster
   = train_days vor b_k, endet bei b_k - 1); run_walkforward nutzt genau diese Grenzen.
   OOS-Trennung: alle Bars ab b_k veraendern -> Wahl der Folds 0..k bitgleich, OOS-Returns
   vor b_k - 1 unveraendert; Gegenprobe, dass die Veraenderung spaetere Folds wirklich
   beeinflusst (Test nicht trivial).

run_selftest(full=False, log=print) fuehrt alle 6 aus (Fehler/Exception in einem Test ->
"[FEHLT] ... FEHLER: ..." und weiter), Ausgabe nur ASCII, exit_code 0 = alle bestanden.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import engine, gates, metrics, permute, strategies
from .config import Config, EngineConfig
from .data import Bars, make_synthetic
from .walkforward import fold_bounds, run_walkforward

__all__ = [
    "CheckResult", "SelftestResult", "run_selftest", "format_line", "SEED", "FULL_HINT",
    "check_causality", "check_permutation", "check_accounting", "check_null", "check_plant",
    "check_walkforward", "CHECKS",
]

SEED = 12345  # Basis-Seed der Gate-2-Permutationen (= Config-Standard gates.seed)
TF = "4h"
FULL_HINT = ("Hinweis: --full rechnet mehr Seeds/Permutationen (60 + 12 Gate-2-Laeufe), "
             "grob 1 Minute, auf langsamen Geraeten (iPad) mehrere Minuten.")

# Null-/Plant-Test: (Laeufe, Permutationen, max. Falsch-Positive bzw. min. Treffer)
NULL_ALPHA = 0.05
NULL_RED = ([("tsmom", s) for s in range(1, 31)] + [("donchian", s) for s in range(101, 111)], 99, 4)
NULL_FULL = ([("tsmom", s) for s in range(1, 46)] + [("donchian", s) for s in range(101, 116)], 199, 6)
PLANT_EDGE = 0.75
PLANT_P = 0.02
PLANT_RED = ([("tsmom", s) for s in range(1, 5)] + [("donchian", s) for s in (101, 102)], 99, 5)
PLANT_FULL = ([("tsmom", s) for s in range(1, 9)] + [("donchian", s) for s in range(101, 105)], 199, 10)


@dataclass
class CheckResult:
    """Ergebnis eines Pflichttests: Nummer, Name, bestanden, Laufzeit (s), Detail (ASCII)."""

    number: int
    name: str
    passed: bool
    seconds: float
    detail: str


@dataclass
class SelftestResult:
    """Alle Pflichttests; passed = alle bestanden, exit_code 0/1."""

    full: bool
    checks: List[CheckResult] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def n_passed(self) -> int:
        return sum(1 for c in self.checks if c.passed)

    @property
    def passed(self) -> bool:
        return bool(self.checks) and self.n_passed == len(self.checks)

    @property
    def exit_code(self) -> int:
        return 0 if self.passed else 1


class _Fail(Exception):
    """Pruefung fehlgeschlagen (Text = erste Abweichung)."""


def _need(cond: Any, msg: str) -> None:
    if not cond:
        raise _Fail(msg)


def _ascii(text: str) -> str:
    return str(text).encode("ascii", "replace").decode("ascii")


def _check(number: int, name: str):
    """Dekorator: Laufzeit messen, _Fail/Exception -> passed False mit Meldung."""

    def deco(fn: Callable[..., str]) -> Callable[..., CheckResult]:
        def wrapper(full: bool = False, seed: int = SEED) -> CheckResult:
            t0 = time.perf_counter()
            try:
                detail, passed = fn(bool(full), int(seed)), True
            except _Fail as exc:
                detail, passed = str(exc), False
            except Exception as exc:  # noqa: BLE001 - jeder Fehler zaehlt als nicht bestanden
                detail, passed = "FEHLER: %s: %s" % (type(exc).__name__, exc), False
            return CheckResult(number, name, passed, time.perf_counter() - t0, _ascii(detail))

        wrapper.__name__ = fn.__name__
        wrapper.__doc__ = fn.__doc__
        return wrapper

    return deco


def _bars(n: int, seed: int, edge: Optional[float] = None) -> Bars:
    return Bars(make_synthetic(TF, n, seed, edge), "SYN", TF, "synthetic")


def _prefix(bars: Bars, k: int) -> Bars:
    """Neues Bars-Objekt aus den ersten k Bars (frischer Indikator-Cache)."""
    return Bars(bars.df.iloc[:k].copy(), bars.symbol, bars.tf, bars.source)


def _first_diff(a: np.ndarray, b: np.ndarray) -> str:
    if a.shape != b.shape:
        return "Form %r statt %r" % (a.shape, b.shape)
    bad = np.flatnonzero(a != b)
    if bad.size == 0:
        return "keine Abweichung"
    return "erste Abweichung t=%d (%r statt %r), %d Abweichungen" % (bad[0], a[bad[0]], b[bad[0]], bad.size)


# ---------------------------------------------------------------------------
# 1. Kausalitaet
# ---------------------------------------------------------------------------
def _param_sets(tpl: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for p in (dict(tpl.defaults),
              {k: v[0] for k, v in tpl.axes.items()},
              {k: v[-1] for k, v in tpl.axes.items()},
              {k: v[len(v) // 2] for k, v in tpl.axes.items()}):
        if p not in out:
            out.append(p)
    return out


def _ks(n: int, full_pos: np.ndarray, params: Dict[str, Any], rng: np.random.Generator, n_rand: int) -> List[int]:
    ks = {2, 3, 5, n // 2, n - 1, n}
    nz = np.flatnonzero(full_pos)
    if nz.size:  # Warm-up-Grenze: erste Position != 0
        w = int(nz[0])
        ks |= set(range(w - 2, w + 3))
    for v in params.values():  # Indikatorlaengen (Warm-up laut Vertrag n bzw. n-1)
        if isinstance(v, (int, np.integer)):
            ks |= {int(v) - 1, int(v), int(v) + 1, int(v) + 2}
    ks |= set(int(x) for x in rng.integers(2, n + 1, size=n_rand))
    return sorted(k for k in ks if 1 <= k <= n)


@_check(1, "Kausalitaet")
def check_causality(full: bool = False, seed: int = SEED) -> str:
    """Positionen auf bars[:k] == erste k Positionen der vollen Serie, jedes Template."""
    series = [(1, 0.5), (13, None)] + ([(7, 1.0), (21, 0.25)] if full else [])
    n_bars = 900 if full else 600
    n_rand = 25 if full else 6
    names = list(strategies.names())
    _need(names, "keine Templates registriert")
    rng = np.random.default_rng(seed)
    n_checks = 0
    for name in names:
        tpl = strategies.get(name)
        for dseed, edge in series:
            bars = _bars(n_bars, dseed, edge)
            for params in _param_sets(tpl):
                pos = np.asarray(tpl.position_fn(bars, dict(params)))
                _need(pos.shape == (n_bars,), "%s: Laenge %r statt %d" % (name, pos.shape, n_bars))
                for k in _ks(n_bars, pos, params, rng, n_rand):
                    part = np.asarray(tpl.position_fn(_prefix(bars, k), dict(params)))
                    _need(part.shape == (k,) and np.array_equal(part, pos[:k]),
                          "%s %r Seed %d k=%d: %s" % (name, params, dseed, k, _first_diff(part, pos[:k])))
                    n_checks += 1
                # Zukunft aendern: Preise ab Bar j skalieren -> Positionen vor j gleich
                j = int(rng.integers(n_bars // 3, n_bars - 10))
                df2 = bars.df.copy()
                scale = np.ones(n_bars)
                scale[j:] = 1.3
                for col in ("open", "high", "low", "close"):
                    df2[col] = df2[col].to_numpy() * scale
                pos2 = np.asarray(tpl.position_fn(Bars(df2, "SYN", TF, "synthetic"), dict(params)))
                _need(np.array_equal(pos2[:j], pos[:j]),
                      "%s %r: Zukunft ab j=%d aendert die Vergangenheit: %s" % (
                          name, params, j, _first_diff(pos2[:j], pos[:j])))
                n_checks += 1
    return "%d Templates, %d Pruefungen" % (len(names), n_checks)


# ---------------------------------------------------------------------------
# 2. Permutations-Invarianten
# ---------------------------------------------------------------------------
def _ohlc_gaps(n: int, seed: int) -> Tuple[np.ndarray, ...]:
    """Zufalls-OHLC mit echten Gaps und Dochten der Laenge 0 (strengster Fall high == max(o, c))."""
    rng = np.random.default_rng(1000 + seed)
    gap = rng.normal(0.0, 0.002, n)
    rc = rng.normal(0.0, 0.01, n)
    wh = np.abs(rng.normal(0.0, 0.003, n))
    wl = np.abs(rng.normal(0.0, 0.003, n))
    wh[::7] = 0.0
    wl[::5] = 0.0
    lo = math.log(20000.0) + np.cumsum(gap + rc) - rc
    o, c = np.exp(lo), np.exp(lo + rc)
    h = np.exp(lo + (np.maximum(rc, 0.0) + wh))
    lw = np.exp(lo + (np.minimum(rc, 0.0) - wl))
    h = np.maximum(h, np.maximum(o, c))  # exp-Rundung: Eingabe selbst konsistent halten
    lw = np.minimum(lw, np.minimum(o, c))
    return o, h, lw, c


def _components(o, h, lw, c, start):
    lo, lh, ll, lc = np.log(o), np.log(h), np.log(lw), np.log(c)
    return (lo[start:] - lc[start - 1:-1], lh[start:] - lo[start:], ll[start:] - lo[start:],
            lc[start:] - lo[start:], lc)


def _close(a: float, b: float, rel: float, abs_: float = 0.0) -> bool:
    return abs(a - b) <= max(rel * abs(b), abs_)


def _perm_case(o, h, lw, c, start: int, seed: int, tag: str) -> int:
    keep = [x.copy() for x in (o, h, lw, c)]
    po, ph, pl, pc = (np.asarray(x) for x in permute.permute_ohlc(o, h, lw, c, start, seed))
    for a, b in zip((o, h, lw, c), keep):
        _need(np.array_equal(a, b), "%s: Eingabe veraendert" % tag)
    for got, orig, col in zip((po, ph, pl, pc), keep, "ohlc"):
        _need(np.array_equal(got[:start], orig[:start]), "%s: Bars vor start veraendert (%s)" % (tag, col))
    _need(pc[start - 1] == c[start - 1], "%s: Startpreis veraendert" % tag)
    _need(_close(pc[-1], c[-1], 1e-12), "%s: Endpreis %r statt %r" % (tag, pc[-1], c[-1]))
    _need((ph >= np.maximum(po, pc)).all(), "%s: high < max(open, close)" % tag)
    _need((pl <= np.minimum(po, pc)).all(), "%s: low > min(open, close)" % tag)
    _need(np.isfinite(po).all() and (pl > 0).all(), "%s: Preise nicht endlich/positiv" % tag)
    g0, rh0, rl0, rc0, lc0 = _components(*keep, start)
    g1, rh1, rl1, rc1, lc1 = _components(po, ph, pl, pc, start)
    _need(np.allclose(np.sort(g1), np.sort(g0), rtol=0, atol=1e-12), "%s: Multimenge der Gaps" % tag)
    i0, i1 = np.argsort(rc0, kind="stable"), np.argsort(rc1, kind="stable")
    for a0, a1, what in ((rc0, rc1, "rc"), (rh0, rh1, "rh"), (rl0, rl1, "rl")):
        _need(np.allclose(a1[i1], a0[i0], rtol=0, atol=1e-12), "%s: Multimenge des Tripels (%s)" % (tag, what))
    for a0, a1, what in ((g0, g1, "gap"), (rh0, rh1, "rh"), (rl0, rl1, "rl"), (rc0, rc1, "rc")):
        _need(_close(float(np.mean(a1)), float(np.mean(a0)), 1e-9, 1e-13), "%s: Mittelwert %s" % (tag, what))
        _need(_close(float(np.std(a1)), float(np.std(a0)), 1e-9, 1e-13), "%s: Std %s" % (tag, what))
    r0 = lc0[start:] - lc0[start - 1:-1]
    r1 = lc1[start:] - lc1[start - 1:-1]
    _need(_close(float(np.mean(r1)), float(np.mean(r0)), 1e-9, 1e-13), "%s: Mittelwert Close-Returns" % tag)
    again = permute.permute_ohlc(o, h, lw, c, start, seed)
    _need(all(np.array_equal(np.asarray(x), y) for x, y in zip(again, (po, ph, pl, pc))),
          "%s: gleicher Seed nicht bitgleich" % tag)
    if len(c) - start >= 10:
        other = np.asarray(permute.permute_ohlc(o, h, lw, c, start, seed + 1)[3])
        _need(not np.array_equal(other, pc), "%s: anderer Seed liefert dieselbe Reihe" % tag)
    return 1


@_check(2, "Permutations-Invarianten")
def check_permutation(full: bool = False, seed: int = SEED) -> str:
    """SPEC §6: Invarianten der Bar-Permutation (permute_ohlc / permute_bars)."""
    n_cases = 0
    sizes = (400, 3000) if full else (400,)
    seeds = range(10) if full else range(3)
    for n in sizes:
        for s in seeds:
            o, h, lw, c = _ohlc_gaps(n, s)
            for start in sorted({1, 2, n // 3, n - 1}):
                n_cases += _perm_case(o, h, lw, c, start, seed + s, "Gaps n=%d seed=%d start=%d" % (n, s, start))
    syn = [(1, None), (2, 0.5)] + ([(3, 1.0), (4, 0.25)] if full else [])
    for dseed, edge in syn:
        bars = _bars(2000, dseed, edge)
        df0 = bars.df.copy()
        for start in (1, 1200):
            tag = "Synthetic seed=%d start=%d" % (dseed, start)
            n_cases += _perm_case(bars.open, bars.high, bars.low, bars.close, start, seed + dseed, tag)
            pb = permute.permute_bars(bars, start, seed + dseed)
            ref = permute.permute_ohlc(bars.open, bars.high, bars.low, bars.close, start, seed + dseed)
            _need(all(np.array_equal(np.asarray(x), y) for x, y in
                      zip(ref, (pb.open, pb.high, pb.low, pb.close))), "%s: permute_bars != permute_ohlc" % tag)
            _need(pb.df.index.equals(bars.df.index), "%s: Zeitindex veraendert" % tag)
            _need(np.array_equal(np.sort(pb.volume[start:]), np.sort(bars.volume[start:]))
                  and np.array_equal(pb.volume[:start], bars.volume[:start]), "%s: Volumen" % tag)
            _need(bars.df.equals(df0), "%s: Original-Bars veraendert" % tag)
    return "%d Faelle, je 15 Invarianten" % n_cases


# ---------------------------------------------------------------------------
# 3. Buchhaltung
# ---------------------------------------------------------------------------
NO_COST = EngineConfig(fee_bp=0.0, slippage_bp=0.0, funding_bp_8h=0.0)


def _closes(full: bool) -> List[Tuple[str, np.ndarray]]:
    specs = [("4h", 12000, 1, None), ("4h", 8760, 2, 0.5), ("1d", 3000, 3, 1.0),
             ("15m", 30000, 4, None), ("1h", 5000, 5, 0.25)]
    if full:
        specs += [(tf, 4000 + 777 * i, 100 + i, edge) for i, (tf, edge) in enumerate(
            [(t, e) for t in ("15m", "1h", "4h", "1d") for e in (None, 0.5, 1.0)])]
    out = [(tf, make_synthetic(tf, n, s, e)["close"].to_numpy()) for tf, n, s, e in specs]
    rng = np.random.default_rng(7)
    out.append(("4h", 100.0 * 1.01 ** np.arange(500)))                       # steter Anstieg
    out.append(("4h", 1e-6 * np.exp(np.cumsum(rng.normal(0, 0.05, 2000)))))  # winzige Preise
    out.append(("1h", 9e4 * np.exp(np.cumsum(rng.normal(0, 0.2, 777)))))     # grosse Spruenge
    out.append(("8h", np.array([100.0, 137.5])))                             # n = 2
    return out


@_check(3, "Buchhaltung")
def check_accounting(full: bool = False, seed: int = SEED) -> str:
    """Konstante Long-Position ohne Kosten = exakt ln(End/Start), Short = -ln."""
    worst = 0.0
    series = _closes(full)
    for tf, close in series:
        n = len(close)
        expected = math.log(close[-1] / close[0])
        for sign in (1.0, -1.0):
            r = engine.unit_returns(close, np.full(n, sign), NO_COST, tf)
            soll = sign * expected
            for total in (float(metrics.total_log_return(r)), math.fsum(r)):
                tol = max(1e-12 * abs(soll), 1e-12)
                _need(abs(total - soll) <= tol, "%s n=%d %s: %r statt %r" % (
                    tf, n, "Long" if sign > 0 else "Short", total, soll))
                if soll:
                    worst = max(worst, abs(total - soll) / abs(soll))
    return "%d Serien Long+Short, max. rel. Fehler %.1e" % (len(series), worst)


# ---------------------------------------------------------------------------
# 4./5. Null- und Plant-Test (Gate 2)
# ---------------------------------------------------------------------------
def _gate2_cfg(n_perm: int, seed: int) -> Config:
    cfg = Config()
    cfg.perm2 = int(n_perm)
    cfg.workers = 1
    cfg.gates.g2_alpha = NULL_ALPHA
    cfg.gates.chunk_size = 25
    cfg.gates.seed = int(seed)
    return cfg


def _gate2(name: str, dseed: int, edge: Optional[float], cfg: Config) -> Tuple[float, int, int]:
    """Gate 2 auf 3000 x 4h Synthetic; prueft die p-Wert-Formel. -> (p, hits, n_done)."""
    res = gates.gate2(_bars(3000, dseed, edge), strategies.get(name), cfg, progress=False)
    real = float(res.metrics["real"])
    pv = np.asarray(res.perm_values, dtype=np.float64)[:res.n_perm_done]
    hits = int(np.count_nonzero(pv >= real))
    p_ref = (1.0 + hits) / (1.0 + cfg.perm2)
    _need(abs(res.p_value - p_ref) <= 1e-15, "%s/%d: p=%r, erwartet (1+%d)/(1+%d)" % (
        name, dseed, res.p_value, hits, cfg.perm2))
    _need(res.passed == (res.p_value < cfg.gates.g2_alpha), "%s/%d: passed passt nicht zu p" % (name, dseed))
    return float(res.p_value), hits, int(res.n_perm_done)


@_check(4, "Null-Test")
def check_null(full: bool = False, seed: int = SEED) -> str:
    """Reiner Zufallsmarkt: Gate 2 liefert keine systematisch kleinen p-Werte."""
    cases, n_perm, max_pos = NULL_FULL if full else NULL_RED
    cfg = _gate2_cfg(n_perm, seed)
    n_pos, est, small = 0, [], []
    for name, dseed in cases:
        p, hits, done = _gate2(name, dseed, None, cfg)
        if p < NULL_ALPHA:
            n_pos += 1
            small.append("%s/%d p=%.3f" % (name, dseed, p))
            _need(done == n_perm, "%s/%d: p < alpha trotz fruehem Abbruch" % (name, dseed))
        est.append(hits / float(done))
    mean_est = float(np.mean(est))
    text = "%d Seeds x %d Perm., Falsch-Positive %d/%d (<= %d erlaubt, alpha %.2f), mittl. Rang %.2f (> 0.25)" % (
        len(cases), n_perm, n_pos, len(cases), max_pos, NULL_ALPHA, mean_est)
    _need(n_pos <= max_pos, "zu viele Falsch-Positive: " + text + (" [%s]" % ", ".join(small)))
    _need(mean_est > 0.25, "p-Werte systematisch klein: " + text)
    return text


@_check(5, "Plant-Test")
def check_plant(full: bool = False, seed: int = SEED) -> str:
    """Eingepflanzter Trend: Trendfolger besteht Gate 2 (p <= 0.02) in der grossen Mehrheit."""
    cases, n_perm, min_good = PLANT_FULL if full else PLANT_RED
    cfg = _gate2_cfg(n_perm, seed)
    good, lines = 0, []
    for name, dseed in cases:
        p, _, done = _gate2(name, dseed, PLANT_EDGE, cfg)
        if p <= PLANT_P:
            _need(done == n_perm, "%s/%d: kleines p trotz fruehem Abbruch" % (name, dseed))
            good += 1
        else:
            lines.append("%s/%d p=%.3f" % (name, dseed, p))
    text = "%d Seeds x %d Perm., edge %.2f, p <= %.2f in %d/%d (>= %d verlangt)" % (
        len(cases), n_perm, PLANT_EDGE, PLANT_P, good, len(cases), min_good)
    _need(good >= min_good, "zu wenige kleine p-Werte: " + text + (" [%s]" % ", ".join(lines)))
    return text


# ---------------------------------------------------------------------------
# 6. Walk-forward
# ---------------------------------------------------------------------------
WF_N, WF_TRAIN, WF_STEP = 900, 60, 10
WF_D = WF_TRAIN * 6  # 4h-Bars: 60 Tage = 360 Bars -> erster Walk-forward-Bar


def _wf_cfg() -> Config:
    cfg = Config()
    cfg.train_days = WF_TRAIN
    cfg.gates.wf_step_days = WF_STEP
    cfg.gates.wf_min_days = 30
    return cfg.validate()


def _replace_from(bars: Bars, start: int, seed: int) -> Bars:
    """Alle Bars >= start durch eine ANDERE, skalierte Serie ersetzen."""
    df = bars.df.copy(deep=True)
    rng = np.random.default_rng(seed)
    other = make_synthetic(TF, len(df) - start, 1000 + seed, edge=float(rng.uniform(0.0, 2.0)))
    scale = float(np.exp(rng.uniform(-1.0, 1.0)))
    for col in ("open", "high", "low", "close"):
        df.iloc[start:, df.columns.get_loc(col)] = other[col].to_numpy() * scale
    df.iloc[start:, df.columns.get_loc("volume")] = other["volume"].to_numpy()[::-1]
    return Bars(df, bars.symbol, bars.tf, bars.source)


def _fold_key(f: Any) -> tuple:
    return (f.k, f.a, f.b, f.e, f.chosen_idx, tuple(sorted(f.params.items())), f.plateau_ok,
            f.value_train, f.n_train_returns)


def _check_bounds(times: pd.DatetimeIndex, folds: Sequence[Tuple[int, int, int]], D: int, tag: str) -> None:
    train = pd.Timedelta(days=WF_TRAIN)
    _need(folds and folds[0][1] == D, "%s: erste Fold beginnt nicht bei D" % tag)
    for k, (a, b, e) in enumerate(folds):
        _need(a < b < e, "%s: Fold %d leer/verdreht" % (tag, k))
        if k + 1 < len(folds):
            _need(folds[k + 1][1] == e, "%s: Fold %d/%d ueberlappen oder Luecke" % (tag, k, k + 1))
        _need(times[a] >= times[b] - train and (a == 0 or times[a - 1] < times[b] - train),
              "%s: Trainingsfenster Fold %d" % (tag, k))
        _need(b - 1 - a >= 2, "%s: Fold %d hat < 2 Trainings-Returns" % (tag, k))
    oos = [t for _, b, e in folds for t in range(b, e)]
    _need(oos == list(range(D, folds[-1][2])), "%s: OOS-Bars nicht genau einmal" % tag)


@_check(6, "Walk-forward")
def check_walkforward(full: bool = False, seed: int = SEED) -> str:
    """Folds ueberlappen nicht; Bars ab b_k veraendern die Wahl der Fold k nicht."""
    cfg = _wf_cfg()
    series = [(1, 0.5), (2, None), (3, 0.5)] if full else [(1, 0.5)]
    names = list(strategies.names())
    n_folds = n_mod = 0
    for dseed, edge in series:
        full_bars = _bars(WF_N, dseed, edge)
        times = full_bars.times
        bounds, _ = fold_bounds(times, WF_D, WF_TRAIN, WF_STEP, cfg.gates.wf_last_fold_min_frac, 4.0)
        _check_bounds(times, bounds, WF_D, "Seed %d" % dseed)
        # unregelmaessiger Zeitindex (Luecke): Grenzen bleiben zeitbasiert und luecken-/ueberlappungsfrei
        gap_times = times.delete(range(500, 530))
        gb, _ = fold_bounds(gap_times, WF_D, WF_TRAIN, WF_STEP, cfg.gates.wf_last_fold_min_frac, 4.0)
        _check_bounds(gap_times, gb, WF_D, "Seed %d mit Luecke" % dseed)
        for name in names:
            tag = "%s Seed %d" % (name, dseed)
            wf = run_walkforward(full_bars, WF_D, name, cfg)
            _need([(f.a, f.b, f.e) for f in wf.folds] == [tuple(x) for x in bounds[:len(wf.folds)]],
                  "%s: Folds != fold_bounds" % tag)
            n_folds += len(wf.folds)
            changed_later = False
            for f in wf.folds:
                mod = _replace_from(full_bars, f.b, seed + dseed * 100 + f.k)
                _need((mod.close[f.b:] != full_bars.close[f.b:]).all()
                      and np.array_equal(mod.close[:f.b], full_bars.close[:f.b]), "%s: Testdaten" % tag)
                wf2 = run_walkforward(mod, WF_D, name, cfg)
                _need([(g.a, g.b, g.e) for g in wf2.folds] == [(g.a, g.b, g.e) for g in wf.folds],
                      "%s: Fold-Grenzen haengen von Preisen ab" % tag)
                for j in range(f.k + 1):
                    _need(_fold_key(wf2.folds[j]) == _fold_key(wf.folds[j]),
                          "%s: Bars ab b_%d aendern die Wahl der Fold %d (OOS-Leck)" % (tag, f.k, j))
                _need(np.array_equal(wf2.oos_returns[:f.b - WF_D], wf.oos_returns[:f.b - WF_D]),
                      "%s: OOS-Returns vor b_%d veraendert" % (tag, f.k))
                changed_later = changed_later or not np.array_equal(wf2.oos_returns, wf.oos_returns) or any(
                    _fold_key(g2) != _fold_key(g) for g2, g in zip(wf2.folds[f.k + 1:], wf.folds[f.k + 1:]))
                n_mod += 1
            _need(changed_later, "%s: Veraenderung wirkt nie (Test trivial)" % tag)
    return "%d Templates, %d Folds, %d Veraenderungen ab b_k" % (len(names), n_folds, n_mod)


CHECKS: List[Callable[..., CheckResult]] = [
    check_causality, check_permutation, check_accounting, check_null, check_plant, check_walkforward,
]


def format_line(c: CheckResult) -> str:
    """Eine ASCII-Zeile je Test, z. B. "[OK] 1 Kausalitaet (5 Templates, 312 Pruefungen) 2.1 s"."""
    return "%s %d %s (%s) %.1f s" % ("[OK]" if c.passed else "[FEHLT]", c.number, c.name, c.detail, c.seconds)


def run_selftest(full: bool = False, log: Callable[[str], Any] = print, seed: int = SEED) -> SelftestResult:
    """Alle 6 Pflichttests (SPEC §11) nacheinander; Fehler in einem Test -> weiter mit den anderen."""
    t0 = time.perf_counter()
    res = SelftestResult(full=bool(full))
    log("Selbsttest strategy_desk (%s, 6 Pflichttests aus SPEC 11, ohne pytest, offline)" % (
        "voll" if full else "reduziert; volle Version: selftest --full"))
    if full:
        log(FULL_HINT)
    for fn in CHECKS:
        c = fn(full=full, seed=seed)
        res.checks.append(c)
        log(format_line(c))
    res.seconds = time.perf_counter() - t0
    log("%d/%d bestanden (%.1f s)%s" % (res.n_passed, len(res.checks), res.seconds,
                                        "" if res.passed else " - SELBSTTEST FEHLGESCHLAGEN"))
    return res
