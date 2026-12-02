"""Walk-forward (SPEC §6 Gate 3, §11) - rollende Optimierung mit strikt getrennten OOS-Folds.

Index-Semantik (wie engine.py): Bar t hat die Oeffnungszeit T_t, close[t] liegt am Ende von
Bar t. Per-Bar-Return r[t] = pos[t] * ln(close[t+1] / close[t]) - Kosten - Funding; r[t] ist
erst am Ende von Bar t+1 bekannt und haengt nur von Bars <= t+1 ab.

Exakte Definition (n Bars der VOLLEN Serie, D = split.dev_end = erster Walk-forward-Bar):

- Fold-Grenzen (zeitbasiert): b_0 = D. Fuer Fold k ist e_k der erste Index mit
  T >= T_{b_k} + wf_step_days Tage (n, falls keiner existiert); b_{k+1} = e_k.
  OOS-Bars der Fold k = [b_k, e_k). Die Folds ueberlappen also nie und lassen keine Luecke.
- Letzte Fold: nur behalten, wenn ihre Spanne T_{e-1} - T_b + Bar-Laenge mindestens
  wf_last_fold_min_frac * wf_step_days Tage betraegt (SPEC: >= 1/3 Schrittlaenge); sonst
  verwerfen - ihre Bars zaehlen dann NICHT als OOS (dropped_last = True).
- Entscheidungszeit: die Parameter der Fold k werden am Close von Bar b_k - 1 gewaehlt
  (letzte Bar VOR dem OOS-Bereich) und gelten ab der Position pos[b_k - 1].
- Trainingsfenster: a_k = erster Index mit T >= T_{b_k} - train_days Tage.
  Trainings-Returns = R[:, a_k : b_k - 1], also r[a_k .. b_k - 2]; jeder davon haengt nur
  von Bars <= b_k - 1 ab. Die Parameterwahl sieht damit nie eine Bar >= b_k (SPEC §11:
  OOS-Daten werden nie zur Parameterwahl derselben Fold benutzt).
- Wahl: sw_k = sweep.sweep_matrix(R[:, a_k : b_k - 1], grid, shape, objective, ...) ->
  Zeile c_k = sw_k.chosen_idx (Plateau-Mitte, SPEC §5). plateau_ok ist in Gate 3 nur
  informativ, kein Abbruchgrund. Weniger als 2 Trainings-Returns -> InsufficientData
  (Unterklasse von net.DataError).
- OOS-Returns: R und die Positionen P (engine.returns_matrix(..., return_positions=True))
  werden EINMAL auf der vollen Serie berechnet (kausal). Zusammengesetzte Positionsreihe
  pos_s (Laenge n, 0 ausserhalb der Folds): fuer jede behaltene Fold k und t in
  [b_k - 1, e_k - 1) gilt pos_s[t] = P[c_k, t]. OOS-Returns =
  engine.unit_returns(close, pos_s, engine_cfg, tf)[b_0 - 1 : e_last - 1] (Laenge = Anzahl
  OOS-Bars). Ein Parameter- oder Positionswechsel an einer Fold-Grenze kostet so korrekt
  Fee/Slippage (der Einstieg an b_0 - 1 aus flat = 1 Seite). Fold-Returns = Teilstueck
  [b_k - 1, e_k - 1). OOS-Bar j (j = b_0 .. e_last - 1) gehoert also zum Return r[j - 1]
  (Bewegung von close[j-1] nach close[j]).

Fold 0 und Gate 1/2: bei train_days = Laenge des Entwicklungsfensters ist a_0 = 0 und die
Trainings-Returns R_full[:, 0 : D - 1] sind bitgleich zu R_dev[:, 0 : D - 1] aus Gate 1/2
(dev_bars, kausale Positionen). Gate 1/2 enthalten zusaetzlich r_dev[D - 1]; wegen der
Engine-Konvention lr[n-1] = 0 (und kein Funding in der letzten Bar) besteht dieser Wert
nur aus Kosten bei einem Positionswechsel an Bar D - 1. Das ist bewusst so: Gate 1/2
sehen close[D] nie, die Walk-forward-Wahl von Fold 0 benutzt genau die Returns, deren
Kurse <= close[D - 1] sind.

Gate 3 (SPEC §6): bestanden bei PF(OOS) >= g3_min_pf UND Sharpe(OOS) >= g3_min_sharpe
UND Gesamtreturn expm1(sum) > 0 UND Anteil Folds mit Fold-Summe > 0 >= g3_min_profitable_folds.

Effizienz / Gate 4: je Serie genau EIN returns_matrix-Aufruf (R und P), je Fold nur
sweep_matrix auf einem Slice von R ("Walk-forward ist Slicing + argmax", SPEC §3).
walkforward_value nutzt denselben Kern wie run_walkforward (bitgleicher Zielwert) und
ist die Funktion, die Gate 4 auf jeder Permutation (permutiert ab D) aufruft. Alles ist
deterministisch (keine Zufallszahlen) und eine reine Funktion von Bars, Template und Config.
"""
from __future__ import annotations

import math
import numbers
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import config as _config
from . import engine, metrics, sweep
from .net import DataError
from .split import InsufficientData
from .sweep import SweepResult, _fmt_pair, _fmt_params, _resolve_template

__all__ = [
    "Fold",
    "WFResult",
    "fold_bounds",
    "run_walkforward",
    "walkforward_value",
    "gate3_check",
    "gate3",
    "format_folds",
    "G3_NAME",
]

G3_NAME = "Walk-forward"
_DAY = pd.Timedelta(days=1)
_NS_PER_DAY = 86400 * 10 ** 9


# ---------------------------------------------------------------------------
# Ergebnis-Typen
# ---------------------------------------------------------------------------
@dataclass
class Fold:
    """Eine Walk-forward-Fold.

    k: laufende Nummer (0, 1, ...); a, b, e: Indizes in der vollen Serie (Trainingsstart,
    erster OOS-Bar, Ende exklusiv); train_start_time = T_a, train_end_time = T_{b-1}
    (letzte Bar, deren Close in die Wahl eingeht = Entscheidungszeit), oos_start_time = T_b,
    oos_end_time = T_{e-1}; n_train_returns = b - 1 - a, n_oos = e - b; params / chosen_idx /
    plateau_ok / value_train: Plateau-Wahl auf dem Trainingsfenster (value_train =
    sw.value_at); oos_log_return = Summe der Fold-Returns, oos_return = expm1(Summe);
    oos_pf / oos_sharpe auf den Fold-Returns; n_trades = neue Positionen in pos_s im
    Fold-Bereich [b-1, e-1) (Vorgaenger = echte Position davor, eine ueber die Grenze
    durchgehaltene Position zaehlt also nicht doppelt; Summe ueber die Folds = n_trades
    der OOS-Reihe); profitable = Fold-Summe > 0.
    """

    k: int
    a: int
    b: int
    e: int
    train_start_time: pd.Timestamp
    train_end_time: pd.Timestamp
    oos_start_time: pd.Timestamp
    oos_end_time: pd.Timestamp
    n_train_returns: int
    n_oos: int
    params: Dict[str, Any]
    chosen_idx: int
    plateau_ok: bool
    value_train: float
    oos_return: float
    oos_log_return: float
    oos_pf: float
    oos_sharpe: float
    n_trades: int
    profitable: bool


@dataclass
class WFResult:
    """Ergebnis eines kompletten Walk-forward-Laufs.

    template: Template-Name; objective: Optimierungsziel (pf/sharpe); D: erster
    Walk-forward-Bar; folds: behaltene Folds; dropped_last: letzte (zu kurze) Fold
    verworfen; oos_returns: aneinandergehaengte OOS-Returns (Laenge = Anzahl OOS-Bars,
    = unit_returns(close, pos_s)[D-1 : e_last-1]); oos_positions: pos_s[D-1 : e_last-1]
    (gleiche Laenge, Position, die den jeweiligen OOS-Return verdient); oos_times:
    Oeffnungszeiten der OOS-Bars b_0 .. e_last-1; stats: pf, sharpe, total_return,
    total_log_return, max_drawdown, mean, std, n_trades, n_bars (metrics.perf_stats der
    OOS-Reihe) plus profitable_folds_frac und n_folds; value: metrics.metric(oos_returns,
    objective, ...) (Zielwert fuer Gate 4); oos_days: T_{e_last-1} - T_{b_0} + Bar-Laenge
    in Tagen; seconds: Laufzeit.
    """

    template: str
    objective: str
    D: int
    folds: List[Fold]
    dropped_last: bool
    oos_returns: np.ndarray
    oos_positions: np.ndarray
    oos_times: pd.DatetimeIndex
    stats: Dict[str, Any] = field(default_factory=dict)
    value: float = 0.0
    oos_days: float = 0.0
    seconds: float = 0.0


# ---------------------------------------------------------------------------
# Eingaben pruefen
# ---------------------------------------------------------------------------
def _real(value: Any, name: str, allow_zero: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError("walkforward: %s muss eine Zahl sein, nicht %r" % (name, value))
    v = float(value)
    if not math.isfinite(v) or v < 0 or (v == 0 and not allow_zero):
        raise ValueError("walkforward: %s muss endlich und %s 0 sein, nicht %r"
                         % (name, ">=" if allow_zero else ">", value))
    return v


def _index(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise ValueError("walkforward: %s muss eine ganze Zahl sein, nicht %r" % (name, value))
    return int(value)


def _check_times(times: Any) -> pd.DatetimeIndex:
    try:
        idx = pd.DatetimeIndex(times)
    except (TypeError, ValueError) as exc:
        raise ValueError("walkforward: Zeitindex (DatetimeIndex) erwartet: %s" % exc) from None
    if len(idx) and idx.hasnans:
        raise DataError("walkforward: Zeitindex enthaelt ungueltige Zeitangaben (NaT)")
    if len(idx) > 1 and not (idx.is_monotonic_increasing and idx.is_unique):
        raise DataError("walkforward: Zeitindex muss streng aufsteigend sortiert sein (ohne Duplikate)")
    return idx


def _fmt_t(ts: Any) -> str:
    try:
        return ts.strftime("%Y-%m-%d %H:%M")
    except Exception:  # pragma: no cover - nur bei exotischen Index-Typen
        return str(ts)


def _fmt_days(v: float) -> str:
    return ("%d" % v) if float(v).is_integer() else ("%.2f" % v)


def _td_ns(days: float) -> pd.Timedelta:
    """Tage als Timedelta, auf ganze Nanosekunden gerundet (robuste Grenzfaelle wie 1/3 * 30)."""
    return pd.Timedelta(int(round(days * _NS_PER_DAY)), unit="ns")


# ---------------------------------------------------------------------------
# Fold-Grenzen
# ---------------------------------------------------------------------------
def fold_bounds(
    times: Any,
    D: int,
    train_days: float,
    step_days: float,
    last_min_frac: float,
    bar_hours: float,
) -> Tuple[List[Tuple[int, int, int]], bool]:
    """Fold-Grenzen (a_k, b_k, e_k) als reine Funktion des Zeitindex (Definition: Modul-Docstring).

    times: Oeffnungszeiten aller Bars (streng aufsteigend), D: erster Walk-forward-Bar,
    train_days: Laenge des Trainingsfensters (Tage), step_days: OOS-Schritt (Tage),
    last_min_frac: Mindestanteil der Schrittlaenge fuer die letzte Fold (SPEC 1/3),
    bar_hours: Bar-Laenge in Stunden (fuer die Spanne der letzten Fold).

    Rueckgabe ([(a_0, b_0, e_0), (a_1, b_1, e_1), ...], dropped_last) mit b_0 = D,
    b_{k+1} = e_k, b_k < e_k, a_k <= b_k - 3 (mindestens 2 Trainings-Returns).
    Abbruch mit split.InsufficientData (Unterklasse von DataError), wenn kein
    Walk-forward-Bar existiert (D >= n), nach der 1/3-Regel keine Fold uebrig bleibt oder
    eine Fold weniger als 2 Trainings-Returns haette. Ungueltige Argumente -> ValueError,
    unsortierter Index -> DataError.
    """
    idx = _check_times(times)
    n = len(idx)
    D = _index(D, "D")
    train = _real(train_days, "train_days")
    step = _real(step_days, "step_days")
    frac = _real(last_min_frac, "last_min_frac")
    bar_h = _real(bar_hours, "bar_hours")
    if frac > 1.0:
        raise ValueError("walkforward: last_min_frac muss in (0, 1] liegen, nicht %r" % last_min_frac)
    if D < 1:
        raise ValueError("walkforward: D muss >= 1 sein (Entscheidung am Close von Bar D-1), nicht %d" % D)
    if D >= n:
        raise InsufficientData("kein Walk-forward-Bar: D = %d, nur %d Bars vorhanden" % (D, n))
    step_td = pd.Timedelta(days=step)
    train_td = pd.Timedelta(days=train)
    bar_td = pd.Timedelta(hours=bar_h)
    raw: List[Tuple[int, int, int]] = []
    b = D
    while b < n:
        e = int(idx.searchsorted(idx[b] + step_td, side="left"))
        a = int(idx.searchsorted(idx[b] - train_td, side="left"))
        raw.append((a, b, e))
        b = e
    # letzte Fold: nur mit >= last_min_frac Schrittlaenge (SPEC §6)
    dropped = False
    a, b, e = raw[-1]
    span = idx[e - 1] - idx[b] + bar_td
    need = _td_ns(frac * step)
    if span < need:
        raw.pop()
        dropped = True
        if not raw:
            raise InsufficientData(
                "keine Walk-forward-Fold moeglich: Walk-forward-Bereich %s .. %s UTC umfasst nur "
                "%.2f Tage < %s Tage (= %.4g x Schritt %s Tage fuer die einzige, letzte Fold)"
                % (_fmt_t(idx[D]), _fmt_t(idx[n - 1]), span / _DAY, _fmt_days(need / _DAY), frac,
                   _fmt_days(step)))
    for k, (a, b, e) in enumerate(raw):
        if b - 1 - a < 2:
            raise InsufficientData(
                "Fold %d hat nur %d Trainings-Returns (mindestens 2 noetig; train_days %s, "
                "Trainingsfenster %s .. %s UTC)"
                % (k, max(0, b - 1 - a), _fmt_days(train), _fmt_t(idx[a]), _fmt_t(idx[b - 1])))
    return raw, dropped


# ---------------------------------------------------------------------------
# Kern: Wahl je Fold, zusammengesetzte Positionen, OOS-Returns
# ---------------------------------------------------------------------------
class _Core:
    """Zwischenergebnis des Kerns (gemeinsam fuer run_walkforward und walkforward_value)."""

    __slots__ = ("tpl", "grid", "shape", "objective", "bpy", "pf_cap", "times", "bounds", "dropped",
                 "sweeps", "pos_s", "r_s", "b0", "e_last", "bar_td")


def _core(full: Any, D: Any, template: Any, cfg: Any, R: Any = None, P: Any = None) -> _Core:
    """Die EINE Walk-forward-Rechnung (Definition im Modul-Docstring)."""
    for attr in ("gates", "engine", "sweep", "train_days"):
        if not hasattr(cfg, attr):
            raise ValueError("walkforward: Gesamt-Config mit .gates/.engine/.sweep/.train_days erwartet "
                             "(Feld %r fehlt)" % attr)
    gcfg, ecfg, scfg = cfg.gates, cfg.engine, cfg.sweep
    objective = ecfg.objective
    sweep.objective_base(objective)  # pf oder sharpe, sonst ValueError
    tpl = _resolve_template(template)
    grid, shape = tpl.grid()
    n = len(full)
    bar_hours = _config.tf_hours(full.tf)
    bounds, dropped = fold_bounds(full.times, D, cfg.train_days, gcfg.wf_step_days,
                                  gcfg.wf_last_fold_min_frac, bar_hours)
    if (R is None) != (P is None):
        raise ValueError("walkforward: R und P nur gemeinsam vorgeben (beide aus "
                         "engine.returns_matrix(..., return_positions=True))")
    if R is None:
        R, P = engine.returns_matrix(full, tpl.position_fn, grid, ecfg, return_positions=True)
    else:
        R = np.asarray(R, dtype=np.float64)
        P = np.asarray(P, dtype=np.float64)
        if R.shape != (len(grid), n) or P.shape != (len(grid), n):
            raise ValueError("walkforward: R %s / P %s passen nicht zu Gitter (%d Kombinationen) und "
                             "%d Bars" % (R.shape, P.shape, len(grid), n))
    bpy = full.bars_per_year
    sweeps: List[SweepResult] = []
    pos_s = np.zeros(n, dtype=np.float64)
    for a, b, e in bounds:
        # Wahl am Close von b-1: nur r[a .. b-2], jeder davon kennt nur Bars <= b-1
        sw = sweep.sweep_matrix(R[:, a:b - 1], grid, shape, objective, bpy, ecfg, scfg,
                                template_name=tpl.name, start=a, end=b - 1)
        sweeps.append(sw)
        pos_s[b - 1:e - 1] = P[sw.chosen_idx, b - 1:e - 1]
    r_s = engine.unit_returns(full.close, pos_s, ecfg, full.tf)
    c = _Core()
    c.tpl, c.grid, c.shape, c.objective, c.bpy, c.pf_cap = tpl, grid, shape, objective, bpy, ecfg.pf_cap
    c.times = pd.DatetimeIndex(full.times)
    c.bounds, c.dropped, c.sweeps, c.pos_s, c.r_s = bounds, dropped, sweeps, pos_s, r_s
    c.b0, c.e_last = bounds[0][1], bounds[-1][2]
    c.bar_td = pd.Timedelta(hours=bar_hours)
    return c


def _oos_value(c: _Core) -> float:
    return metrics.metric(c.r_s[c.b0 - 1:c.e_last - 1], c.objective, c.bpy, c.pf_cap)


def _result(c: _Core, D: int, t0: float) -> WFResult:
    times = c.times
    oos_r = c.r_s[c.b0 - 1:c.e_last - 1].copy()
    oos_p = c.pos_s[c.b0 - 1:c.e_last - 1].copy()
    prev = np.zeros_like(c.pos_s)
    prev[1:] = c.pos_s[:-1]
    new_pos = (c.pos_s != 0.0) & (c.pos_s != prev)  # wie metrics.count_trades, echter Vorgaenger
    folds: List[Fold] = []
    for k, ((a, b, e), sw) in enumerate(zip(c.bounds, c.sweeps)):
        fr = c.r_s[b - 1:e - 1]
        s = metrics.total_log_return(fr)
        with np.errstate(over="ignore"):
            ret = float(np.expm1(s))
        folds.append(Fold(
            k=k, a=a, b=b, e=e,
            train_start_time=times[a], train_end_time=times[b - 1],
            oos_start_time=times[b], oos_end_time=times[e - 1],
            n_train_returns=b - 1 - a, n_oos=e - b,
            params=dict(sw.chosen_params), chosen_idx=int(sw.chosen_idx),
            plateau_ok=bool(sw.plateau_ok), value_train=float(sw.value_at),
            oos_return=ret, oos_log_return=float(s),
            oos_pf=float(metrics.profit_factor(fr, c.pf_cap)),
            oos_sharpe=float(metrics.sharpe(fr, c.bpy)),
            n_trades=int(np.count_nonzero(new_pos[b - 1:e - 1])),
            profitable=bool(s > 0.0),
        ))
    stats = metrics.perf_stats(oos_r, oos_p, c.bpy, c.pf_cap)
    n_prof = sum(1 for f in folds if f.profitable)
    stats["profitable_folds_frac"] = n_prof / float(len(folds))
    stats["n_folds"] = len(folds)
    value = _oos_value(c)  # derselbe Codepfad wie walkforward_value -> bitgleich
    oos_days = float((times[c.e_last - 1] - times[c.b0] + c.bar_td) / _DAY)
    return WFResult(
        template=c.tpl.name,
        objective=c.objective,
        D=int(D),
        folds=folds,
        dropped_last=bool(c.dropped),
        oos_returns=oos_r,
        oos_positions=oos_p,
        oos_times=times[c.b0:c.e_last],
        stats=stats,
        value=value,
        oos_days=oos_days,
        seconds=time.perf_counter() - t0,
    )


def run_walkforward(full: Any, D: int, template: Any, cfg: Any, R: Any = None, P: Any = None) -> WFResult:
    """Kompletter Walk-forward auf der vollen Bars-Serie (Definition im Modul-Docstring).

    full: data.Bars (volle Serie inkl. Entwicklungsfenster), D: erster Walk-forward-Bar
    (split.dev_end), template: Template-Objekt oder Name (Gitter aus template.grid()),
    cfg: Gesamt-Config (train_days, gates.wf_step_days / wf_last_fold_min_frac,
    engine inkl. objective, sweep). R, P: optional vorberechnet mit
    engine.returns_matrix(full, template.position_fn, grid, cfg.engine,
    return_positions=True) (nur beide zusammen; spart die Neuberechnung).
    Fehler: InsufficientData (keine Fold / zu wenig Training), ValueError (Argumente).
    """
    t0 = time.perf_counter()
    c = _core(full, D, template, cfg, R, P)
    return _result(c, D, t0)


def walkforward_value(full: Any, D: int, template: Any, cfg: Any, R: Any = None, P: Any = None) -> float:
    """Nur der Zielwert des Walk-forward (fuer Gate 4 und jede Permutation).

    Gleiche Rechnung wie run_walkforward (derselbe Kern), aber ohne Fold-Kennzahlen;
    bitgleich zu run_walkforward(full, D, template, cfg).value.
    """
    return _oos_value(_core(full, D, template, cfg, R, P))


# ---------------------------------------------------------------------------
# Gate 3
# ---------------------------------------------------------------------------
def _fmt_pct(x: float) -> str:
    """Prozent mit 1 Nachkommastelle; Werte != 0, die als 0.0 erscheinen, mit mehr Stellen."""
    v = 100.0 * float(x) + 0.0  # -0.0 -> +0.0
    if v == 0.0:
        return "0.0"
    for digits in range(1, 7):
        s = "%.*f" % (digits, v)
        if any(ch in "123456789" for ch in s):
            return s
    return "%.2e" % v


def gate3_check(stats: Mapping[str, Any], gate_cfg: Any) -> Tuple[bool, List[str]]:
    """Urteil von Gate 3 aus den OOS-Kennzahlen (reine Funktion).

    stats: braucht pf, sharpe, total_return, profitable_folds_frac, n_folds (wie
    WFResult.stats). Bestanden wenn pf >= g3_min_pf UND sharpe >= g3_min_sharpe UND
    total_return > 0 UND profitable_folds_frac >= g3_min_profitable_folds.
    Gruende (alle zutreffenden, feste Reihenfolge, ASCII mit Zahlen): "WF-PF 1.04 < 1.10",
    "WF-Sharpe 0.31 < 0.50", "WF-Gesamtreturn -3.2 % <= 0",
    "nur 41 % profitable Folds < 50 % (5 von 12)". Nicht endliche Werte -> ValueError.
    Rueckgabe (bestanden, Gruende); bestanden genau dann, wenn die Liste leer ist.
    """
    def fin(v: Any, what: str) -> float:
        try:
            x = float(v)
        except (TypeError, ValueError):
            raise ValueError("Gate 3: %s muss eine Zahl sein, nicht %r" % (what, v)) from None
        if math.isnan(x):
            raise ValueError("Gate 3: %s ist NaN" % what)
        return x

    min_pf = fin(gate_cfg.g3_min_pf, "gates.g3_min_pf")
    min_sh = fin(gate_cfg.g3_min_sharpe, "gates.g3_min_sharpe")
    min_frac = fin(gate_cfg.g3_min_profitable_folds, "gates.g3_min_profitable_folds")
    pf = fin(stats["pf"], "WF-PF")
    sh = fin(stats["sharpe"], "WF-Sharpe")
    tr = fin(stats["total_return"], "WF-Gesamtreturn")
    frac = fin(stats["profitable_folds_frac"], "Anteil profitabler Folds")
    n_folds = int(stats.get("n_folds", 0))
    reasons: List[str] = []
    if pf < min_pf:
        reasons.append("WF-PF %s < %s" % _fmt_pair(pf, min_pf, "2"))
    if sh < min_sh:
        reasons.append("WF-Sharpe %s < %s" % _fmt_pair(sh, min_sh, "2"))
    if not tr > 0.0:
        reasons.append("WF-Gesamtreturn %s %% <= 0" % _fmt_pct(tr))
    if frac < min_frac:
        sf, sm = _fmt_pair(100.0 * frac, 100.0 * min_frac, "0")
        extra = (" (%d von %d)" % (int(round(frac * n_folds)), n_folds)) if n_folds > 0 else ""
        reasons.append("nur %s %% profitable Folds < %s %%%s" % (sf, sm, extra))
    passed = bool(pf >= min_pf and sh >= min_sh and tr > 0.0 and frac >= min_frac)
    assert passed == (not reasons)
    return passed, reasons


def gate3(full: Any, split: Any, template: Any, cfg: Any) -> Any:
    """Gate 3 - Walk-forward auf der vollen Serie (SPEC §6).

    full: volle Bars-Serie, split: split.Split derselben Serie (D = split.dev_end),
    template: Template-Objekt oder Name, cfg: Gesamt-Config. Rechnet run_walkforward und
    urteilt mit gate3_check. Rueckgabe gates.GateResult(gate=3, name "Walk-forward",
    wf=WFResult, chosen_params = Params der letzten Fold (die aktuell gueltige Wahl),
    sweep = SweepResult der letzten Fold, metrics = WFResult.stats + value, objective,
    oos_days, dropped_last, n_profitable_folds, n_folds_plateau_ok, train_days,
    wf_step_days und die Schwellen g3_min_pf, g3_min_sharpe, g3_min_profitable_folds).
    Zu wenig Daten -> InsufficientData; Split passt nicht zu den Bars -> ValueError.
    """
    from .gates import GateResult  # lazy: gates importiert walkforward ebenfalls nur lazy

    t0 = time.perf_counter()
    n = len(full)
    D = int(split.dev_end)
    if int(split.n_total) != n or not (1 <= D < n):
        raise ValueError("Gate 3: Split (n_total=%d, dev_end=%d) passt nicht zu den Bars (n=%d)"
                         % (split.n_total, D, n))
    times = pd.DatetimeIndex(full.times)
    if times[D] != split.wf_start_time or times[D - 1] != split.dev_end_time:
        raise ValueError("Gate 3: Split passt nicht zu den Zeiten der Bars (anderer Datensatz?)")
    c = _core(full, D, template, cfg)
    wf = _result(c, D, t0)
    gcfg = cfg.gates
    passed, reasons = gate3_check(wf.stats, gcfg)
    m: Dict[str, Any] = dict(wf.stats)
    m.update({
        "value": wf.value,
        "objective": wf.objective,
        "oos_days": wf.oos_days,
        "dropped_last": wf.dropped_last,
        "n_profitable_folds": sum(1 for f in wf.folds if f.profitable),
        "n_folds_plateau_ok": sum(1 for f in wf.folds if f.plateau_ok),
        "train_days": float(cfg.train_days),
        "wf_step_days": float(gcfg.wf_step_days),
        "g3_min_pf": float(gcfg.g3_min_pf),
        "g3_min_sharpe": float(gcfg.g3_min_sharpe),
        "g3_min_profitable_folds": float(gcfg.g3_min_profitable_folds),
    })
    last = wf.folds[-1]
    return GateResult(
        gate=3,
        name=G3_NAME,
        passed=passed,
        reason="; ".join(reasons),
        metrics=m,
        chosen_params=dict(last.params),
        sweep=c.sweeps[-1],
        seconds=time.perf_counter() - t0,
        wf=wf,
    )


# ---------------------------------------------------------------------------
# Ausgabe
# ---------------------------------------------------------------------------
def format_folds(wf: WFResult, max_rows: Optional[int] = None) -> str:
    """ASCII-Tabelle der Folds: k, OOS von/bis (UTC), Bars, Params, Return, PF, Trades, profitabel.

    max_rows: hoechstens so viele Zeilen (erste und letzte Folds, dazwischen ein Hinweis
    auf die ausgelassenen); None = alle. Am Ende ein Hinweis, falls die letzte, zu kurze
    Fold verworfen wurde.
    """
    if max_rows is not None:
        max_rows = _index(max_rows, "max_rows")
        if max_rows < 2:
            raise ValueError("format_folds: max_rows muss >= 2 sein, nicht %d" % max_rows)
    head = ["k", "OOS von", "OOS bis", "Bars", "Params", "Return", "PF", "Trades", "profitabel"]
    rows: List[List[str]] = []
    for f in wf.folds:
        rows.append([
            str(f.k), _fmt_t(f.oos_start_time), _fmt_t(f.oos_end_time), str(f.n_oos),
            _fmt_params(f.params), "%+.2f %%" % (100.0 * f.oos_return), "%.2f" % f.oos_pf,
            str(f.n_trades), "ja" if f.profitable else "nein",
        ])
    skipped = 0
    if max_rows is not None and len(rows) > max_rows:
        top = (max_rows + 1) // 2
        bottom = max_rows - top
        skipped = len(rows) - max_rows
        rows = rows[:top] + [None] + (rows[len(rows) - bottom:] if bottom else [])  # type: ignore[list-item]
    real_rows = [r for r in rows if r is not None]
    widths = [max([len(head[j])] + [len(r[j]) for r in real_rows]) for j in range(len(head))]
    right = {0, 3, 5, 6, 7}

    def line(cells: Sequence[str]) -> str:
        out = []
        for j, cell in enumerate(cells):
            out.append(cell.rjust(widths[j]) if j in right else cell.ljust(widths[j]))
        return "  ".join(out).rstrip()

    lines = [line(head), line(["-" * w for w in widths])]
    for r in rows:
        if r is None:
            lines.append("... (%d Folds ausgelassen) ..." % skipped)
        else:
            lines.append(line(r))
    if wf.dropped_last:
        lines.append("Hinweis: letzte Fold verworfen (kuerzer als der Mindestanteil der Schrittlaenge, "
                     "ihre Bars zaehlen nicht als OOS)")
    text = "\n".join(lines)
    return text.encode("ascii", "replace").decode("ascii")
