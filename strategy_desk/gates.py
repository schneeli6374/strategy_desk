"""Gate 1 (In-sample excellence) und Gate 2 (Permutationstest) - SPEC §6.

Beide Gates laufen AUSSCHLIESSLICH auf dem Entwicklungsfenster (Dev-Bars aus
split.dev_bars); der Walk-forward-Bereich ist fuer dieses Modul unsichtbar.

Zentrale Kette (identisch fuer echte Daten und jede Permutation):

    R  = engine.returns_matrix(bars, template.position_fn, grid, engine_cfg)
    sw = sweep.sweep_matrix(R, grid, shape, objective, bars_per_year, engine_cfg, sweep_cfg)
    Wert = sw.value_at          (roher Zielwert an der Plateau-Mitte, SPEC §5)

Gleiches Gitter (template.grid()), gleiches Ziel (cfg.engine.objective), gleiche
Plateau-Wahl, gleiche Kosten. Jede Permutation wird komplett neu optimiert.

Gate 1: Sweep auf dem ganzen Dev-Bereich; an der gewaehlten Zelle perf_stats der
Zeile R[chosen] und count_trades der zugehoerigen Positionen. Bestanden wenn
PF >= g1_min_pf, Sharpe >= g1_min_sharpe, Trades >= g1_min_trades, Plateau ok und
nicht verdaechtig perfekt (PF <= g1_max_pf, Sharpe <= g1_max_sharpe).

Gate 2: n = cfg.perm2 Bar-Permutationen des Dev-Fensters (permute.permute_bars ab
Bar 1, Seed_i = permute.perm_seed(cfg.gates.seed, i)), auf jeder die Kette oben;
p = metrics.p_value(real, perm_values) = (1 + #{perm >= real}) / (1 + n),
bestanden bei p < g2_alpha.

- Unbestehbar-Pruefung vorab: 1 / (1 + n) >= alpha -> sofort durchgefallen, keine Rechnung.
- Frueher Abbruch: Permutationen laufen in festen Bloecken zu cfg.gates.chunk_size in
  Index-Reihenfolge. Nach jedem Block ist (1 + Treffer) / (1 + n) eine untere Schranke
  fuer das endgueltige p (weitere Permutationen koennen die Trefferzahl nur erhoehen).
  Erreicht sie alpha, ist Gate 2 nicht mehr bestehbar -> Abbruch. Die Bloecke haengen
  nicht von --workers ab, deshalb sind Abbruchpunkt, perm_values und p fuer jedes
  workers bitgleich.
- Parallel (workers > 1): ProcessPoolExecutor mit Startmethode "spawn" auf ALLEN
  Plattformen (so wird unter Linux genau das getestet, was unter Windows laeuft; kein
  fork in einem Prozess mit Threads). Worker-Funktionen auf Modulebene, Daten nur ueber
  den Initializer (DataFrame, Strings, Dataclass-Configs), kein Lambda. workers == 1
  rechnet dieselbe Funktion ohne Pool im eigenen Prozess. Der Pool wird immer sauber
  geschlossen (with-Block; bei Fehlern/KeyboardInterrupt werden offene Auftraege
  storniert). Worker ignorieren SIGINT, Strg+C behandelt allein der Hauptprozess.
- Fortschritt: ASCII-Zeile auf stderr je Block mit Restzeit-Schaetzung (abschaltbar
  mit progress=False) oder eigener Callback progress(i_done, n, elapsed_s).
"""
from __future__ import annotations

import math
import multiprocessing
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import engine, metrics, permute, sweep
from .config import EngineConfig, GateConfig, SweepConfig
from .data import Bars
from .sweep import SweepResult, _fmt_pair, _resolve_template

__all__ = [
    "GateResult",
    "prepare_matrix",
    "gate1_check",
    "gate1",
    "gate2",
    "run_gates_1_2",
    "G2_PERM_START",
]

G1_NAME = "In-sample excellence"
G2_NAME = "Permutationstest"
G2_PERM_START = 1   # SPEC §6: Gate 2 permutiert ab Bar 1 (Bar 0 bleibt als Anker)
_WIN_MAX_WORKERS = 61  # Grenze von ProcessPoolExecutor unter Windows

ProgressArg = Union[None, bool, Callable[[int, int, float], Any]]


# ---------------------------------------------------------------------------
# Ergebnis
# ---------------------------------------------------------------------------
@dataclass
class GateResult:
    """Ergebnis eines Gates.

    gate: Nummer (1, 2, ...), name: Kurzname, passed: bestanden?, reason: Grund fuer
    das Nichtbestehen (ASCII, konkret mit Zahlen; "" wenn bestanden), metrics: Kennzahlen
    (siehe gate1/gate2), p_value: p-Wert (Gate 2; bei fruehem Abbruch die untere
    Schranke; None wenn nicht gerechnet), perm_values: Zielwerte der gerechneten
    Permutationen in Index-Reihenfolge (Laenge n_perm_done) oder None, n_perm: geplante
    Permutationen, n_perm_done: tatsaechlich gerechnete, early_stopped: frueh abgebrochen
    (nicht mehr bestehbar), chosen_params: Plateau-Wahl auf den echten Daten,
    sweep: SweepResult der echten Daten (falls in diesem Gate gerechnet), seconds: Laufzeit.
    """

    gate: int
    name: str
    passed: bool
    reason: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)
    p_value: Optional[float] = None
    perm_values: Optional[np.ndarray] = None
    n_perm: int = 0
    n_perm_done: int = 0
    early_stopped: bool = False
    chosen_params: Optional[Dict[str, Any]] = None
    sweep: Optional[SweepResult] = None
    seconds: float = 0.0
    wf: Optional[Any] = None    # Gate 3/4: walkforward.WFResult der echten Daten


# ---------------------------------------------------------------------------
# Zentrale Kette (echte Daten und Permutationen)
# ---------------------------------------------------------------------------
def prepare_matrix(
    bars: Any, template: Any, engine_cfg: EngineConfig, return_positions: bool = False
) -> tuple:
    """Returns-Matrix ueber das volle Gitter des Templates auf der GESAMTEN Bars-Serie.

    template: Template-Objekt oder Name. Rueckgabe (R, grid, shape) mit
    R = engine.returns_matrix(bars, template.position_fn, grid, engine_cfg) und
    (grid, shape) = template.grid(); return_positions=True -> (R, P, grid, shape).
    """
    tpl = _resolve_template(template)
    grid, shape = tpl.grid()
    if return_positions:
        R, P = engine.returns_matrix(bars, tpl.position_fn, grid, engine_cfg, return_positions=True)
        return R, P, grid, shape
    R = engine.returns_matrix(bars, tpl.position_fn, grid, engine_cfg)
    return R, grid, shape


def _sweep_chain(
    bars: Any,
    tpl: Any,
    grid: List[Dict[str, Any]],
    shape: Tuple[int, ...],
    engine_cfg: EngineConfig,
    sweep_cfg: SweepConfig,
    objective: str,
    bars_per_year: float,
    return_positions: bool = False,
) -> Tuple[SweepResult, np.ndarray, Optional[np.ndarray]]:
    """Die EINE Kette returns_matrix -> sweep_matrix (Gate 1, Gate 2 real, jede Permutation).

    Rueckgabe (SweepResult, R, P); P nur bei return_positions=True, sonst None.
    """
    if return_positions:
        R, P = engine.returns_matrix(bars, tpl.position_fn, grid, engine_cfg, return_positions=True)
    else:
        R, P = engine.returns_matrix(bars, tpl.position_fn, grid, engine_cfg), None
    sw = sweep.sweep_matrix(
        R, grid, shape, objective, bars_per_year, engine_cfg, sweep_cfg, template_name=tpl.name
    )
    return sw, R, P


def _config_parts(cfg: Any) -> Tuple[GateConfig, EngineConfig, SweepConfig, str]:
    """(gates, engine, sweep, objective) aus der Gesamt-Config; Ziel wird geprueft."""
    for attr in ("gates", "engine", "sweep"):
        if not hasattr(cfg, attr):
            raise ValueError("Gates: Config mit .gates/.engine/.sweep erwartet (Feld %r fehlt)" % attr)
    objective = cfg.engine.objective
    sweep.objective_base(objective)  # pf oder sharpe, sonst ValueError
    return cfg.gates, cfg.engine, cfg.sweep, objective


def _finite(value: Any, what: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s muss eine Zahl sein, nicht %r" % (what, value)) from None
    if not math.isfinite(v):
        raise ValueError("%s muss endlich sein, nicht %r" % (what, value))
    return v


# ---------------------------------------------------------------------------
# Gate 1
# ---------------------------------------------------------------------------
_SUSPECT = "(Verdacht auf Future-Data-Leak oder auswendig gelerntes Rauschen)"


def gate1_check(
    pf: float,
    sharpe: float,
    n_trades: int,
    plateau_ok: bool,
    plateau_reasons: Sequence[str],
    gate_cfg: GateConfig,
) -> Tuple[bool, List[str]]:
    """Urteil von Gate 1 aus den Kennzahlen an der gewaehlten Zelle (reine Funktion).

    Bestanden wenn pf >= g1_min_pf UND sharpe >= g1_min_sharpe UND n_trades >=
    g1_min_trades UND plateau_ok UND pf <= g1_max_pf UND sharpe <= g1_max_sharpe.
    Gruende (alle zutreffenden, feste Reihenfolge): PF zu klein, Sharpe zu klein, zu
    wenige Trades, Plateau-Gruende (aus SweepResult.reasons), verdaechtig perfekt (PF),
    verdaechtig perfekt (Sharpe). Nicht endliche Kennzahlen oder Schwellen -> ValueError.
    Rueckgabe (bestanden, Liste der Gruende); bestanden genau dann, wenn die Liste leer ist.
    """
    g = gate_cfg
    for name in ("g1_min_pf", "g1_min_sharpe", "g1_max_pf", "g1_max_sharpe", "g1_min_trades"):
        _finite(getattr(g, name), "gates." + name)
    pf = _finite(pf, "Gate 1: PF")
    sh = _finite(sharpe, "Gate 1: Sharpe")
    nt = int(n_trades)
    reasons: List[str] = []
    if pf < g.g1_min_pf:
        reasons.append("PF %s < %s" % _fmt_pair(pf, g.g1_min_pf, "2"))
    if sh < g.g1_min_sharpe:
        reasons.append("Sharpe %s < %s" % _fmt_pair(sh, g.g1_min_sharpe, "2"))
    if nt < g.g1_min_trades:
        reasons.append("nur %d Trades < %d" % (nt, int(g.g1_min_trades)))
    if not plateau_ok:
        reasons.extend(list(plateau_reasons) or ["Plateau-Check nicht bestanden"])
    if pf > g.g1_max_pf:
        reasons.append("verdaechtig perfekt: PF %s > %s %s" % (_fmt_pair(pf, g.g1_max_pf, "2") + (_SUSPECT,)))
    if sh > g.g1_max_sharpe:
        reasons.append(
            "verdaechtig perfekt: Sharpe %s > %s %s" % (_fmt_pair(sh, g.g1_max_sharpe, "2") + (_SUSPECT,))
        )
    passed = bool(
        pf >= g.g1_min_pf
        and sh >= g.g1_min_sharpe
        and nt >= g.g1_min_trades
        and plateau_ok
        and pf <= g.g1_max_pf
        and sh <= g.g1_max_sharpe
    )
    assert passed == (not reasons)
    return passed, reasons


def gate1(dev: Any, template: Any, cfg: Any) -> GateResult:
    """Gate 1 - In-sample excellence auf dem ganzen Entwicklungsfenster (SPEC §6).

    dev: Dev-Bars (nur Entwicklungsfenster), template: Template-Objekt oder Name,
    cfg: Gesamt-Config (cfg.gates, cfg.engine inkl. objective, cfg.sweep).
    Sweep (Plateau-Mitte) auf R von dev; an der gewaehlten Zelle perf_stats(R[chosen],
    P[chosen]) inkl. count_trades. metrics: pf, sharpe, n_trades, total_return,
    max_drawdown, value_at, objective, plateau_ratio, frac_pf_gt_1, n_bars.
    """
    t0 = time.perf_counter()
    gcfg, ecfg, scfg, objective = _config_parts(cfg)
    tpl = _resolve_template(template)
    grid, shape = tpl.grid()
    bpy = dev.bars_per_year
    sw, R, P = _sweep_chain(dev, tpl, grid, shape, ecfg, scfg, objective, bpy, return_positions=True)
    k = sw.chosen_idx
    stats = metrics.perf_stats(R[k], P[k], bpy, ecfg.pf_cap)
    passed, reasons = gate1_check(
        stats["pf"], stats["sharpe"], stats["n_trades"], sw.plateau_ok, sw.reasons, gcfg
    )
    m = {
        "pf": stats["pf"],
        "sharpe": stats["sharpe"],
        "n_trades": stats["n_trades"],
        "total_return": stats["total_return"],
        "max_drawdown": stats["max_drawdown"],
        "value_at": sw.value_at,
        "objective": objective,
        "plateau_ratio": sw.ratio,
        "frac_pf_gt_1": sw.frac_pf_gt_1,
        "n_bars": stats["n_bars"],
    }
    return GateResult(
        gate=1,
        name=G1_NAME,
        passed=passed,
        reason="; ".join(reasons),
        metrics=m,
        chosen_params=dict(sw.chosen_params),
        sweep=sw,
        seconds=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# Gate 2: Worker (Modulebene, spawn-sicher)
# ---------------------------------------------------------------------------
class _PermState:
    """Alles, was eine Permutation braucht (je Prozess einmal gebaut).

    Wird im Worker-Initializer aus picklebaren Daten erzeugt (DataFrame, Strings,
    Dataclass-Configs, Template-Name) bzw. bei workers == 1 lokal mit denselben Argumenten.
    """

    __slots__ = ("dev", "template", "grid", "shape", "engine_cfg", "sweep_cfg", "objective", "bpy")

    def __init__(
        self,
        df: Any,
        symbol: str,
        tf: str,
        source: str,
        template_ref: Any,
        engine_cfg: EngineConfig,
        sweep_cfg: SweepConfig,
        objective: str,
        bars_per_year: float,
    ):
        self.dev = Bars(df, symbol, tf, source, meta={"role": "dev"})
        self.template = _resolve_template(template_ref)
        self.grid, self.shape = self.template.grid()
        self.engine_cfg = engine_cfg
        self.sweep_cfg = sweep_cfg
        self.objective = objective
        self.bpy = float(bars_per_year)


_WORKER_STATE: Optional[_PermState] = None


def _init_worker(*initargs: Any) -> None:
    """Initializer der Worker-Prozesse: Zustand bauen, SIGINT ignorieren (Strg+C nur im Hauptprozess)."""
    global _WORKER_STATE
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except (ValueError, OSError, AttributeError):  # pragma: no cover - exotische Plattformen
        pass
    _WORKER_STATE = _PermState(*initargs)


def _perm_value_with(state: _PermState, seed: int) -> float:
    """Zielwert der Plateau-Wahl auf EINER Permutation (komplett neu optimiert)."""
    perm = permute.permute_bars(state.dev, G2_PERM_START, seed)  # neues Bars-Objekt, eigener Cache
    sw, _, _ = _sweep_chain(
        perm, state.template, state.grid, state.shape, state.engine_cfg, state.sweep_cfg,
        state.objective, state.bpy,
    )
    return float(sw.value_at)


def _perm_value(seed: int) -> float:
    """Worker-Funktion fuer den Pool (Zustand aus _init_worker)."""
    if _WORKER_STATE is None:
        raise RuntimeError("Gate 2: Worker nicht initialisiert (_init_worker fehlt)")
    return _perm_value_with(_WORKER_STATE, seed)


def _map_local(state: _PermState, seeds: Sequence[int]) -> List[float]:
    return [_perm_value_with(state, s) for s in seeds]


def _map_pool(pool: ProcessPoolExecutor, seeds: Sequence[int]) -> List[float]:
    return list(pool.map(_perm_value, seeds))


# ---------------------------------------------------------------------------
# Gate 2: Fortschritt
# ---------------------------------------------------------------------------
def _fmt_duration(s: float, decimals: int = 0) -> str:
    """Dauer als ASCII: '12.3 s' / '70 s' unter 1 min, sonst '4 min 05 s' bzw. '1 h 07 min'."""
    s = max(0.0, float(s))
    if s < 59.5:
        return ("%." + str(decimals) + "f s") % s
    total = int(round(s))
    m, sec = divmod(total, 60)
    if m < 60:
        return "%d min %02d s" % (m, sec)
    h, m = divmod(m, 60)
    return "%d h %02d min" % (h, m)


class _StderrProgress:
    """Standard-Fortschritt: eine ASCII-Zeile je Block auf stderr mit Restzeit-Schaetzung."""

    def __init__(self, label: str):
        self.label = label

    def __call__(self, done: int, n: int, elapsed: float) -> None:
        rest = elapsed / done * (n - done) if done > 0 else 0.0
        line = "Gate 2: %d/%d Permutationen (%s), %s, Rest ca. %s" % (
            done, n, self.label, _fmt_duration(elapsed, 1), _fmt_duration(rest))
        stream = sys.stderr
        stream.write(line.encode("ascii", "replace").decode("ascii") + "\n")
        stream.flush()


def _progress_fn(progress: ProgressArg, label: str) -> Optional[Callable[[int, int, float], Any]]:
    if progress is None or progress is True:
        return _StderrProgress(label)
    if progress is False:
        return None
    if callable(progress):
        return progress
    raise ValueError("Gate 2: progress muss None, True, False oder aufrufbar sein, nicht %r" % (progress,))


# ---------------------------------------------------------------------------
# Gate 2: Blockschleife
# ---------------------------------------------------------------------------
def _block_loop(
    map_fn: Callable[[Sequence[int]], List[float]],
    n: int,
    base_seed: int,
    chunk: int,
    real: float,
    alpha: float,
    progress_fn: Optional[Callable[[int, int, float], Any]],
    t0: float,
) -> Tuple[np.ndarray, int, int, bool]:
    """Permutationen blockweise in Index-Reihenfolge; Rueckgabe (Werte, erledigt, Treffer, abgebrochen).

    Nach jedem Block: Treffer = #{perm >= real} (wie metrics.p_value, Gleichstand zaehlt);
    ist (1 + Treffer) / (1 + n) >= alpha und noch nicht alles gerechnet -> Abbruch.
    """
    values = np.empty(n, dtype=np.float64)
    done = 0
    hits = 0
    for b0 in range(0, n, chunk):
        b1 = min(b0 + chunk, n)
        seeds = [permute.perm_seed(base_seed, i) for i in range(b0, b1)]
        vals = map_fn(seeds)
        if len(vals) != b1 - b0:  # pragma: no cover - Schutz gegen kaputte map-Implementierung
            raise RuntimeError("Gate 2: %d Ergebnisse fuer %d Permutationen" % (len(vals), b1 - b0))
        values[b0:b1] = vals
        done = b1
        hits = int(np.count_nonzero(values[:done] >= real))
        if progress_fn is not None:
            progress_fn(done, n, time.perf_counter() - t0)
        if done < n and (1.0 + hits) / (1.0 + n) >= alpha:
            return values[:done].copy(), done, hits, True
    return values, done, hits, False


def _effective_workers(workers: int, n: int, chunk: int) -> int:
    """Sinnvolle Prozesszahl: nie mehr als n und als Auftraege je Block (chunk_size), unter
    Windows hoechstens 61 (Grenze von ProcessPoolExecutor). Ergebnis 1 -> ohne Pool rechnen
    (die Zahlen sind ohnehin fuer jede Prozesszahl bitgleich)."""
    eff = min(int(workers), n, chunk)
    if sys.platform == "win32":
        eff = min(eff, _WIN_MAX_WORKERS)
    return max(1, eff)


def _run_permutations(
    dev: Any,
    tpl: Any,
    engine_cfg: EngineConfig,
    sweep_cfg: SweepConfig,
    objective: str,
    bpy: float,
    n: int,
    base_seed: int,
    chunk: int,
    workers: int,
    real: float,
    alpha: float,
    progress_fn: Optional[Callable[[int, int, float], Any]],
) -> Tuple[np.ndarray, int, int, bool]:
    """Fuehrt die Blockschleife ohne Pool (workers == 1) oder mit spawn-Pool aus."""
    from . import strategies  # lazy (Paket importiert engine/indicators)

    # registrierte Templates per Name (picklebar, Worker holen es aus der Registry),
    # sonst das Objekt selbst (muss dann picklebar sein, z. B. auf Modulebene definiert)
    template_ref: Any = tpl.name if strategies.REGISTRY.get(tpl.name) is tpl else tpl
    initargs = (dev.df, dev.symbol, dev.tf, dev.source, template_ref, engine_cfg, sweep_cfg,
                objective, float(bpy))
    eff = _effective_workers(workers, n, chunk)
    t0 = time.perf_counter()
    if eff <= 1:
        state = _PermState(*initargs)
        return _block_loop(partial(_map_local, state), n, base_seed, chunk, real, alpha, progress_fn, t0)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=eff, mp_context=ctx, initializer=_init_worker, initargs=initargs
    ) as pool:
        try:
            return _block_loop(partial(_map_pool, pool), n, base_seed, chunk, real, alpha, progress_fn, t0)
        except BaseException:
            # Fehler, Strg+C oder Abbruch im Callback: offene Auftraege stornieren, Worker beenden
            pool.shutdown(wait=True, cancel_futures=True)
            raise


# ---------------------------------------------------------------------------
# Gate 2
# ---------------------------------------------------------------------------
from .config import SPEC_ALPHA_G2, SPEC_PERM2, spec_warnings  # noqa: E402,F401  (Re-Export)
from .metrics import format_p  # noqa: E402,F401  (Re-Export)


def _fmt_p(p: float, alpha: Optional[float] = None) -> str:
    return format_p(p, alpha)


def gate2(
    dev: Any,
    template: Any,
    cfg: Any,
    real_value: Optional[float] = None,
    progress: ProgressArg = None,
) -> GateResult:
    """Gate 2 - Permutationstest auf dem Entwicklungsfenster (SPEC §6).

    dev: Dev-Bars, template: Template-Objekt oder Name, cfg: Gesamt-Config (perm2,
    workers, gates.seed/chunk_size/g2_alpha, engine inkl. objective, sweep).
    real_value: Zielwert der Plateau-Wahl auf den echten Dev-Daten (z. B. aus Gate 1);
    None -> mit derselben Kette neu berechnet (dann auch chosen_params/sweep gesetzt).
    progress: None/True = ASCII-Zeile je Block auf stderr, False = still, oder
    Callback progress(i_done, n, elapsed_s).
    metrics: real, p_value, n_perm, n_perm_done, hits, perm_mean, perm_std (ddof=1),
    perm_max, alpha, min_p.
    """
    t0 = time.perf_counter()
    gcfg, ecfg, scfg, objective = _config_parts(cfg)
    tpl = _resolve_template(template)
    n = int(cfg.perm2)
    workers = int(cfg.workers)
    chunk = int(gcfg.chunk_size)
    alpha = _finite(gcfg.g2_alpha, "gates.g2_alpha")
    if n < 1:
        raise ValueError("Gate 2: perm2 muss >= 1 sein, nicht %d" % n)
    if workers < 1:
        raise ValueError("Gate 2: workers muss >= 1 sein, nicht %d" % workers)
    if chunk < 1:
        raise ValueError("Gate 2: gates.chunk_size muss >= 1 sein, nicht %d" % chunk)
    if not 0.0 < alpha < 1.0:
        raise ValueError("Gate 2: gates.g2_alpha muss in (0, 1) liegen, nicht %r" % alpha)
    real_given = None if real_value is None else _finite(real_value, "Gate 2: real_value")
    min_p = 1.0 / (1.0 + n)  # gleiche Formel wie metrics.p_value mit 0 Treffern
    base_metrics: Dict[str, Any] = {
        "real": real_given,
        "p_value": None,
        "n_perm": n,
        "n_perm_done": 0,
        "hits": None,
        "perm_mean": None,
        "perm_std": None,
        "perm_max": None,
        "alpha": alpha,
        "min_p": min_p,
    }

    # Unbestehbar-Pruefung vorab (keine Rechnung)
    if min_p >= alpha:
        return GateResult(
            gate=2,
            name=G2_NAME,
            passed=False,
            reason="Gate 2 mit n=%d Permutationen nicht bestehbar (min. p = %s >= alpha %g; "
                   "mindestens %d Permutationen noetig)" % (n, _fmt_p(min_p), alpha, _min_perms(alpha)),
            metrics=base_metrics,
            n_perm=n,
            seconds=time.perf_counter() - t0,
        )

    bpy = dev.bars_per_year
    real_sweep: Optional[SweepResult] = None
    if real_given is None:
        grid, shape = tpl.grid()
        real_sweep, _, _ = _sweep_chain(dev, tpl, grid, shape, ecfg, scfg, objective, bpy)
        real = float(real_sweep.value_at)
    else:
        real = real_given

    values, done, hits, early = _run_permutations(
        dev, tpl, ecfg, scfg, objective, bpy, n, int(gcfg.seed), chunk, workers, real, alpha,
        _progress_fn(progress, tpl.name),
    )
    if early:
        p = (1.0 + hits) / (1.0 + n)  # untere Schranke des endgueltigen p
        passed = False
        reason = ("p >= %s nach %d von %d Permutationen - nicht mehr bestehbar (alpha %g; %d "
                  "Permutationen >= realer Wert %.4f)" % (_fmt_p(p, alpha), done, n, alpha, hits, real))
    else:
        p = metrics.p_value(real, values)
        passed = bool(p < alpha)
        if passed:
            reason = ""
        else:
            reason = ("p = %s >= alpha %g (%d von %d Permutationen >= realer Wert %.4f)"
                      % (_fmt_p(p, alpha), alpha, hits, n, real))
    m = dict(base_metrics)
    m.update({
        "real": real,
        "p_value": p,
        "n_perm_done": done,
        "hits": hits,
        "perm_mean": float(np.mean(values)),
        "perm_std": float(np.std(values, ddof=1)) if done >= 2 else 0.0,
        "perm_max": float(np.max(values)),
    })
    return GateResult(
        gate=2,
        name=G2_NAME,
        passed=passed,
        reason=reason,
        metrics=m,
        p_value=p,
        perm_values=values,
        n_perm=n,
        n_perm_done=done,
        early_stopped=early,
        chosen_params=dict(real_sweep.chosen_params) if real_sweep is not None else None,
        sweep=real_sweep,
        seconds=time.perf_counter() - t0,
    )


def _min_perms(alpha: float) -> int:
    """Kleinstes n mit 1 / (1 + n) < alpha (gleiche Gleitkomma-Formel wie die Pruefung)."""
    n = max(1, int(math.floor(1.0 / alpha)) - 1)
    while 1.0 / (1.0 + n) >= alpha:
        n += 1
    return n


# ---------------------------------------------------------------------------
# Gate 1 + 2
# ---------------------------------------------------------------------------
def run_gates_1_2(dev: Any, template: Any, cfg: Any, progress: ProgressArg = None) -> List[GateResult]:
    """Gate 1, nur bei Bestehen Gate 2 (Reihenfolge fest, Abbruch beim ersten Durchfall).

    Gate 2 bekommt den realen Zielwert (value_at der Plateau-Wahl) aus Gate 1, damit
    echter Wert und Permutationen garantiert aus derselben Kette stammen; chosen_params
    von Gate 2 = Wahl aus Gate 1. Rueckgabe: Liste der gerechneten Gates (1 oder 2 Eintraege).
    """
    tpl = _resolve_template(template)
    g1 = gate1(dev, tpl, cfg)
    results = [g1]
    if not g1.passed:
        return results
    g2 = gate2(dev, tpl, cfg, real_value=g1.sweep.value_at, progress=progress)
    g2.chosen_params = dict(g1.chosen_params)
    results.append(g2)
    return results
