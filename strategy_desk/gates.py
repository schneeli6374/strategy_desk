"""Gate 1 (In-sample excellence), Gate 2 (Permutationstest), Gate 4 (Walk-forward-
Permutation) und die Gesamtkette Gate 1 -> 4 - SPEC §6.

Gate 1 + 2 laufen AUSSCHLIESSLICH auf dem Entwicklungsfenster (Dev-Bars aus
split.dev_bars); der Walk-forward-Bereich ist fuer sie unsichtbar. Gate 3 (Modul
walkforward) und Gate 4 laufen auf der vollen Serie (Abschnitt "Gate 4" unten).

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

Gate 4 (Walk-forward-Permutation, Vertrag Phase 4b):

- D = split.dev_end (erster Walk-forward-Bar). Permutation i: permute.permute_bars(full,
  start=D, seed=permute.perm_seed(cfg.gates.seed4, i)) -> Bars < D bitgenau echt, nur der
  Walk-forward-Bereich wird permutiert. Auf JEDER Version laeuft der komplette
  Walk-forward (walkforward.walkforward_value: gleiche Folds, gleiches Gitter, gleiches
  Ziel, gleiche Plateau-Wahl, Returns-Matrix je Permutation neu). Zielwert = metrics.metric
  der zusammengesetzten OOS-Returns. real = derselbe Wert auf den echten Daten (aus Gate 3,
  WFResult.value, oder hier mit walkforward.run_walkforward berechnet).
- p = (1 + #{perm >= real}) / (1 + n), n = cfg.perm4 (SPEC: >= 200; kleiner erlaubt, dann
  config.spec_warnings_g4). alpha = gates.g4_alpha_short, wenn die OOS-Spanne
  (T[e_last - 1] - T[D] + 1 Bar, Folds aus walkforward.fold_bounds, verworfene letzte Fold
  zaehlt nicht) < gates.g4_long_oos_days Tage ist, sonst gates.g4_alpha_long
  (Grenzfall genau 730 Tage -> alpha_long).
- Unbestehbar-Pruefung vorab (1 / (1 + n) >= alpha -> durchgefallen, keine Rechnung),
  frueher Abbruch blockweise (chunk_size) und Parallelisierung exakt wie Gate 2 (dieselbe
  Blockschleife, dieselben Bloecke, spawn-Pool) -> fuer jedes workers bitgleich.
  Worker-Zustand: volles DataFrame, symbol, tf, source, D, Template-Referenz, Config
  (alles picklebar), Worker-Funktion _wf_perm_value auf Modulebene.
- Fortschritt wie Gate 2 mit dem Praefix "Gate 4:" (Gate 4 ist langsam: Restzeit-
  Schaetzung, damit man es vor dem Schlafen starten kann).

run_gates: Gate 1 -> Gate 2 (auf dev_bars) -> Gate 3 -> Gate 4 (auf der vollen Serie),
Abbruch beim ersten Durchfall. walkforward wird nur lazy (in Funktionen) importiert,
weil walkforward selbst GateResult aus diesem Modul importiert.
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
import pandas as pd

from . import config as _config
from . import engine, metrics, permute, sweep
from . import split as _split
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
    "gate4",
    "run_gates",
    "oos_span_days",
    "g4_alpha",
    "G2_PERM_START",
]

G1_NAME = "In-sample excellence"
G2_NAME = "Permutationstest"
G4_NAME = "WF-Permutation"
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


def _ignore_sigint() -> None:
    """Worker ignorieren SIGINT (Strg+C behandelt allein der Hauptprozess)."""
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except (ValueError, OSError, AttributeError):  # pragma: no cover - exotische Plattformen
        pass


def _init_worker(*initargs: Any) -> None:
    """Initializer der Worker-Prozesse: Zustand bauen, SIGINT ignorieren (Strg+C nur im Hauptprozess)."""
    global _WORKER_STATE
    _ignore_sigint()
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
    """Standard-Fortschritt: eine ASCII-Zeile je Block auf stderr mit Restzeit-Schaetzung.

    Format: "<gate>: 150/1000 Permutationen (<label>), 12.3 s, Rest ca. 70 s"
    (gate = "Gate 2" bzw. "Gate 4", label = Template-Name). Restzeit = bisherige Zeit je
    Permutation mal verbleibende Permutationen.
    """

    def __init__(self, label: str, gate: str = "Gate 2"):
        self.label = label
        self.gate = gate

    def __call__(self, done: int, n: int, elapsed: float) -> None:
        rest = elapsed / done * (n - done) if done > 0 else 0.0
        line = "%s: %d/%d Permutationen (%s), %s, Rest ca. %s" % (
            self.gate, done, n, self.label, _fmt_duration(elapsed, 1), _fmt_duration(rest))
        stream = sys.stderr
        stream.write(line.encode("ascii", "replace").decode("ascii") + "\n")
        stream.flush()


def _progress_fn(
    progress: ProgressArg, label: str, gate: str = "Gate 2"
) -> Optional[Callable[[int, int, float], Any]]:
    """None/True -> _StderrProgress(label, gate), False -> None, Callback -> unveraendert."""
    if progress is None or progress is True:
        return _StderrProgress(label, gate)
    if progress is False:
        return None
    if callable(progress):
        return progress
    raise ValueError("%s: progress muss None, True, False oder aufrufbar sein, nicht %r" % (gate, progress))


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
    what: str = "Gate 2",
) -> Tuple[np.ndarray, int, int, bool]:
    """Permutationen blockweise in Index-Reihenfolge; Rueckgabe (Werte, erledigt, Treffer, abgebrochen).

    Seeds des Blocks [b0, b1): permute.perm_seed(base_seed, i) fuer i in [b0, b1).
    Nach jedem Block: Treffer = #{perm >= real} (wie metrics.p_value, Gleichstand zaehlt);
    ist (1 + Treffer) / (1 + n) >= alpha und noch nicht alles gerechnet -> Abbruch.
    Gemeinsam fuer Gate 2 und Gate 4 (what = Gate-Name fuer Fehlermeldungen).
    """
    values = np.empty(n, dtype=np.float64)
    done = 0
    hits = 0
    for b0 in range(0, n, chunk):
        b1 = min(b0 + chunk, n)
        seeds = [permute.perm_seed(base_seed, i) for i in range(b0, b1)]
        vals = map_fn(seeds)
        if len(vals) != b1 - b0:  # pragma: no cover - Schutz gegen kaputte map-Implementierung
            raise RuntimeError("%s: %d Ergebnisse fuer %d Permutationen" % (what, len(vals), b1 - b0))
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


def _template_ref(tpl: Any) -> Any:
    """Picklebare Template-Referenz fuer Worker: registrierte Templates per Name (Worker
    holen es aus der Registry), sonst das Objekt selbst (muss dann picklebar sein, z. B.
    auf Modulebene definiert)."""
    from . import strategies  # lazy (Paket importiert engine/indicators)

    return tpl.name if strategies.REGISTRY.get(tpl.name) is tpl else tpl


def _run_blocks(
    state_cls: Callable[..., Any],
    map_local: Callable[[Any, Sequence[int]], List[float]],
    initializer: Callable[..., None],
    map_pool: Callable[[ProcessPoolExecutor, Sequence[int]], List[float]],
    initargs: tuple,
    n: int,
    base_seed: int,
    chunk: int,
    workers: int,
    real: float,
    alpha: float,
    progress_fn: Optional[Callable[[int, int, float], Any]],
    what: str = "Gate 2",
) -> Tuple[np.ndarray, int, int, bool]:
    """Blockschleife ohne Pool (effektiv 1 Prozess) oder mit spawn-Pool - fuer Gate 2 und 4.

    workers == 1: state = state_cls(*initargs) im eigenen Prozess, Werte ueber
    map_local(state, seeds). Sonst: ProcessPoolExecutor (spawn) mit initializer(*initargs)
    je Worker, Werte ueber map_pool(pool, seeds) (pool.map haelt die Reihenfolge ein).
    Beide Wege rechnen je Seed dieselbe Funktion -> bitgleiche Ergebnisse.
    """
    eff = _effective_workers(workers, n, chunk)
    t0 = time.perf_counter()
    if eff <= 1:
        state = state_cls(*initargs)
        return _block_loop(partial(map_local, state), n, base_seed, chunk, real, alpha, progress_fn, t0,
                           what)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=eff, mp_context=ctx, initializer=initializer, initargs=initargs
    ) as pool:
        try:
            return _block_loop(partial(map_pool, pool), n, base_seed, chunk, real, alpha, progress_fn, t0,
                               what)
        except BaseException:
            # Fehler, Strg+C oder Abbruch im Callback: offene Auftraege stornieren, Worker beenden
            pool.shutdown(wait=True, cancel_futures=True)
            raise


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
    """Gate 2: Blockschleife ohne Pool (workers == 1) oder mit spawn-Pool."""
    initargs = (dev.df, dev.symbol, dev.tf, dev.source, _template_ref(tpl), engine_cfg, sweep_cfg,
                objective, float(bpy))
    return _run_blocks(_PermState, _map_local, _init_worker, _map_pool, initargs, n, base_seed, chunk,
                       workers, real, alpha, progress_fn, "Gate 2")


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


# ---------------------------------------------------------------------------
# Gate 4: Worker (Modulebene, spawn-sicher)
# ---------------------------------------------------------------------------
from .config import SPEC_ALPHA_G4, SPEC_PERM4, spec_warnings_g4  # noqa: E402,F401  (Re-Export)

_DAY = pd.Timedelta(days=1)


class _WFPermState:
    """Alles, was eine Gate-4-Permutation braucht (je Prozess einmal gebaut).

    Aus picklebaren Daten: volles DataFrame (alle Bars), symbol, tf, source, D (erster
    Walk-forward-Bar), Template-Referenz (Name oder picklebares Objekt) und die
    Gesamt-Config (Dataclasses). Bei workers == 1 lokal mit denselben Argumenten gebaut.
    """

    __slots__ = ("full", "D", "template", "cfg")

    def __init__(self, df: Any, symbol: str, tf: str, source: str, D: int, template_ref: Any, cfg: Any):
        self.full = Bars(df, symbol, tf, source, meta={"role": "full"})
        self.D = int(D)
        self.template = _resolve_template(template_ref)
        self.cfg = cfg


_WF_WORKER_STATE: Optional[_WFPermState] = None


def _init_wf_worker(*initargs: Any) -> None:
    """Initializer der Gate-4-Worker: Zustand bauen, SIGINT ignorieren."""
    global _WF_WORKER_STATE
    _ignore_sigint()
    _WF_WORKER_STATE = _WFPermState(*initargs)


def _wf_perm_value_with(state: _WFPermState, seed: int) -> float:
    """Zielwert des KOMPLETTEN Walk-forwards auf EINER Permutation des WF-Bereichs.

    permute_bars ab D (Bars < D bitgenau echt), dann walkforward.walkforward_value mit
    denselben Folds, demselben Gitter, demselben Ziel und derselben Plateau-Wahl wie auf
    den echten Daten (Returns-Matrix neu auf der permutierten Serie).
    """
    from . import walkforward  # lazy: walkforward importiert gates

    perm = permute.permute_bars(state.full, state.D, seed)  # neues Bars-Objekt, eigener Cache
    return float(walkforward.walkforward_value(perm, state.D, state.template, state.cfg))


def _wf_perm_value(seed: int) -> float:
    """Worker-Funktion fuer den Gate-4-Pool (Zustand aus _init_wf_worker)."""
    if _WF_WORKER_STATE is None:
        raise RuntimeError("Gate 4: Worker nicht initialisiert (_init_wf_worker fehlt)")
    return _wf_perm_value_with(_WF_WORKER_STATE, seed)


def _map_local_wf(state: _WFPermState, seeds: Sequence[int]) -> List[float]:
    return [_wf_perm_value_with(state, s) for s in seeds]


def _map_pool_wf(pool: ProcessPoolExecutor, seeds: Sequence[int]) -> List[float]:
    return list(pool.map(_wf_perm_value, seeds))


# ---------------------------------------------------------------------------
# Gate 4: Hilfen
# ---------------------------------------------------------------------------
def _check_split(full: Any, split: Any) -> int:
    """D = split.dev_end, nachdem geprueft ist, dass der Split zu den vollen Bars passt.

    Gleiche Pruefung wie split.dev_bars (Laenge, Zeit der letzten Dev-Bar und der ersten
    WF-Bar); passt er nicht -> ValueError (anderer Datensatz?).
    """
    n = len(full)
    D = int(split.dev_end)
    if int(split.n_total) != n or not (1 <= D < n):
        raise ValueError("Gate 4: Split (n_total=%d, dev_end=%d) passt nicht zu den Bars (n=%d)"
                         % (int(split.n_total), D, n))
    times = pd.DatetimeIndex(full.df.index)
    if times[0] != split.dev_start_time or times[D - 1] != split.dev_end_time \
            or times[D] != split.wf_start_time:
        raise ValueError("Gate 4: Split passt nicht zu den Zeiten der Bars (anderer Datensatz?)")
    return D


def oos_span_days(full: Any, D: int, cfg: Any) -> float:
    """OOS-Spanne des Walk-forwards in Tagen: (T[e_last - 1] - T[D] + 1 Bar) / 1 Tag.

    Folds aus walkforward.fold_bounds (gleiche Einstellungen wie Gate 3: cfg.train_days,
    gates.wf_step_days, gates.wf_last_fold_min_frac); eine verworfene letzte Fold zaehlt
    nicht. Reine Funktion des Zeitindex (keine Preise), daher fuer echte Daten und alle
    Permutationen gleich. Kein Fold moeglich -> InsufficientData (aus fold_bounds).
    """
    from . import walkforward  # lazy

    times = pd.DatetimeIndex(full.df.index)
    folds, _dropped = walkforward.fold_bounds(
        times, int(D), cfg.train_days, cfg.gates.wf_step_days, cfg.gates.wf_last_fold_min_frac,
        _config.tf_hours(full.tf))
    if not folds:  # pragma: no cover - fold_bounds wirft dann selbst InsufficientData
        raise _split.InsufficientData("Gate 4: kein Walk-forward-Fold moeglich")
    b0, e_last = int(folds[0][1]), int(folds[-1][2])
    if b0 != int(D):
        raise ValueError("Gate 4: erste Fold beginnt bei %d statt bei D=%d" % (b0, int(D)))
    bar = pd.Timedelta(milliseconds=_config.tf_ms(full.tf))
    return float((times[e_last - 1] - times[b0] + bar) / _DAY)


def g4_alpha(oos_days: float, gate_cfg: GateConfig) -> float:
    """alpha von Gate 4: g4_alpha_short bei OOS < g4_long_oos_days Tagen, sonst g4_alpha_long."""
    return float(gate_cfg.g4_alpha_short) if float(oos_days) < float(gate_cfg.g4_long_oos_days) \
        else float(gate_cfg.g4_alpha_long)


def _oos_text(oos_days: float, long_days: float) -> str:
    """'OOS 540.0 Tage < 730.0' bzw. '>=' (Zahlen runden nie auf denselben Text)."""
    a, b = _fmt_pair(float(oos_days), float(long_days), "1")
    return "OOS %s Tage %s %s" % (a, "<" if float(oos_days) < float(long_days) else ">=", b)


# ---------------------------------------------------------------------------
# Gate 4
# ---------------------------------------------------------------------------
def gate4(
    full: Any,
    split: Any,
    template: Any,
    cfg: Any,
    real_value: Optional[float] = None,
    progress: ProgressArg = None,
) -> GateResult:
    """Gate 4 - Walk-forward-Permutation auf der vollen Serie (SPEC §6, Vertrag Phase 4b).

    full: ALLE Bars (Entwicklungsfenster + Walk-forward-Bereich), split: split.Split zu
    diesen Bars (D = split.dev_end), template: Template-Objekt oder Name, cfg:
    Gesamt-Config (perm4, workers, train_days, gates.seed4/chunk_size/g4_*/wf_*, engine
    inkl. objective, sweep). real_value: Walk-forward-Zielwert der echten Daten (aus
    Gate 3: WFResult.value); None -> mit walkforward.run_walkforward berechnet (dann auch
    wf und chosen_params = Params der letzten Fold gesetzt). progress wie gate2 (Praefix
    "Gate 4:"). Verfahren: Modul-Docstring.
    metrics: real, p_value, alpha, oos_days, n_perm, n_perm_done, hits, perm_mean,
    perm_std (ddof=1), perm_max, min_p, objective, long_oos_days.
    """
    t0 = time.perf_counter()
    gcfg, ecfg, scfg, objective = _config_parts(cfg)
    tpl = _resolve_template(template)
    n = int(cfg.perm4)
    workers = int(cfg.workers)
    chunk = int(gcfg.chunk_size)
    if n < 1:
        raise ValueError("Gate 4: perm4 muss >= 1 sein, nicht %d" % n)
    if workers < 1:
        raise ValueError("Gate 4: workers muss >= 1 sein, nicht %d" % workers)
    if chunk < 1:
        raise ValueError("Gate 4: gates.chunk_size muss >= 1 sein, nicht %d" % chunk)
    for name in ("g4_alpha_short", "g4_alpha_long"):
        a = _finite(getattr(gcfg, name), "gates." + name)
        if not 0.0 < a < 1.0:
            raise ValueError("Gate 4: gates.%s muss in (0, 1) liegen, nicht %r" % (name, a))
    long_days = _finite(gcfg.g4_long_oos_days, "gates.g4_long_oos_days")
    if long_days <= 0:
        raise ValueError("Gate 4: gates.g4_long_oos_days muss > 0 sein, nicht %r" % long_days)
    seed4 = int(gcfg.seed4)
    real_given = None if real_value is None else _finite(real_value, "Gate 4: real_value")

    D = _check_split(full, split)
    oos_days = oos_span_days(full, D, cfg)  # nur Zeitindex, keine Rechnung auf Preisen
    alpha = g4_alpha(oos_days, gcfg)
    oos_txt = _oos_text(oos_days, long_days)
    min_p = 1.0 / (1.0 + n)  # gleiche Formel wie metrics.p_value mit 0 Treffern
    base_metrics: Dict[str, Any] = {
        "real": real_given,
        "p_value": None,
        "alpha": alpha,
        "oos_days": oos_days,
        "n_perm": n,
        "n_perm_done": 0,
        "hits": None,
        "perm_mean": None,
        "perm_std": None,
        "perm_max": None,
        "min_p": min_p,
        "objective": objective,
        "long_oos_days": long_days,
    }

    # Unbestehbar-Pruefung vorab (keine Permutation, kein Walk-forward)
    if min_p >= alpha:
        return GateResult(
            gate=4,
            name=G4_NAME,
            passed=False,
            reason="Gate 4 mit n=%d Permutationen nicht bestehbar (min. p = %s >= alpha %g, %s; "
                   "mindestens %d Permutationen noetig)" % (n, _fmt_p(min_p), alpha, oos_txt, _min_perms(alpha)),
            metrics=base_metrics,
            n_perm=n,
            seconds=time.perf_counter() - t0,
        )

    wf_real = None
    if real_given is None:
        from . import walkforward  # lazy

        wf_real = walkforward.run_walkforward(full, D, tpl, cfg)
        real = _finite(wf_real.value, "Gate 4: Walk-forward-Wert der echten Daten")
    else:
        real = real_given

    initargs = (full.df, full.symbol, full.tf, full.source, D, _template_ref(tpl), cfg)
    values, done, hits, early = _run_blocks(
        _WFPermState, _map_local_wf, _init_wf_worker, _map_pool_wf, initargs, n, seed4, chunk, workers,
        real, alpha, _progress_fn(progress, tpl.name, "Gate 4"), "Gate 4",
    )
    if early:
        p = (1.0 + hits) / (1.0 + n)  # untere Schranke des endgueltigen p
        passed = False
        reason = ("p >= %s nach %d von %d Permutationen - nicht mehr bestehbar (alpha %g, %s; %d "
                  "Permutationen >= realer WF-Wert %.4f)" % (_fmt_p(p, alpha), done, n, alpha, oos_txt, hits, real))
    else:
        p = metrics.p_value(real, values)
        passed = bool(p < alpha)
        if passed:
            reason = ""
        else:
            reason = ("p = %s >= alpha %g (%s; %d von %d Permutationen >= realer WF-Wert %.4f)"
                      % (_fmt_p(p, alpha), alpha, oos_txt, hits, n, real))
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
    chosen = None
    if wf_real is not None and getattr(wf_real, "folds", None):
        chosen = dict(wf_real.folds[-1].params)
    return GateResult(
        gate=4,
        name=G4_NAME,
        passed=passed,
        reason=reason,
        metrics=m,
        p_value=p,
        perm_values=values,
        n_perm=n,
        n_perm_done=done,
        early_stopped=early,
        chosen_params=chosen,
        seconds=time.perf_counter() - t0,
        wf=wf_real,
    )


# ---------------------------------------------------------------------------
# Gesamtkette Gate 1 -> 4
# ---------------------------------------------------------------------------
def run_gates(
    full: Any,
    split: Any,
    template: Any,
    cfg: Any,
    progress: ProgressArg = None,
    on_oos: Optional[Callable[[], Any]] = None,
) -> List[GateResult]:
    """Alle 4 Gates in fester Reihenfolge, Abbruch beim ersten Durchfall (SPEC §6).

    full: alle Bars, split: split.split_dev_wf(full, ...). Gate 1 + 2 laufen auf
    dev = split.dev_bars(full, split) (Walk-forward-Bereich unsichtbar, identisch zu
    run_gates_1_2), Gate 3 (walkforward.gate3) und Gate 4 auf der vollen Serie. Gate 4
    bekommt den realen Wert aus Gate 3 (GateResult.wf.value), damit echter Wert und
    Permutationen aus derselben Rechnung stammen; Gate 4 uebernimmt wf und chosen_params
    von Gate 3. progress geht an Gate 2 und Gate 4. Rueckgabe: Liste der gerechneten
    Gates (1 bis 4 Eintraege; der letzte ist der erste Durchfall, falls es einen gibt).
    Ausnahmen (z. B. InsufficientData aus Gate 3, wenn keine Fold moeglich ist, oder
    Fehler in einem Worker, auch Strg+C) werden an den Aufrufer (research)
    weitergereicht; die bis dahin fertigen Gates haengen dann als Attribut
    ``partial_results`` an der Ausnahme (fuer Log/Report, nichts geht verloren).

    on_oos: wird genau einmal aufgerufen, BEVOR Gate 3 den Walk-forward-Bereich liest
    (SPEC §13: jede OOS-Bewertung zaehlt, auch wenn Gate 3/4 danach abbrechen).
    """
    tpl = _resolve_template(template)
    results: List[GateResult] = []
    try:
        dev = _split.dev_bars(full, split)
        results.extend(run_gates_1_2(dev, tpl, cfg, progress=progress))
        if len(results) < 2 or not results[-1].passed:
            return results
        from . import walkforward  # lazy: walkforward importiert gates

        if on_oos is not None:
            on_oos()
        g3 = walkforward.gate3(full, split, tpl, cfg)
        results.append(g3)
        if not g3.passed:
            return results
        if g3.wf is None:
            raise RuntimeError("Gate 3 lieferte kein Walk-forward-Ergebnis (wf fehlt)")
        g4 = gate4(full, split, tpl, cfg, real_value=g3.wf.value, progress=progress)
        g4.wf = g3.wf
        g4.chosen_params = dict(g3.chosen_params) if g3.chosen_params is not None else None
        results.append(g4)
        return results
    except BaseException as exc:
        try:
            exc.partial_results = list(results)  # type: ignore[attr-defined]
        except Exception:  # pragma: no cover - Ausnahmen ohne Attribute (sehr selten)
            pass
        raise
