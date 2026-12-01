"""Parameter-Sweep und Plateau-Wahl (SPEC §5).

Grundsatz: Ein echter Edge ueberlebt einen weiten Parameterbereich; ein Zufallstreffer
zerfaellt, wenn man den Wert um einen Schritt verschiebt. Deshalb wird nicht die Spitze
des Metrik-Gitters gewaehlt, sondern die Mitte des Plateaus:

1. Metrik-Gitter G (Form = Gitterform des Templates, d Achsen, C-Order wie
   engine.param_grid) je Achse nacheinander mit dem 3-Nachbarn-Mittel glaetten
   (Rand: Edge-Padding) -> smooth_grid.
2. Wahl = argmax des geglaetteten Gitters (Gleichstand -> erster Index in C-Order).
3. Plateau-Check: Anteil der Zellen mit PF > 1 >= sweep_cfg.min_frac_pf_gt_1 UND
   Plateau-Quote (geglaettet an der Wahl - Basis) / (rohe Spitze - Basis)
   >= sweep_cfg.min_plateau_ratio. Basis = 1.0 fuer das Ziel "pf", 0.0 fuer "sharpe".
   Sonst "einzelne glueckliche Spitze" -> ablehnen.

sweep_matrix ist eine reine Funktion der Returns-Matrix (keine Zufallszahlen, keine
versteckten Abhaengigkeiten) und wird spaeter von Gate 1/2/3 identisch genutzt, fuer
echte Daten wie fuer Permutationen. sweep() rechnet die Positionen auf der VOLLEN
Bars-Serie (kausal, Warm-up -> Position 0) und schneidet danach den Bewertungszeitraum
aus R heraus.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import engine, metrics
from .config import OBJECTIVES, EngineConfig, SweepConfig
from .net import DataError

__all__ = [
    "smooth_grid",
    "plateau_choice",
    "SweepResult",
    "sweep_matrix",
    "sweep",
    "format_sweep",
    "objective_base",
]


# ---------------------------------------------------------------------------
# Glaettung
# ---------------------------------------------------------------------------
def smooth_grid(G: Any) -> np.ndarray:
    """Separable 3-Nachbarn-Glaettung eines Metrik-Gitters (SPEC §5).

    Je Achse nacheinander (Achse 0, 1, ...): s[i] = (x[i-1] + x[i] + x[i+1]) / 3 mit
    Edge-Padding (x[-1] := x[0], x[len] := x[len-1]); eine Achse der Laenge 1 bleibt
    unveraendert. Gerechnet wird exakt in dieser Reihenfolge (links + Mitte + rechts,
    dann / 3), vektorisiert und deterministisch. Rueckgabe: neues float64-Array gleicher
    Form (die Eingabe wird nie veraendert). Ein 0-dimensionales Gitter (keine Achsen)
    kommt unveraendert zurueck.
    NaN/inf in G, leeres Gitter oder nicht numerische Werte -> ValueError.
    """
    try:
        x = np.array(G, dtype=np.float64)  # Kopie
    except (TypeError, ValueError) as exc:
        raise ValueError("smooth_grid: numerisches Gitter erwartet (%s)" % exc) from None
    if x.size == 0:
        raise ValueError("smooth_grid: leeres Gitter")
    finite = np.isfinite(x)
    if not finite.all():
        raise ValueError(
            "smooth_grid: Gitter enthaelt %d NaN/inf-Werte - Metriken muessen endlich sein"
            % int(x.size - np.count_nonzero(finite))
        )
    for ax in range(x.ndim):
        n = x.shape[ax]
        if n == 1:
            continue
        i = np.arange(n)
        left = np.take(x, np.maximum(i - 1, 0), axis=ax)
        right = np.take(x, np.minimum(i + 1, n - 1), axis=ax)
        x = (left + x + right) / 3.0
    return x


# ---------------------------------------------------------------------------
# Plateau-Wahl
# ---------------------------------------------------------------------------
def objective_base(objective: str) -> float:
    """Nulllinie des Optimierungsziels: 1.0 fuer "pf" (PF 1), 0.0 fuer "sharpe"."""
    if not isinstance(objective, str) or objective not in OBJECTIVES:
        raise ValueError(
            "Optimierungsziel muss %s sein, nicht %r" % (" oder ".join(OBJECTIVES), objective)
        )
    return 1.0 if objective == "pf" else 0.0


def _fmt_pair(a: float, b: float, fmt: str, max_extra: int = 4) -> Tuple[str, str]:
    """Formatiert zwei Zahlen; sind sie verschieden, sehen nach dem Runden aber gleich aus,
    werden Nachkommastellen ergaenzt (z. B. 49.6 % < 50 % statt 50 % < 50 %)."""
    digits = int(fmt)
    for extra in range(max_extra + 1):
        f = "%%.%df" % (digits + extra)
        sa, sb = f % a, f % b
        if sa != sb or a == b:
            return sa, sb
    return sa, sb


def plateau_choice(
    metric_grid: Any,
    pf_grid: Any,
    objective: str,
    cfg_sweep: SweepConfig,
) -> Dict[str, Any]:
    """Plateau-Mitte statt Spitze waehlen und den Plateau-Check rechnen (SPEC §5).

    metric_grid: Werte des Optimierungsziels in Gitterform; pf_grid: Profit Factor in
    derselben Form (der Anteil PF > 1 zaehlt immer auf dem PF-Gitter, unabhaengig vom
    Ziel). objective: "pf" oder "sharpe" (bestimmt die Basis b = 1.0 bzw. 0.0).

    - smoothed = smooth_grid(metric_grid); idx = np.argmax(smoothed) (flach, C-Order,
      Gleichstand -> erster Index), cell = Gitterzelle als Tupel.
    - peak = max(metric_grid) (rohe Spitze), smoothed_at = smoothed[cell],
      value_at = metric_grid[cell].
    - ratio = (smoothed_at - b) / (peak - b) falls peak > b, sonst None.
    - frac_pf_gt_1 = Anteil der Zellen mit pf_grid > 1.
    - ok = frac >= cfg.min_frac_pf_gt_1 und ratio nicht None und ratio >= cfg.min_plateau_ratio.
    - reasons: ASCII-Texte zu jedem verletzten Kriterium (leer, wenn ok).

    Rueckgabe dict: idx, cell, smoothed, peak, smoothed_at, value_at, ratio, frac_pf_gt_1,
    ok, reasons, base. Formfehler oder NaN -> ValueError.
    """
    base = objective_base(objective)
    try:
        mg = np.array(metric_grid, dtype=np.float64)
        pg = np.array(pf_grid, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("plateau_choice: numerische Gitter erwartet (%s)" % exc) from None
    if mg.shape != pg.shape:
        raise ValueError(
            "plateau_choice: metric_grid %s und pf_grid %s haben verschiedene Formen"
            % (mg.shape, pg.shape)
        )
    smoothed = smooth_grid(mg)  # prueft leer/NaN fuer metric_grid
    if not np.isfinite(pg).all():
        raise ValueError("plateau_choice: pf_grid enthaelt NaN/inf")
    min_frac = float(cfg_sweep.min_frac_pf_gt_1)
    min_ratio = float(cfg_sweep.min_plateau_ratio)

    idx = int(np.argmax(smoothed))
    cell = tuple(int(c) for c in np.unravel_index(idx, mg.shape))
    peak = float(np.max(mg))
    smoothed_at = float(smoothed[cell])
    value_at = float(mg[cell])
    ratio: Optional[float]
    if peak > base:
        ratio = float((smoothed_at - base) / (peak - base))
    else:
        ratio = None
    frac = float(np.count_nonzero(pg > 1.0)) / float(pg.size)

    reasons: List[str] = []
    if ratio is None:
        sp, sb = _fmt_pair(peak, base, "2")
        reasons.append("kein positiver Wert im Gitter (Spitze %s <= Basis %s)" % (sp, sb))
    elif ratio < min_ratio:
        sr, sm = _fmt_pair(ratio, min_ratio, "2")
        reasons.append("einzelne glueckliche Spitze (Plateau-Quote %s < %s)" % (sr, sm))
    if frac < min_frac:
        sf, sm = _fmt_pair(100.0 * frac, 100.0 * min_frac, "0")
        reasons.append("zu wenige profitable Zellen (%s %% < %s %% mit PF > 1)" % (sf, sm))
    ok = bool(frac >= min_frac and ratio is not None and ratio >= min_ratio)
    return {
        "idx": idx,
        "cell": cell,
        "smoothed": smoothed,
        "peak": peak,
        "smoothed_at": smoothed_at,
        "value_at": value_at,
        "ratio": ratio,
        "frac_pf_gt_1": frac,
        "ok": ok,
        "reasons": reasons,
        "base": base,
    }


# ---------------------------------------------------------------------------
# Ergebnis und Sweep
# ---------------------------------------------------------------------------
@dataclass
class SweepResult:
    """Ergebnis eines Sweeps ueber ein rechteckiges Parametergitter.

    grid: Liste der Param-Dicts (C-Order, grid[k] gehoert zu np.unravel_index(k, shape));
    metric: Ziel je Kombination (K,); metric_grid / pf_grid / smoothed: Gitterform.
    chosen_idx / chosen_params: Plateau-Mitte (argmax des geglaetteten Gitters);
    value_at: roher Zielwert dort, smoothed_at: geglaetteter Wert dort, peak: rohe Spitze.
    ratio: Plateau-Quote oder None (Spitze <= Basis); plateau_ok + reasons: Plateau-Check.
    n_bars: Anzahl Bars im Bewertungszeitraum, start/end: Zeitraum [start, end) in der
    vollen Bars-Serie.
    """

    template: str
    objective: str
    grid: List[Dict[str, Any]]
    shape: Tuple[int, ...]
    metric: np.ndarray
    metric_grid: np.ndarray
    pf_grid: np.ndarray
    smoothed: np.ndarray
    chosen_idx: int
    chosen_params: Dict[str, Any]
    value_at: float
    smoothed_at: float
    peak: float
    ratio: Optional[float]
    frac_pf_gt_1: float
    plateau_ok: bool
    reasons: List[str] = field(default_factory=list)
    n_bars: int = 0
    start: int = 0
    end: int = 0

    @property
    def chosen_cell(self) -> Tuple[int, ...]:
        """Gitterzelle der Wahl als Tupel."""
        return tuple(int(c) for c in np.unravel_index(self.chosen_idx, self.shape))

    @property
    def at_border(self) -> bool:
        """True, wenn die Wahl auf dem Rand einer Achse (Laenge > 1) liegt.

        Dann kann das eigentliche Plateau ausserhalb des Gitters liegen (Edge-Padding
        gibt Randzellen mehr Eigengewicht) - Hinweis fuer den Menschen, kein Ablehnungsgrund.
        """
        cell = self.chosen_cell
        return any(n > 1 and c in (0, n - 1) for c, n in zip(cell, self.shape))

    @property
    def peak_idx(self) -> int:
        """Flacher Index der rohen Spitze (Gleichstand -> erster Index)."""
        return int(np.argmax(self.metric_grid))

    @property
    def base(self) -> float:
        """Basis (Nulllinie) des Ziels: 1.0 fuer pf, 0.0 fuer sharpe."""
        return objective_base(self.objective)


def _check_shape(shape: Any) -> Tuple[int, ...]:
    try:
        shp = tuple(shape)
    except TypeError:
        raise ValueError("sweep: shape muss ein Tupel von Achsenlaengen sein, nicht %r" % (shape,)) from None
    out = []
    for s in shp:
        if isinstance(s, (bool, np.bool_)) or not isinstance(s, (int, np.integer)) or int(s) < 1:
            raise ValueError("sweep: ungueltige Gitterform %r (Achsenlaengen ganzzahlig >= 1)" % (shp,))
        out.append(int(s))
    return tuple(out)


def _axis_values(grid: Sequence[Mapping[str, Any]], shape: Tuple[int, ...]) -> Tuple[List[str], List[List[Any]]]:
    """Achsennamen und -werte aus einem C-Order-Gitter; prueft, dass grid wirklich das
    kartesische Produkt in C-Order ist (wie engine.param_grid). Fehler -> ValueError."""
    k_total = len(grid)
    if k_total != int(np.prod(shape, dtype=np.int64)):
        raise ValueError(
            "sweep: Gitter hat %d Kombinationen, Form %r verlangt %d"
            % (k_total, shape, int(np.prod(shape, dtype=np.int64)))
        )
    for i, p in enumerate(grid):
        if not isinstance(p, Mapping):
            raise ValueError("sweep: grid[%d] ist kein dict (%s)" % (i, type(p).__name__))
    names = list(grid[0].keys())
    if len(names) != len(shape):
        raise ValueError(
            "sweep: grid hat %d Parameter %r, Form %r hat %d Achsen"
            % (len(names), names, shape, len(shape))
        )
    strides = [int(np.prod(shape[j + 1:], dtype=np.int64)) for j in range(len(shape))]
    values = [[grid[i * strides[j]][names[j]] for i in range(shape[j])] for j in range(len(shape))]
    for k, p in enumerate(grid):
        cell = np.unravel_index(k, shape) if shape else ()
        if set(p.keys()) != set(names):
            raise ValueError("sweep: grid[%d] hat andere Parameter %r als grid[0] %r" % (k, list(p), names))
        for j, name in enumerate(names):
            if p[name] != values[j][int(cell[j])]:
                raise ValueError(
                    "sweep: grid ist nicht das C-Order-Gitter zur Form %r (grid[%d][%r] = %r, "
                    "erwartet %r) - grid und shape aus engine.param_grid verwenden"
                    % (shape, k, name, p[name], values[j][int(cell[j])])
                )
    return names, values


def sweep_matrix(
    R: Any,
    grid: Sequence[Mapping[str, Any]],
    shape: Any,
    objective: str,
    bars_per_year: float,
    engine_cfg: EngineConfig,
    sweep_cfg: SweepConfig,
    template_name: str = "",
    *,
    start: int = 0,
    end: Optional[int] = None,
) -> SweepResult:
    """Sweep auf einer fertigen Returns-Matrix - zentrale, reine Funktion fuer alle Gates.

    R (K, m): Netto-Per-Bar-Returns, BEREITS auf den Bewertungszeitraum geschnitten
    (Zeile k gehoert zu grid[k]). grid/shape: wie engine.param_grid (C-Order; wird
    geprueft). metric = metrics.metric_vector(R, objective, bars_per_year,
    engine_cfg.pf_cap), pf = metrics.profit_factor(R, engine_cfg.pf_cap), beide auf
    shape umgeformt, dann plateau_choice. Keine Zufallszahlen, keine versteckten
    Abhaengigkeiten: gleiche Eingaben -> bitgleiches Ergebnis (echte Daten wie
    Permutationen). start/end (optional, nur Buchhaltung): Lage des Zeitraums in der
    vollen Serie; end=None -> start + m.
    Weniger als 2 Bars (m < 2) -> net.DataError; Form-/Wertfehler -> ValueError.
    """
    shp = _check_shape(shape)
    if isinstance(grid, Mapping):
        raise ValueError("sweep_matrix: grid muss eine Liste von Param-Dicts sein, nicht ein dict")
    grid_l = [dict(p) if isinstance(p, Mapping) else p for p in grid]
    _axis_values(grid_l, shp)
    try:
        Ra = np.asarray(R, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("sweep_matrix: R muss numerisch sein (%s)" % exc) from None
    if Ra.ndim != 2:
        raise ValueError("sweep_matrix: R muss 2D (K, m) sein, nicht %dD" % Ra.ndim)
    k_total, m = Ra.shape
    if k_total != len(grid_l):
        raise ValueError("sweep_matrix: R hat %d Zeilen, grid %d Kombinationen" % (k_total, len(grid_l)))
    if m < 2:
        raise DataError("Sweep: zu wenige Bars im Bewertungszeitraum: %d (mindestens 2 noetig)" % m)
    if isinstance(start, (bool, np.bool_)) or not isinstance(start, (int, np.integer)) or start < 0:
        raise ValueError("sweep_matrix: start muss eine ganze Zahl >= 0 sein, nicht %r" % (start,))
    start = int(start)
    if end is None:
        end = start + m
    elif isinstance(end, (bool, np.bool_)) or not isinstance(end, (int, np.integer)) or int(end) - start != m:
        raise ValueError(
            "sweep_matrix: end=%r passt nicht zu start=%d und %d Bars in R" % (end, start, m)
        )
    end = int(end)
    objective_base(objective)  # prueft das Ziel

    metric = metrics.metric_vector(Ra, objective, bars_per_year, engine_cfg.pf_cap)
    pf = metrics.profit_factor(Ra, engine_cfg.pf_cap)
    metric_grid = metric.reshape(shp)
    pf_grid = np.asarray(pf, dtype=np.float64).reshape(shp)
    pc = plateau_choice(metric_grid, pf_grid, objective, sweep_cfg)
    return SweepResult(
        template=str(template_name),
        objective=objective,
        grid=grid_l,
        shape=shp,
        metric=metric,
        metric_grid=metric_grid,
        pf_grid=pf_grid,
        smoothed=pc["smoothed"],
        chosen_idx=pc["idx"],
        chosen_params=dict(grid_l[pc["idx"]]),
        value_at=pc["value_at"],
        smoothed_at=pc["smoothed_at"],
        peak=pc["peak"],
        ratio=pc["ratio"],
        frac_pf_gt_1=pc["frac_pf_gt_1"],
        plateau_ok=pc["ok"],
        reasons=list(pc["reasons"]),
        n_bars=int(m),
        start=start,
        end=end,
    )


def _resolve_template(template: Any) -> Any:
    """Template-Objekt oder Name -> Template-Objekt (Name ueber strategies.get, lazy)."""
    if isinstance(template, str):
        from . import strategies  # lazy: das Paket importiert selbst engine/indicators

        return strategies.get(template)
    for attr in ("name", "grid", "position_fn"):
        if not hasattr(template, attr):
            raise ValueError(
                "sweep: Template-Objekt oder Template-Name erwartet (Attribut %r fehlt bei %s)"
                % (attr, type(template).__name__)
            )
    return template


def sweep(
    bars: Any,
    template: Any,
    engine_cfg: EngineConfig,
    sweep_cfg: SweepConfig,
    objective: Optional[str] = None,
    start: int = 0,
    end: Optional[int] = None,
) -> SweepResult:
    """Sweep eines Templates ueber sein volles Gitter (template.grid()) auf einem Zeitraum.

    template: Template-Objekt (.name, .grid(), .position_fn) oder Name aus der Registry.
    objective None -> engine_cfg.objective. Die Positionen werden auf der VOLLEN
    Bars-Serie berechnet (kausal; der Warm-up liegt so vor dem Zeitraum, falls Daten
    davor existieren), R = engine.returns_matrix(...), danach R[:, start:end] ->
    sweep_matrix. Zeitraum: 0 <= start, end None = Ende der Serie, start <= end <= len(bars).
    start/end nicht ganzzahlig, negativ oder end < start -> ValueError; end > len(bars)
    oder weniger als 2 Bars im Zeitraum -> net.DataError.
    """
    tpl = _resolve_template(template)
    obj = engine_cfg.objective if objective is None else objective
    objective_base(obj)
    n = len(bars)
    if isinstance(start, (bool, np.bool_)) or not isinstance(start, (int, np.integer)) or start < 0:
        raise ValueError("sweep: start muss eine ganze Zahl >= 0 sein, nicht %r" % (start,))
    start = int(start)
    if end is None:
        end = n
    elif isinstance(end, (bool, np.bool_)) or not isinstance(end, (int, np.integer)):
        raise ValueError("sweep: end muss eine ganze Zahl oder None sein, nicht %r" % (end,))
    end = int(end)
    if end < start:
        raise ValueError("sweep: end (%d) liegt vor start (%d)" % (end, start))
    if end > n:
        raise DataError(
            "Sweep: Zeitraum [%d, %d) reicht ueber die Daten hinaus (nur %d Bars vorhanden)"
            % (start, end, n)
        )
    if end - start < 2:
        raise DataError(
            "Sweep: zu wenige Bars im Zeitraum [%d, %d): %d (mindestens 2 noetig)"
            % (start, end, end - start)
        )
    grid, shape = tpl.grid()
    R = engine.returns_matrix(bars, tpl.position_fn, grid, engine_cfg)
    return sweep_matrix(
        R[:, start:end],
        grid,
        shape,
        obj,
        bars.bars_per_year,
        engine_cfg,
        sweep_cfg,
        template_name=tpl.name,
        start=start,
        end=end,
    )


# ---------------------------------------------------------------------------
# Ausgabe
# ---------------------------------------------------------------------------
def _fmt_param(v: Any) -> str:
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return "%g" % float(v)
    return str(v)


def _fmt_params(p: Mapping[str, Any]) -> str:
    return " ".join("%s=%s" % (k, _fmt_param(v)) for k, v in p.items()) if p else "(keine Parameter)"


def _cell_text(value: float, chosen: bool, peak: bool) -> str:
    """Zelle mit Markierungen: [x] = Wahl, x* = Spitze; Breite stets len(Zahl) + 3."""
    s = "%.3f" % value
    left, right = ("[", "]") if chosen else (" ", " ")
    return left + s + right + ("*" if peak else " ")


def format_sweep(res: SweepResult) -> str:
    """Sweep-Ergebnis als ASCII-Text: Kopf, Metrik-Gitter, Wahl, Plateau-Check, Urteil.

    Tabelle: 1 Achse -> eine Zeile (Kopf = Achsenwerte); 2 Achsen -> Matrix (Zeilen =
    Achse 0, Spalten = Achse 1); sonst flache Liste in C-Order. Markierungen:
    [x] = gewaehlte Zelle (Plateau-Mitte), * = rohe Spitze.
    """
    shape = tuple(res.shape)
    names, values = _axis_values(res.grid, shape)
    mg = np.asarray(res.metric_grid, dtype=np.float64)
    chosen = res.chosen_cell
    peak_cell = tuple(int(c) for c in np.unravel_index(res.peak_idx, shape))
    obj = res.objective
    lines: List[str] = []
    dims = " x ".join(str(s) for s in shape) if shape else "1"
    lines.append(
        "Sweep %s | Ziel %s | Bars %d (Bereich %d..%d) | Gitter %s = %d %s"
        % (res.template or "?", obj, res.n_bars, res.start, res.end, dims, len(res.grid),
           "Kombination" if len(res.grid) == 1 else "Kombinationen")
    )
    lines.append("Metrik-Gitter (%s), [x] = Wahl (Plateau-Mitte), * = rohe Spitze:" % obj)

    def cell(c: Tuple[int, ...]) -> str:
        return _cell_text(float(mg[c]), c == chosen, c == peak_cell)

    if len(shape) == 1:
        labels = [_fmt_param(v) for v in values[0]]
        cells = [cell((i,)) for i in range(shape[0])]
        w = max(max(len(s) for s in cells), max(len(s) for s in labels))
        head_w = max(len(names[0]), len(obj))
        lines.append("  " + names[0].ljust(head_w) + " " + " ".join(s.rjust(w - 2) + "  " for s in labels))
        lines.append("  " + obj.ljust(head_w) + " " + " ".join(s.rjust(w) for s in cells))
    elif len(shape) == 2:
        row_labels = [_fmt_param(v) for v in values[0]]
        col_labels = [_fmt_param(v) for v in values[1]]
        cells = [[cell((i, j)) for j in range(shape[1])] for i in range(shape[0])]
        corner = "%s \\ %s" % (names[0], names[1])
        lw = max(len(corner), max(len(s) for s in row_labels))
        w = max(max(len(s) for row in cells for s in row), max(len(s) for s in col_labels))
        lines.append("  " + corner.ljust(lw) + " " + " ".join(s.rjust(w - 2) + "  " for s in col_labels))
        for i in range(shape[0]):
            lines.append("  " + row_labels[i].ljust(lw) + " " + " ".join(s.rjust(w) for s in cells[i]))
    else:
        labels = [_fmt_params(p) for p in res.grid]
        lw = max(len(s) for s in labels)
        for k, p in enumerate(res.grid):
            c = tuple(int(x) for x in np.unravel_index(k, shape)) if shape else ()
            lines.append("  " + labels[k].ljust(lw) + "  " + cell(c))

    lines.append(
        "Wahl (Plateau-Mitte): %s | Wert %.3f | geglaettet %.3f"
        % (_fmt_params(res.chosen_params), res.value_at, res.smoothed_at)
    )
    lines.append("Rohe Spitze: %.3f bei %s" % (res.peak, _fmt_params(res.grid[res.peak_idx])))
    if res.ratio is None:
        lines.append("Plateau-Quote: n/a (Spitze <= Basis %.2f)" % res.base)
    else:
        lines.append(
            "Plateau-Quote: %.2f = (geglaettet - %g) / (Spitze - %g)" % (res.ratio, res.base, res.base)
        )
    lines.append("Anteil Zellen mit PF > 1: %.1f %%" % (100.0 * res.frac_pf_gt_1))
    if res.at_border:
        lines.append("Hinweis: Wahl am Gitterrand - das Plateau kann ausserhalb des Gitters liegen.")
    if res.plateau_ok:
        lines.append("Urteil: Plateau ok")
    else:
        lines.append("Urteil: ABGELEHNT")
        for r in res.reasons:
            lines.append("  - " + r)
    text = "\n".join(line.rstrip() for line in lines)
    return text.encode("ascii", "replace").decode("ascii")
