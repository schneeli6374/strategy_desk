"""dashboard.html aus den JSON-Dicts von results.jsonl (Schema v1).

Reines HTML + inline CSS + inline SVG: kein JavaScript, keine externen Ressourcen.
render_dashboard arbeitet ausschliesslich auf Dicts (run-Zeile + idea-Zeilen), damit das
Dashboard jederzeit ohne Rechnen aus einer vorhandenen results.jsonl neu erzeugt werden kann.
Deterministisch: gleiche Eingabe -> byte-identische Ausgabe (keine aktuelle Uhrzeit).
"""

from __future__ import annotations

import html
import itertools
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = ["render_dashboard", "write_dashboard", "CONTRACT_CAN", "CONTRACT_CANNOT"]

N_GATES = 4
HIST_BINS = 24
FOLD_ROWS_MAX = 12  # mehr Folds -> erste und letzte FOLD_ROWS_MAX // 2 zeigen

# SPEC §12 woertlich (Ehrlicher Vertrag), als Listen.
CONTRACT_CAN = [
    "nächtlich Ideen testen",
    "realistische Backtests mit Kosten",
    "Parameter-Sweeps planen",
    "Zufallstreffer per Permutation entlarven",
    "jedes Urteil erklären",
    "Strategien bis ins Paper-Trading führen",
]
CONTRACT_CANNOT = [
    "Profit garantieren",
    "aus einer schwachen Idee einen Edge machen",
    "benutzte Out-of-sample-Daten wieder „frisch“ machen",
    "Ticker außerhalb der Registry testen",
    "Entscheidungen über Echtgeld und Risikohöhe ersetzen.",
]
CONTRACT_NOTE = "Funding/Slippage sind Näherungen. Kein Finanzrat."

GATE_DEFAULT_NAMES = {
    1: "In-sample excellence",
    2: "Permutationstest",
    3: "Walk-forward",
    4: "WF-Permutation",
}
GATE_EXPLAIN = {
    1: "Ist die Strategie auf den Entwicklungsdaten gut, und liegt die Parameter-Wahl auf "
       "einem stabilen Plateau statt auf einer einzelnen Spitze?",
    2: "Schneidet die Strategie auf den echten Entwicklungsdaten besser ab als auf "
       "zufällig durchmischten Kursen? (kleiner p-Wert = kaum Zufall)",
    3: "Hält die Strategie auf Daten, die beim Optimieren nie gesehen wurden "
       "(Walk-forward, Out-of-sample)?",
    4: "Ist das Walk-forward-Ergebnis besser als auf zufällig durchmischten Kursen?",
}

# Kennzahlen je Gate: (Schluessel, Beschriftung, Format)
GATE_METRICS = {
    1: [("pf", "Profit-Faktor", "num"), ("sharpe", "Sharpe", "num"),
        ("n_trades", "Trades", "num"), ("total_return", "Gesamtrendite", "pct"),
        ("max_drawdown", "Max. Drawdown", "pct_abs"), ("value_at", "Zielwert der Wahl", "num"),
        ("plateau_ratio", "Plateau-Quote", "num"), ("frac_pf_gt_1", "Anteil Zellen mit PF > 1", "pct_abs")],
    2: [("real", "Echter Wert", "num"), ("perm_mean", "Mittel der Permutationen", "num"),
        ("perm_std", "Streuung der Permutationen", "num"), ("perm_max", "Bester Permutationswert", "num"),
        ("hits", "Permutationen ≥ echter Wert", "num")],
    3: [("pf", "WF-Profit-Faktor", "num"), ("sharpe", "WF-Sharpe", "num"),
        ("total_return", "WF-Gesamtrendite", "pct"), ("max_drawdown", "Max. Drawdown", "pct_abs"),
        ("n_trades", "Trades", "num"), ("profitable_folds_frac", "Anteil profitabler Folds", "pct_abs"),
        ("n_folds", "Folds", "num"), ("oos_days", "OOS-Tage", "num"), ("value", "WF-Zielwert", "num")],
    4: [("real", "Echter WF-Wert", "num"), ("perm_mean", "Mittel der Permutationen", "num"),
        ("perm_std", "Streuung der Permutationen", "num"), ("perm_max", "Bester Permutationswert", "num"),
        ("hits", "Permutationen ≥ echter Wert", "num")],
}

SETTINGS_SHORT = [("objective", "Zielgröße"), ("train_days", "Trainingstage"),
                  ("perm2", "Permutationen Gate 2"), ("perm4", "Permutationen Gate 4"),
                  ("workers", "Prozesse")]


# ---------------------------------------------------------------------------
# Formatierung
# ---------------------------------------------------------------------------

def _e(x: Any) -> str:
    return html.escape("" if x is None else str(x), quote=True)


def _finite(v: Any) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _num(v: Any) -> str:
    """Zahl kompakt; fehlend/nicht endlich -> n/a (nie 0 einsetzen)."""
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "ja" if v else "nein"
    if isinstance(v, int):
        return str(v)
    f = _finite(v)
    if f is None:
        return "n/a" if not isinstance(v, str) else v
    if f == 0.0:
        return "0"
    a = abs(f)
    if a >= 1e6 or a < 1e-3:
        return "%.3e" % f
    if a >= 1000:
        return "%.0f" % f
    if float(f).is_integer() and a < 1000:
        return "%d" % int(f)
    return "%.4g" % f if a < 1 else ("%.3f" % f).rstrip("0").rstrip(".")


def _pct(v: Any, signed: bool = True) -> str:
    f = _finite(v)
    if f is None:
        return "n/a"
    return ("%+.2f %%" if signed else "%.2f %%") % (100.0 * f)


def _fmt(v: Any, kind: str) -> str:
    if kind == "pct":
        return _pct(v)
    if kind == "pct_abs":
        return _pct(v, signed=False)
    return _num(v)


def _format_p(p: float, alpha: Optional[float]) -> str:
    # wie metrics.format_p: nie ueber die alpha-Grenze runden
    if alpha is None or p == alpha:
        return "%.4f" % p
    for digits in range(4, 11):
        sp, sa = "%.*f" % (digits, p), "%.*f" % (digits, alpha)
        if sp != sa:
            return sp
    return repr(p)


def _p_text(g: Dict[str, Any]) -> Optional[str]:
    p = _finite(g.get("p_value"))
    if p is None:
        return None
    alpha = _finite(g.get("alpha"))
    if alpha is None:
        alpha = _finite((g.get("metrics") or {}).get("alpha"))
    s = "p = %s" % _format_p(p, alpha)
    if alpha is not None:
        s += " (Grenze alpha = %s: %s)" % (_num(alpha), "unter der Grenze" if p < alpha else "nicht unter der Grenze")
    return s


def _ts(s: Any) -> str:
    """ISO-Zeit -> 'YYYY-MM-DD HH:MM UTC' (Text bleibt, wenn nicht lesbar)."""
    if s is None or s == "":
        return "n/a"
    dt = _parse_time(s)
    if dt is None:
        return str(s)
    if dt.hour == 0 and dt.minute == 0 and dt.second == 0:
        return dt.strftime("%Y-%m-%d")
    return dt.strftime("%Y-%m-%d %H:%M") + " UTC"


def _parse_time(s: Any) -> Optional[datetime]:
    if not isinstance(s, str) or not s:
        return None
    t = s.strip().replace(" ", "T")
    if t.endswith("Z"):
        t = t[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(t)
    except ValueError:
        try:
            dt = datetime.strptime(s.strip()[:15], "%Y%m%dT%H%M%S")
        except ValueError:
            return None
    if dt.tzinfo is not None:
        dt = dt.replace(tzinfo=None) - (dt.utcoffset() or timedelta(0))
    return dt


OBJ_LABELS = {"pf": "Profit-Faktor (pf)", "sharpe": "Sharpe-Quote (sharpe)"}


def _obj(o: Any) -> str:
    """Zielgroesse verstaendlich: pf -> Profit-Faktor (pf)."""
    if o is None or o == "":
        return ""
    return OBJ_LABELS.get(str(o), str(o))


def _params(p: Any) -> str:
    if not isinstance(p, dict) or not p:
        return "keine"
    return ", ".join("%s = %s" % (k, _num(p[k])) for k in sorted(p))


def _list(x: Any) -> List[Any]:
    return list(x) if isinstance(x, (list, tuple)) else []


# ---------------------------------------------------------------------------
# Urteil / Status
# ---------------------------------------------------------------------------

def _status(idea: Dict[str, Any]) -> Tuple[str, str]:
    """(css-Klasse, kurzer Status) fuer die Ampel."""
    verdict = str(idea.get("verdict") or "")
    if idea.get("passed_all") is True:
        return "ok", "überlebt"
    if verdict == "insufficient_data":
        return "warn", "zu wenig Daten"
    if verdict.startswith("fehler"):
        return "warn", "Fehler"
    if verdict.startswith("abgelehnt"):
        return "bad", "abgelehnt"
    return "na", verdict or "unbekannt"


def _gate_map(idea: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for g in _list(idea.get("gates")):
        if isinstance(g, dict):
            try:
                n = int(g.get("gate"))
            except (TypeError, ValueError):
                continue
            out.setdefault(n, g)
    return out


# ---------------------------------------------------------------------------
# SVG-Hilfen
# ---------------------------------------------------------------------------

def _c(x: float) -> str:
    """Koordinate deterministisch mit 2 Nachkommastellen."""
    s = "%.2f" % x
    s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _nice_ticks(lo: float, hi: float, n: int = 5) -> List[float]:
    if not (hi > lo):
        return [lo]
    raw = (hi - lo) / max(n - 1, 1)
    mag = 10.0 ** math.floor(math.log10(raw))
    step = mag
    for m in (1.0, 2.0, 2.5, 5.0, 10.0):
        if m * mag >= raw:
            step = m * mag
            break
    start = math.ceil(lo / step - 1e-9) * step
    ticks = []
    v = start
    while v <= hi + step * 1e-9 and len(ticks) < 20:
        ticks.append(0.0 if abs(v) < step * 1e-9 else v)
        v = start + step * len(ticks)
    return ticks


def _histogram_svg(values: Sequence[float], real: Optional[float], label: str, mobile: bool = False) -> str:
    vals = [v for v in (_finite(x) for x in values) if v is not None]
    if not vals:
        return ""
    pool = vals + ([real] if real is not None else [])
    lo, hi = min(pool), max(pool)
    if hi == lo:
        pad = abs(lo) * 0.05 or 0.5
        lo, hi = lo - pad, hi + pad
    width = (hi - lo) / HIST_BINS
    counts = [0] * HIST_BINS
    for v in vals:
        i = int((v - lo) / width)
        counts[min(max(i, 0), HIST_BINS - 1)] += 1
    cmax = max(counts)
    W, H, L, R, T, B = (380.0, 250.0, 44.0, 12.0, 34.0, 50.0) if mobile else (640.0, 270.0, 52.0, 18.0, 34.0, 50.0)
    pw, ph = W - L - R, H - T - B

    def X(v: float) -> float:
        return L + (v - lo) / (hi - lo) * pw

    def Y(c: float) -> float:
        return T + ph - c / cmax * ph

    out = ['<svg class="chart %s" viewBox="0 0 %d %d" role="img" aria-label="%s">'
           % ("mob" if mobile else "desk", W, H, _e("Histogramm: " + label))]
    # y-Achse (Anzahl)
    yt = sorted(set(int(round(t)) for t in _nice_ticks(0.0, float(cmax), 4) if t >= 0))
    for t in yt:
        y = Y(t)
        out.append('<line class="grid" x1="%s" y1="%s" x2="%s" y2="%s"/>' % (_c(L), _c(y), _c(W - R), _c(y)))
        out.append('<text class="tick" x="%s" y="%s" text-anchor="end">%d</text>' % (_c(L - 6), _c(y + 4), t))
    bw = pw / HIST_BINS
    for i, cnt in enumerate(counts):
        if cnt == 0:
            continue
        x = L + i * bw
        y = Y(cnt)
        out.append('<rect class="bar" x="%s" y="%s" width="%s" height="%s"><title>%s bis %s: %d</title></rect>'
                   % (_c(x + 0.5), _c(y), _c(max(bw - 1.0, 0.5)), _c(T + ph - y),
                      _e(_num(lo + i * width)), _e(_num(lo + (i + 1) * width)), cnt))
    # x-Achse
    out.append('<line class="axis" x1="%s" y1="%s" x2="%s" y2="%s"/>' % (_c(L), _c(T + ph), _c(W - R), _c(T + ph)))
    out.append('<line class="axis" x1="%s" y1="%s" x2="%s" y2="%s"/>' % (_c(L), _c(T), _c(L), _c(T + ph)))
    for t in _nice_ticks(lo, hi, 4 if mobile else 6):
        if t < lo - 1e-12 or t > hi + 1e-12:
            continue
        x = X(t)
        out.append('<line class="axis" x1="%s" y1="%s" x2="%s" y2="%s"/>' % (_c(x), _c(T + ph), _c(x), _c(T + ph + 5)))
        out.append('<text class="tick" x="%s" y="%s" text-anchor="middle">%s</text>' % (_c(x), _c(T + ph + 18), _e(_num(t))))
    out.append('<text class="axtitle" x="%s" y="%s" text-anchor="middle">%s</text>'
               % (_c(L + pw / 2), _c(H - 8), _e(label)))
    out.append('<text class="axtitle" x="14" y="%s" text-anchor="middle" transform="rotate(-90 14 %s)">Anzahl</text>'
               % (_c(T + ph / 2), _c(T + ph / 2)))
    if real is not None:
        x = X(real)
        anchor, dx = ("start", 6) if x < L + pw * 0.6 else ("end", -6)
        out.append('<line class="real-line" x1="%s" y1="%s" x2="%s" y2="%s"/>' % (_c(x), _c(T - 6), _c(x), _c(T + ph)))
        out.append('<text class="real-label" x="%s" y="%s" text-anchor="%s">echter Wert %s</text>'
                   % (_c(x + dx), _c(T - 12), anchor, _e(_num(real))))
    out.append("</svg>")
    return "".join(out)


def _equity_svg(eq: Dict[str, Any], folds: Sequence[Dict[str, Any]], mobile: bool = False) -> str:
    times = _list(eq.get("times"))
    vals_raw = _list(eq.get("values"))
    pts: List[Tuple[Optional[datetime], float]] = []
    for i, v in enumerate(vals_raw):
        f = _finite(v)
        if f is None:
            continue
        pts.append((_parse_time(times[i]) if i < len(times) else None, f))
    if len(pts) < 2:
        return ""
    use_time = all(t is not None for t, _ in pts) and pts[-1][0] > pts[0][0]
    if use_time:
        t0 = pts[0][0]
        xs = [(t - t0).total_seconds() for t, _ in pts]  # type: ignore[operator]
    else:
        xs = [float(i) for i in range(len(pts))]
    ys = [v for _, v in pts]
    xlo, xhi = xs[0], xs[-1]
    ylo, yhi = min(ys + [1.0]), max(ys + [1.0])
    pad = (yhi - ylo) * 0.06 or 0.05
    ylo, yhi = ylo - pad, yhi + pad
    W, H, L, R, T, B = (380.0, 250.0, 48.0, 12.0, 16.0, 46.0) if mobile else (640.0, 270.0, 56.0, 18.0, 16.0, 46.0)
    pw, ph = W - L - R, H - T - B

    def X(x: float) -> float:
        return L + (x - xlo) / (xhi - xlo) * pw

    def Y(y: float) -> float:
        return T + ph - (y - ylo) / (yhi - ylo) * ph

    out = ['<svg class="chart %s" viewBox="0 0 %d %d" role="img" aria-label="Walk-forward-Equity-Kurve">'
           % ("mob" if mobile else "desk", W, H)]
    for t in _nice_ticks(ylo, yhi, 5):
        if t < ylo or t > yhi:
            continue
        y = Y(t)
        out.append('<line class="grid" x1="%s" y1="%s" x2="%s" y2="%s"/>' % (_c(L), _c(y), _c(W - R), _c(y)))
        out.append('<text class="tick" x="%s" y="%s" text-anchor="end">%s</text>' % (_c(L - 6), _c(y + 4), _e(_num(t))))
    # Fold-Grenzen (Beginn jedes OOS-Abschnitts ausser dem ersten)
    if use_time:
        for f in list(folds)[1:]:
            ft = _parse_time(f.get("oos_start_time")) if isinstance(f, dict) else None
            if ft is None:
                continue
            x = (ft - t0).total_seconds()
            if xlo < x < xhi:
                out.append('<line class="fold" x1="%s" y1="%s" x2="%s" y2="%s"/>' % (_c(X(x)), _c(T), _c(X(x)), _c(T + ph)))
    if ylo < 1.0 < yhi:
        out.append('<line class="base" x1="%s" y1="%s" x2="%s" y2="%s"/>' % (_c(L), _c(Y(1.0)), _c(W - R), _c(Y(1.0))))
    out.append('<polyline class="eq" points="%s"/>' % " ".join("%s,%s" % (_c(X(x)), _c(Y(y))) for x, y in zip(xs, ys)))
    out.append('<line class="axis" x1="%s" y1="%s" x2="%s" y2="%s"/>' % (_c(L), _c(T + ph), _c(W - R), _c(T + ph)))
    out.append('<line class="axis" x1="%s" y1="%s" x2="%s" y2="%s"/>' % (_c(L), _c(T), _c(L), _c(T + ph)))
    nt = 3 if mobile else 5
    for j in range(nt):
        x = xlo + (xhi - xlo) * j / (nt - 1)
        if use_time:
            lab = (t0 + timedelta(seconds=x)).strftime("%Y-%m-%d")
        else:
            lab = "%d" % int(round(x))
        anchor = "start" if j == 0 else ("end" if j == nt - 1 else "middle")
        out.append('<line class="axis" x1="%s" y1="%s" x2="%s" y2="%s"/>' % (_c(X(x)), _c(T + ph), _c(X(x)), _c(T + ph + 5)))
        out.append('<text class="tick" x="%s" y="%s" text-anchor="%s">%s</text>'
                   % (_c(X(x)), _c(T + ph + 18), anchor, _e(lab)))
    out.append('<text class="axtitle" x="%s" y="%s" text-anchor="middle">%s</text>'
               % (_c(L + pw / 2), _c(H - 6), "Datum (Out-of-sample)" if use_time else "Messpunkt"))
    out.append('<text class="axtitle" x="14" y="%s" text-anchor="middle" transform="rotate(-90 14 %s)">Equity (Start = 1)</text>'
               % (_c(T + ph / 2), _c(T + ph / 2)))
    out.append("</svg>")
    return "".join(out)


# ---------------------------------------------------------------------------
# Parameter-Sweep (Heatmap)
# ---------------------------------------------------------------------------

def _unravel(idx: int, shape: Sequence[int]) -> Tuple[int, ...]:
    out = []
    for s in reversed(shape):
        out.append(idx % s)
        idx //= s
    return tuple(reversed(out))


def _flat_idx(v: Any, shape: Sequence[int]) -> Optional[int]:
    total = 1
    for s in shape:
        total *= s
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v if 0 <= v < total else None
    if isinstance(v, (list, tuple)) and len(v) == len(shape):
        idx = 0
        for c, s in zip(v, shape):
            if not isinstance(c, int) or not 0 <= c < s:
                return None
            idx = idx * s + c
        return idx
    return None


def _axes(sw: Dict[str, Any], shape: List[int], chosen: Optional[int]) -> Optional[List[Tuple[str, List[Any]]]]:
    """Achsen in Gitter-Reihenfolge. results.jsonl sortiert Dict-Schluessel (sort_keys), daher
    wird die Reihenfolge, falls noetig, ueber Laengen und chosen_params rekonstruiert."""
    raw = sw.get("axes")
    if isinstance(raw, list):
        items = [(str(a[0]), _list(a[1])) for a in raw if isinstance(a, (list, tuple)) and len(a) == 2]
    elif isinstance(raw, dict):
        names = sw.get("axis_names")
        if isinstance(names, list) and sorted(map(str, names)) == sorted(map(str, raw)) and len(names) == len(raw):
            items = [(str(k), _list(raw[k])) for k in names]  # explizite Gitter-Reihenfolge
            if [len(v) for _, v in items] == list(shape):
                return items
        items = [(str(k), _list(v)) for k, v in raw.items()]
    else:
        return None
    if len(items) != len(shape):
        return None
    cp = sw.get("chosen_params") if isinstance(sw.get("chosen_params"), dict) else {}
    cands = []
    for perm in itertools.permutations(items):
        if [len(v) for _, v in perm] != list(shape):
            continue
        cands.append(list(perm))
    if not cands:
        return None
    if len(cands) > 1 and chosen is not None and cp:
        cell = _unravel(chosen, shape)
        good = [c for c in cands if all(name in cp and vals[i] == cp[name] for (name, vals), i in zip(c, cell))]
        if good:
            return good[0]
    return cands[0]


def _sweep_html(sw: Dict[str, Any]) -> str:
    shape = [int(s) for s in _list(sw.get("shape")) if isinstance(s, int) and not isinstance(s, bool)]
    grid = _list(sw.get("metric_grid"))
    total = 1
    for s in shape:
        total *= s
    if not shape or total != len(grid) or total == 0:
        return '<p class="muted">Kein auswertbares Parameter-Gitter gespeichert.</p>'
    chosen = _flat_idx(sw.get("chosen_idx"), shape)
    peak = _flat_idx(sw.get("peak_idx"), shape)
    axes = _axes(sw, shape, chosen)
    if axes is None:
        axes = [("Parameter %d" % (j + 1), list(range(s))) for j, s in enumerate(shape)]
    smoothed = _list(sw.get("smoothed"))
    pfg = _list(sw.get("pf_grid"))
    fin = [v for v in (_finite(x) for x in grid) if v is not None]
    lo, hi = (min(fin), max(fin)) if fin else (0.0, 0.0)
    obj = _obj(sw.get("objective")) or "Zielwert"

    def cell(i: int, src: List[Any], lo: float, hi: float, mark_peak: bool) -> str:
        v = _finite(src[i])
        cls = []
        mark = ""
        if i == chosen:
            cls.append("chosen")
            mark += '<span class="mk" aria-label="Wahl">\u25cf</span>'
        if mark_peak and i == peak:
            cls.append("peak")
            mark += '<span class="mk" aria-label="Spitze">\u25b2</span>'
        style = ""
        if v is not None:
            a = 0.08 + 0.52 * ((v - lo) / (hi - lo) if hi > lo else 1.0)
            style = ' style="background:rgba(var(--heat),%.3f)"' % a
        tip = "%s %s; geglättet %s; PF %s" % (_e(obj), _e(_num(grid[i])),
                                             _e(_num(smoothed[i] if i < len(smoothed) else None)),
                                             _e(_num(pfg[i] if i < len(pfg) else None)))
        return '<td class="%s"%s title="%s">%s%s</td>' % (" ".join(["hm"] + cls), style, tip, _e(_num(src[i])), mark)

    def table(src: List[Any], row_label: str, mark_peak: bool) -> str:
        f = [v for v in (_finite(x) for x in src) if v is not None]
        lo, hi = (min(f), max(f)) if f else (0.0, 0.0)

        def c(i: int) -> str:
            return cell(i, src, lo, hi, mark_peak)
        if len(shape) == 1:
            name, vals = axes[0]
            return ('<table class="heat"><thead><tr><th scope="row">%s</th>%s</tr></thead><tbody><tr><th scope="row">%s</th>%s</tr></tbody></table>'
                    % (_e(name), "".join('<th scope="col">%s</th>' % _e(_num(v)) for v in vals),
                       _e(row_label), "".join(c(i) for i in range(shape[0]))))
        if len(shape) == 2:
            (n0, v0), (n1, v1) = axes
            head = '<tr><th scope="col">%s \u2193 / %s \u2192</th>%s</tr>' % (
                _e(n0), _e(n1), "".join('<th scope="col">%s</th>' % _e(_num(v)) for v in v1))
            body = "".join('<tr><th scope="row">%s</th>%s</tr>' % (_e(_num(v0[r])), "".join(c(r * shape[1] + k) for k in range(shape[1])))
                           for r in range(shape[0]))
            return '<table class="heat"><thead>%s</thead><tbody>%s</tbody></table>' % (head, body)
        head = "".join('<th scope="col">%s</th>' % _e(n) for n, _ in axes) + '<th scope="col">%s</th>' % _e(row_label)
        body = []
        for i in range(total):
            cc = _unravel(i, shape)
            body.append("<tr>%s%s</tr>" % ("".join("<td>%s</td>" % _e(_num(axes[j][1][cc[j]])) for j in range(len(shape))), c(i)))
        return '<table class="heat list"><thead><tr>%s</tr></thead><tbody>%s</tbody></table>' % (head, "".join(body))

    border = sw.get("at_border") is True
    out = ['<div class="tw">', table(grid, obj, True), "</div>"]
    choice = ("\u25cf Wahl: Mitte des geglätteten Plateaus \u2013 liegt hier am Gitterrand; das echte Plateau "
              "kann außerhalb des Gitters liegen" if border else "\u25cf Wahl (Mitte des geglätteten Plateaus)")
    out.append('<p class="legend"><span class="lg chosen">%s</span> '
               '<span class="lg peak">\u25b2 rohe Spitze (bester Einzelwert)</span> '
               '<span class="lg"><span class="sw lo"></span> niedrig \u2192 <span class="sw hi"></span> hoch (%s; Wertebereich %s bis %s)</span></p>'
               % (_e(choice), _e(obj), _e(_num(lo if fin else None)), _e(_num(hi if fin else None))))
    if len(smoothed) == total:
        out.append('<details class="smooth"><summary>Geglättete Werte (Grundlage der Wahl)</summary>'
                   '<p class="cap">Jede Zelle gemittelt mit ihren Nachbarn (SPEC-Glättung). Die Wahl ist das Maximum dieser '
                   'Tabelle; am Gitterrand gehen weniger Nachbarn ein, deshalb kann die Wahl dort liegen, obwohl die '
                   'Rohwerte anders aussehen.</p><div class="tw">%s</div></details>' % table(smoothed, "geglättet", False))
    facts = [
        ("Gewählte Parameter", _params(sw.get("chosen_params"))),
        ("Zielwert an der Wahl", _num(sw.get("value_at"))),
        ("Geglätteter Wert an der Wahl", _num(sw.get("smoothed_at"))),
        ("Rohe Spitze", _num(sw.get("peak"))),
        ("Plateau-Quote (geglättet / Spitze)", _num(sw.get("ratio"))),
        ("Anteil Zellen mit PF > 1", _pct(sw.get("frac_pf_gt_1"), signed=False)),
        ("Plateau in Ordnung", _num(sw.get("plateau_ok")) if isinstance(sw.get("plateau_ok"), bool) else "n/a"),
    ]
    out.append(_dl(facts))
    reasons = [r for r in _list(sw.get("reasons")) if r]
    if reasons:
        out.append('<ul class="reasons">%s</ul>' % "".join("<li>%s</li>" % _e(r) for r in reasons))
    return "".join(out)


# ---------------------------------------------------------------------------
# Bausteine
# ---------------------------------------------------------------------------

def _dl(items: Sequence[Tuple[str, str]], extra: str = "") -> str:
    return '<dl class="kv%s">%s</dl>' % (" " + extra if extra else "", "".join("<div><dt>%s</dt><dd>%s</dd></div>" % (_e(k), _e(v)) for k, v in items))


def _badge(cls: str, text: str) -> str:
    return '<span class="badge %s">%s</span>' % (cls, _e(text))


def _gate_card(n: int, g: Optional[Dict[str, Any]], reached_text: str) -> str:
    if g is None:
        return ('<div class="gate na"><div class="gh"><h4>Gate %d – %s</h4>%s</div>'
                '<p class="explain">%s</p><p class="muted">%s</p></div>'
                % (n, _e(GATE_DEFAULT_NAMES[n]), _badge("na", "nicht erreicht"), _e(GATE_EXPLAIN[n]), _e(reached_text)))
    passed = g.get("passed") is True
    cls = "ok" if passed else "bad"
    name = g.get("name") or GATE_DEFAULT_NAMES.get(n, "")
    m = g.get("metrics") if isinstance(g.get("metrics"), dict) else {}
    items = [(label, _fmt(m.get(key), kind)) for key, label, kind in GATE_METRICS.get(n, []) if key in m]
    if g.get("chosen_params") is not None:
        items.insert(0, ("Parameter (letzte Fold)" if n in (3, 4) else "Parameter", _params(g.get("chosen_params"))))
    if _finite(g.get("n_perm")) or g.get("perm_values"):
        txt = "%s von %s" % (_num(g.get("n_perm_done")), _num(g.get("n_perm")))
        if g.get("early_stopped") is True:
            txt += " (früh abgebrochen)"
        items.append(("Permutationen", txt))
    sec = _finite(g.get("seconds"))
    if sec is not None:
        items.append(("Rechenzeit", "%.1f s" % sec))
    out = ['<div class="gate %s"><div class="gh"><h4>Gate %d – %s</h4>%s</div>'
           % (cls, n, _e(name), _badge(cls, "bestanden" if passed else "durchgefallen"))]
    out.append('<p class="explain">%s</p>' % _e(GATE_EXPLAIN.get(n, "")))
    p = _p_text(g)
    if p:
        out.append('<p class="pval">%s</p>' % _e(p))
    out.append(_dl(items))
    reason = str(g.get("reason") or "").strip()
    out.append('<p class="reason"><b>Grund:</b> %s</p>' % _e(reason if reason else ("alle Kriterien erfüllt" if passed else "n/a")))
    out.append("</div>")
    return "".join(out)


def _hist_block(n: int, g: Dict[str, Any], idea_obj: Any = None) -> str:
    vals = _list(g.get("perm_values"))
    m = g.get("metrics") if isinstance(g.get("metrics"), dict) else {}
    real = _finite(m.get("real"))
    obj = _obj(m.get("objective") or idea_obj)
    label = "%s der Permutationen" % (obj or "Zielwert")
    svg = _histogram_svg(vals, real, label)
    if svg:
        svg += _histogram_svg(vals, real, label, mobile=True)
    if not svg:
        return ""
    title = "Gate %d: %s" % (n, "Permutationstest auf den Entwicklungsdaten" if n == 2 else "Walk-forward-Permutationstest")
    out = ['<figure class="fig"><figcaption><b>%s</b></figcaption><div class="cw">%s</div>' % (_e(title), svg)]
    cap = ["Graue Balken: Ergebnisse auf zufällig durchmischten Kursen (%d Werte, %d gleich breite Klassen)."
           % (len([v for v in vals if _finite(v) is not None]), HIST_BINS)]
    if real is not None:
        cap.append("Rote Linie: Ergebnis auf den echten Kursen. Je weiter rechts sie liegt, desto unwahrscheinlicher ist ein Zufallstreffer.")
    else:
        cap.append("Der echte Wert ist nicht gespeichert.")
    p = _p_text(g)
    if p:
        cap.append(p + ".")
    out.append('<p class="cap">%s</p>' % _e(" ".join(cap)))
    if g.get("perm_partial") is True or g.get("early_stopped") is True:
        out.append('<p class="note warn">Teilverteilung (früh abgebrochen): Die Permutationen wurden gestoppt, '
                   'sobald das Urteil feststand.</p>')
    out.append("</figure>")
    return "".join(out)


def _folds_table(folds: List[Dict[str, Any]]) -> str:
    if not folds:
        return ""
    n = len(folds)
    if n > FOLD_ROWS_MAX:
        h = FOLD_ROWS_MAX // 2
        shown: List[Optional[Dict[str, Any]]] = list(folds[:h]) + [None] + list(folds[-h:])
    else:
        shown = list(folds)
    rows = []
    for f in shown:
        if f is None:
            rows.append('<tr><td colspan="10" class="muted">… %d weitere Folds ausgelassen …</td></tr>' % (n - 2 * (FOLD_ROWS_MAX // 2)))
            continue
        rows.append("<tr>%s</tr>" % "".join("<td>%s</td>" % _e(x) for x in (
            _num(f["k"] + 1) if isinstance(f.get("k"), int) and not isinstance(f.get("k"), bool) else _num(f.get("k")),
            _ts(f.get("oos_start_time")), _ts(f.get("oos_end_time")), _params(f.get("params")),
            _pct(f.get("oos_return")), _num(f.get("oos_pf")), _num(f.get("oos_sharpe")), _num(f.get("n_trades")),
            _num(f.get("profitable")) if isinstance(f.get("profitable"), bool) else "n/a",
            _num(f.get("plateau_ok")) if isinstance(f.get("plateau_ok"), bool) else "n/a")))
    head = "".join('<th scope="col">%s</th>' % h for h in (
        "Fold", "OOS von", "OOS bis", "Parameter", "Rendite", "PF", "Sharpe", "Trades", "profitabel", "Plateau ok"))
    return ('<div class="tw"><table class="data folds"><thead><tr>%s</tr></thead><tbody>%s</tbody></table></div>'
            '<p class="cap">%d Folds insgesamt. Jeder Fold: auf den Trainingsdaten davor optimiert, dann auf dem '
            'folgenden, ungesehenen Abschnitt gehandelt.</p>' % (head, "".join(rows), n))


def _wf_block(g: Dict[str, Any]) -> str:
    wf = g.get("wf")
    if not isinstance(wf, dict):
        return ""
    folds = [f for f in _list(wf.get("folds")) if isinstance(f, dict)]
    eq = wf.get("equity") if isinstance(wf.get("equity"), dict) else {}
    svg = _equity_svg(eq, folds)
    if svg:
        svg += _equity_svg(eq, folds, mobile=True)
    out = ['<figure class="fig"><figcaption><b>Walk-forward-Equity (nur Out-of-sample-Abschnitte)</b></figcaption>']
    if svg:
        out.append('<div class="cw">%s</div>' % svg)
        out.append('<p class="cap">Linie: Wert von 1 Geldeinheit über die aneinandergereihten Out-of-sample-Abschnitte '
                   '(vor Steuern, mit Kosten). Gestrichelt senkrecht: Grenzen der Folds; waagrecht: Startwert 1.</p>')
    else:
        out.append('<p class="muted">Keine Equity-Daten gespeichert.</p>')
    st = wf.get("stats") if isinstance(wf.get("stats"), dict) else {}
    facts = [("Gesamtrendite", _pct(st.get("total_return"))), ("Profit-Faktor", _num(st.get("pf"))),
             ("Sharpe", _num(st.get("sharpe"))), ("Max. Drawdown", _pct(st.get("max_drawdown"), signed=False)),
             ("OOS-Tage", _num(wf.get("oos_days"))), ("Zielwert", _num(wf.get("value")))]
    out.append(_dl(facts))
    if wf.get("dropped_last") is True:
        out.append('<p class="cap">Ein unvollständiger letzter Fold wurde verworfen.</p>')
    out.append("</figure>")
    out.append(_folds_table(folds))
    return "".join(out)


def _split_html(sp: Any) -> str:
    if not isinstance(sp, dict):
        return '<p class="muted">Keine Aufteilung (zu wenig Daten oder Fehler vor der Aufteilung).</p>'
    n_dev, n_wf = _finite(sp.get("n_dev")), _finite(sp.get("n_wf"))
    bar = ""
    if n_dev is not None and n_wf is not None and n_dev + n_wf > 0:
        fd = 100.0 * n_dev / (n_dev + n_wf)
        bar = ('<div class="splitbar" aria-hidden="true"><span class="dev" style="width:%.1f%%">Entwicklung</span>'
               '<span class="wf" style="width:%.1f%%">Walk-forward</span></div>' % (fd, 100.0 - fd))
    items = [
        ("Entwicklung (Gate 1–2)", "%s bis %s (%s Tage, %s Bars)" % (
            _ts(sp.get("dev_start_time")), _ts(sp.get("dev_end_time")), _num(sp.get("dev_days")), _num(sp.get("n_dev")))),
        ("Walk-forward / Out-of-sample (Gate 3–4)", "%s bis %s (%s Tage, %s Bars)" % (
            _ts(sp.get("wf_start_time")), _ts(sp.get("wf_end_time")), _num(sp.get("wf_days")), _num(sp.get("n_wf")))),
        ("Trainingsfenster je Fold", "%s Tage" % _num(sp.get("train_days"))),
    ]
    return bar + _dl(items)


def _final(idea: Dict[str, Any], cls: str, short: str) -> str:
    """Endurteil: Ampeltext als Ueberschrift, Grund (und Rohcode nur falls nicht schon enthalten) darunter."""
    raw = str(idea.get("verdict") or "")
    reason = str(idea.get("reason") or "")
    if cls in ("ok", "bad") and raw:
        head = raw[:1].upper() + raw[1:]
    else:
        head = short[:1].upper() + short[1:]
    out = ['<div class="final %s"><div class="fl">Endurteil</div><div class="fv">%s</div>' % (cls, _e(head))]
    if reason:
        out.append("<p>%s</p>" % _e(reason))
    if raw and raw.lower() not in head.lower() and raw not in reason and not (reason and reason in raw):
        out.append('<p class="raw">Status: %s</p>' % _e(raw))
    out.append("</div>")
    return "".join(out)


def _idea_section(i: int, idea: Dict[str, Any]) -> str:
    cls, short = _status(idea)
    sym, tpl = idea.get("symbol"), idea.get("template")
    gm = _gate_map(idea)
    out = ['<section class="idea" id="idee-%d">' % i]
    out.append('<div class="ih"><h2>%d. %s auf %s</h2>%s</div>' % (i, _e(tpl or "n/a"), _e(sym or "n/a"), _badge(cls, short)))
    # Idee + Daten
    idea_items = [("Edge (warum es funktionieren könnte)", str(idea.get("edge") or "n/a")),
                  ("Wer verliert (wer zahlt den Gewinn)", str(idea.get("who_loses") or "n/a")),
                  ("Zielgröße", _obj(idea.get("objective")) or "n/a")]
    data_items = [("Zeitraum", "%s bis %s" % (_ts(idea.get("data_start")), _ts(idea.get("data_end")))),
                  ("Bars", _num(idea.get("n_bars"))), ("Zeitrahmen", str(idea.get("tf") or "n/a")),
                  ("Quelle", str(idea.get("source") or "n/a")), ("Start", _ts(idea.get("started_utc"))),
                  ("Rechenzeit", "%.1f s" % _finite(idea.get("seconds")) if _finite(idea.get("seconds")) is not None else "n/a")]
    ou = idea.get("oos_usage")
    if isinstance(ou, dict):
        data_items.append(("OOS-Fenster bisher benutzt", "%s-mal (überlappend: %s)" % (_num(ou.get("count")), _num(ou.get("overlap_count")))))
    if idea.get("oos_used") is not None:
        data_items.append(("OOS-Daten in diesem Lauf benutzt", _num(idea.get("oos_used"))))
    out.append('<div class="two"><div class="card"><h3>Die Idee</h3>%s</div><div class="card"><h3>Daten und Aufteilung</h3>%s%s</div></div>'
               % (_dl(idea_items, "one"), _dl(data_items), _split_html(idea.get("split"))))
    # Sweep
    g1 = gm.get(1)
    out.append('<h3>Parameter-Sweep (Gate 1, Entwicklungsdaten)</h3>')
    if g1 is not None and isinstance(g1.get("sweep"), dict):
        out.append('<p class="cap">Jede Zelle ist ein Backtest mit einer Parameter-Kombination. Gewählt wird die Mitte '
                   'eines stabilen Plateaus, nicht die höchste Einzelzelle – einzelne Spitzen sind oft Zufall.</p>')
        out.append(_sweep_html(g1["sweep"]))
    else:
        out.append('<p class="muted">Kein Parameter-Sweep vorhanden.</p>')
    # Gates
    out.append('<h3>Die 4 Gates</h3><div class="gates">')
    failed = None
    for n in range(1, N_GATES + 1):
        g = gm.get(n)
        if g is None:
            if failed is not None:
                why = "Nicht gerechnet, weil Gate %d durchgefallen ist." % failed
            elif cls == "warn":
                why = "Nicht gerechnet (%s)." % short
            else:
                why = "Nicht gerechnet."
            out.append(_gate_card(n, None, why))
        else:
            out.append(_gate_card(n, g, ""))
            if g.get("passed") is not True and failed is None:
                failed = n
    out.append("</div>")
    # Diagramme
    for n in range(2, N_GATES + 1):
        g = gm.get(n)
        if g is None:
            continue
        if n in (2, 4):
            h = _hist_block(n, g, idea.get("objective"))
            if h:
                out.append("<h3>Permutationstest Gate %d</h3>%s" % (n, h))
        if n == 3 or (n == 4 and gm.get(3) is None):
            w = _wf_block(g)
            if w:
                out.append("<h3>Walk-forward (Gate %d)</h3>%s" % (n, w))
    notes = [x for x in _list(idea.get("notes")) if x]
    if notes:
        out.append('<h3>Hinweise</h3><ul class="reasons">%s</ul>' % "".join("<li>%s</li>" % _e(x) for x in notes))
    out.append(_final(idea, cls, short))
    out.append("</section>")
    return "".join(out)


def _flatten(d: Any, prefix: str = "") -> List[Tuple[str, Any]]:
    out: List[Tuple[str, Any]] = []
    if isinstance(d, dict):
        for k in sorted(d, key=str):
            out.extend(_flatten(d[k], "%s%s." % (prefix, k)))
    else:
        out.append((prefix[:-1], d))
    return out


def _setting(settings: Dict[str, Any], key: str) -> Any:
    if key in settings:
        return settings[key]
    for k, v in _flatten(settings):
        if k.split(".")[-1] == key:
            return v
    return None


def _value_text(v: Any) -> str:
    if isinstance(v, (list, tuple)):
        return ", ".join(_value_text(x) for x in v) or "[]"
    if isinstance(v, str):
        return v
    return _num(v)


CSS = """
:root{--bg:#f5f6f8;--card:#ffffff;--fg:#1b1f24;--muted:#56606b;--line:#d5dbe1;--head:#eef1f4;
--ok:#1a7f37;--ok-bg:#dcf5e3;--bad:#c4202b;--bad-bg:#fde8e8;--warn:#8a5a00;--warn-bg:#fdf3cf;
--na:#5f6a75;--na-bg:#e9edf1;--accent:#0b62c4;--heat:37,99,235;--bar:#8792a0;--real:#c4202b;--eq:#0b62c4}
@media (prefers-color-scheme:dark){:root{--bg:#0f1318;--card:#171c23;--fg:#e4e9ef;--muted:#9ea8b3;--line:#2f3741;
--head:#1f262e;--ok:#4cc26a;--ok-bg:#15301f;--bad:#ff7a75;--bad-bg:#3a1719;--warn:#e3b341;--warn-bg:#33270e;
--na:#9ea8b3;--na-bg:#232a33;--accent:#6cb0ff;--heat:66,140,255;--bar:#6e7a88;--real:#ff7a75;--eq:#6cb0ff}}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%;text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;overflow-wrap:break-word}
.wrap{max-width:1120px;margin:0 auto;padding:20px 16px 40px}
h1{font-size:1.6rem;margin:0 0 4px}h2{font-size:1.3rem;margin:0}h3{font-size:1.05rem;margin:22px 0 8px}h4{font-size:.98rem;margin:0}
.muted,.cap{color:var(--muted)}.cap{font-size:.88rem;margin:6px 0}
.card,.idea,.box{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.idea{margin:26px 0;padding:18px}
.box{margin:16px 0}
.kv{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:4px 16px;margin:8px 0}
.kv div{min-width:0;padding:3px 0;border-bottom:1px dashed var(--line)}
.kv dt{font-size:.78rem;color:var(--muted)}.kv dd{margin:0;font-weight:600}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px;margin-top:12px;align-items:start}
.two h3{margin-top:0}
.two .kv{grid-template-columns:repeat(auto-fit,minmax(170px,1fr))}.two .kv.one{grid-template-columns:1fr}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:12px 0}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px}
.tile .n{font-size:1.7rem;font-weight:700;line-height:1.2}.tile .l{font-size:.85rem;color:var(--muted)}
.tile.ok .n{color:var(--ok)}.tile.bad .n{color:var(--bad)}.tile.warn .n{color:var(--warn)}
.badge{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.82rem;font-weight:700;white-space:nowrap;border:1px solid currentColor}
.badge.ok{color:var(--ok);background:var(--ok-bg)}.badge.bad{color:var(--bad);background:var(--bad-bg)}
.badge.warn{color:var(--warn);background:var(--warn-bg)}.badge.na{color:var(--na);background:var(--na-bg)}
.tw{overflow-x:auto;max-width:100%;margin:8px 0;border:1px solid var(--line);border-radius:8px;background:var(--card)}
table{border-collapse:collapse;width:100%;font-size:.9rem}
th,td{padding:6px 9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
thead th{background:var(--head);font-weight:600}
table.data td,table.data th{white-space:nowrap}table.data td.reason{white-space:normal;min-width:220px}
table.heat{width:auto;min-width:100%}table.heat th,table.heat td{text-align:center;white-space:nowrap;font-variant-numeric:tabular-nums}
table.heat td.hm{min-width:62px;border:1px solid var(--line)}
td.chosen{outline:3px solid var(--ok);outline-offset:-3px;font-weight:700}
td.peak{box-shadow:inset 0 0 0 2px var(--fg)}
td.chosen.peak{box-shadow:inset 0 0 0 5px var(--card)}
.mk{margin-left:4px;font-size:.8rem}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:.86rem;color:var(--muted);margin:6px 0}
.sw{display:inline-block;width:14px;height:14px;border:1px solid var(--line);vertical-align:-2px}
.sw.lo{background:rgba(var(--heat),.08)}.sw.hi{background:rgba(var(--heat),.6)}
.gates{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.gate{border:1px solid var(--line);border-left-width:6px;border-radius:10px;padding:12px 14px;background:var(--card)}
.gate.ok{border-left-color:var(--ok)}.gate.bad{border-left-color:var(--bad)}
.gate.na{border-left-color:var(--na);background:var(--na-bg);color:var(--muted)}
.gate .kv{grid-template-columns:1fr 1fr}
.gh{display:flex;justify-content:space-between;align-items:flex-start;gap:8px}
.explain{font-size:.85rem;color:var(--muted);margin:6px 0}
.pval{font-weight:700;margin:6px 0}.reason{margin:8px 0 0;font-size:.9rem}
.fig{margin:8px 0 0;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.cw{overflow-x:auto;max-width:100%}
.chart{display:block;width:100%;height:auto;max-width:900px}.chart.mob{display:none}
.chart.mob text{font-size:13px}
.chart text{font:12px system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.chart .tick{fill:var(--muted)}.chart .axtitle{fill:var(--fg);font-weight:600}
.chart .axis{stroke:var(--muted);stroke-width:1}.chart .grid{stroke:var(--line);stroke-width:1}
.chart .bar{fill:var(--bar)}.chart .real-line{stroke:var(--real);stroke-width:2.5}
.chart .real-label{fill:var(--real);font-weight:700}
.chart .eq{fill:none;stroke:var(--eq);stroke-width:2;stroke-linejoin:round}
.chart .fold{stroke:var(--muted);stroke-width:1;stroke-dasharray:3 4;opacity:.55}
.chart .base{stroke:var(--muted);stroke-width:1;stroke-dasharray:6 4}
.splitbar{display:flex;height:22px;border-radius:6px;overflow:hidden;font-size:.75rem;margin:10px 0 4px;color:#fff;font-weight:600}
.splitbar span{display:flex;align-items:center;padding:0 6px;white-space:nowrap;overflow:hidden;min-width:0}
.splitbar .dev{background:#5b6b7d}.splitbar .wf{background:#0b62c4}
.note{padding:8px 12px;border-radius:8px;margin:8px 0;font-size:.9rem}
.note.warn{background:var(--warn-bg);color:var(--warn);border:1px solid var(--warn)}
.alert{background:var(--bad-bg);border:2px solid var(--bad);border-radius:10px;padding:12px 16px;margin:14px 0}
.alert h2{color:var(--bad);font-size:1.1rem}.alert ul{margin:6px 0 0;padding-left:20px}
.okline{color:var(--ok);font-weight:600}
.final{margin-top:22px;border-radius:12px;padding:16px 18px;border:2px solid var(--na);background:var(--na-bg)}
.final.ok{border-color:var(--ok);background:var(--ok-bg)}.final.bad{border-color:var(--bad);background:var(--bad-bg)}
.final.warn{border-color:var(--warn);background:var(--warn-bg)}
.final .fl{font-size:.8rem;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}
.final .fv{font-size:1.5rem;font-weight:800}.final.ok .fv{color:var(--ok)}.final.bad .fv{color:var(--bad)}.final.warn .fv{color:var(--warn)}
.final p{margin:6px 0 0}.final .raw{font-size:.82rem;color:var(--muted)}
.ih{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px}
.reasons{margin:6px 0;padding-left:20px}
details{margin-top:8px}summary{cursor:pointer;color:var(--accent)}
a{color:var(--accent)}
footer{margin-top:30px;border-top:2px solid var(--line);padding-top:14px}
footer .two{margin-top:8px}footer ul{margin:4px 0 0;padding-left:20px}
footer .nfr{font-weight:700;margin-top:12px}
@media (max-width:700px){.gates{grid-template-columns:1fr}}
@media (max-width:520px){body{font-size:14px}.wrap{padding:14px 10px 30px}.idea{padding:12px}h1{font-size:1.35rem}
.chart.desk{display:none}.chart.mob{display:block}table.data td.reason{min-width:170px}table.ov td{white-space:normal}}
"""


def _overview(ideas: List[Dict[str, Any]]) -> str:
    if not ideas:
        return '<p class="muted">In diesem Lauf wurden keine Ideen getestet.</p>'
    rows = []
    for i, idea in enumerate(ideas, 1):
        cls, short = _status(idea)
        rows.append('<tr><td>%d</td><td>%s</td><td><a href="#idee-%d">%s</a></td><td>%s<div class="cap">%s</div></td><td class="reason">%s</td></tr>'
                    % (i, _e(idea.get("symbol") or "n/a"), i, _e(idea.get("template") or "n/a"), _badge(cls, short),
                       _e(idea.get("verdict") or ""), _e(idea.get("reason") or "")))
    return ('<div class="tw"><table class="data ov"><thead><tr><th scope="col">#</th><th scope="col">Symbol</th>'
            '<th scope="col">Template</th><th scope="col">Urteil</th><th scope="col">Grund</th></tr></thead>'
            '<tbody>%s</tbody></table></div>' % "".join(rows))


def render_dashboard(run: Optional[Dict[str, Any]], ideas: Optional[List[Dict[str, Any]]]) -> str:
    """HTML-Dashboard (str) fuer einen Lauf: run-Zeile + zugehoerige idea-Zeilen (Schema v1)."""
    run = run if isinstance(run, dict) else {}
    ideas = [d for d in (ideas or []) if isinstance(d, dict)]
    settings = run.get("settings") if isinstance(run.get("settings"), dict) else {}
    o: List[str] = []
    o.append('<!DOCTYPE html>\n<html lang="de">\n<head>\n<meta charset="utf-8">\n'
             '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
             '<meta name="color-scheme" content="light dark">\n')
    o.append("<title>strategy_desk – Lauf %s</title>\n" % _e(run.get("run_id") or "n/a"))
    o.append("<style>%s</style>\n</head>\n<body>\n<div class=\"wrap\">\n" % CSS)
    # Kopf
    o.append('<header><h1>strategy_desk – Forschungsbericht</h1>'
             '<p class="muted">Automatischer Bericht über getestete Handelsideen. Kein Finanzrat.</p>')
    head = [("Lauf-ID", str(run.get("run_id") or "n/a")), ("Start", _ts(run.get("started_utc"))),
            ("Ende", _ts(run.get("finished_utc"))), ("Befehl", str(run.get("command") or "n/a")),
            ("Symbole", _value_text(run.get("symbols")) if run.get("symbols") else "n/a"),
            ("Templates", _value_text(run.get("templates")) if run.get("templates") else "n/a"),
            ("Zeitrahmen", str(run.get("tf") or "n/a")), ("Quelle", str(run.get("source") or "n/a")),
            ("Version", str(run.get("version") or "n/a"))]
    o.append(_dl(head))
    short = [(label, _obj(v) if key == "objective" and isinstance(v, str) else _value_text(v))
             for key, label, v in ((k, lb, _setting(settings, k)) for k, lb in SETTINGS_SHORT)]
    o.append('<div class="box"><h3 style="margin-top:0">Einstellungen (kurz)</h3>%s' % _dl(short))
    flat = _flatten(settings)
    if flat:
        o.append('<details><summary>Alle Einstellungen anzeigen (%d)</summary><div class="tw"><table class="data">'
                 '<tbody>%s</tbody></table></div></details>'
                 % (len(flat), "".join("<tr><th scope=\"row\">%s</th><td>%s</td></tr>" % (_e(k), _e(_value_text(v))) for k, v in flat)))
    o.append("</div>")
    warns = [w for w in _list(run.get("spec_warnings")) if w]
    if warns:
        o.append('<div class="alert" role="alert"><h2>Achtung: Lauf nicht SPEC-konform</h2>'
                 '<p>Die Ergebnisse sind nur eingeschränkt aussagekräftig. Abweichungen:</p><ul>%s</ul></div>'
                 % "".join("<li>%s</li>" % _e(w) for w in warns))
    else:
        o.append('<p class="okline">Keine SPEC-Abweichungen in den Einstellungen.</p>')
    o.append("</header>\n")
    # Uebersicht
    stat = [_status(d)[0] for d in ideas]
    o.append('<section class="overview"><h2>Übersicht</h2><div class="tiles">'
             '<div class="tile"><div class="n">%d</div><div class="l">Ideen in diesem Bericht</div></div>'
             '<div class="tile ok"><div class="n">%d</div><div class="l">überlebt (alle 4 Gates)</div></div>'
             '<div class="tile bad"><div class="n">%d</div><div class="l">abgelehnt</div></div>'
             '<div class="tile warn"><div class="n">%d</div><div class="l">zu wenig Daten / Fehler</div></div></div>'
             % (len(ideas), stat.count("ok"), stat.count("bad"), stat.count("warn") + stat.count("na")))
    o.append(_overview(ideas))
    # Multiple Testing
    mt = run.get("multiple_testing") if isinstance(run.get("multiple_testing"), dict) else {}
    o.append('<div class="box"><h3 style="margin-top:0">Hinweis: viele Tests, mehr Zufallstreffer</h3>'
             '<p>In diesem Lauf wurden <b>%s</b> Ideen getestet, davon <b>%s</b> bis auf die Out-of-sample-Daten '
             '(Gate 3/4). Je mehr Ideen man testet, desto wahrscheinlicher besteht eine davon allein durch Glück. '
             'Ein einzelner Überlebender aus vielen Versuchen ist deshalb schwächer, als er aussieht.</p>'
             % (_e(_num(run.get("n_ideas"))), _e(_num(run.get("n_ideas_oos")))))
    if mt:
        o.append('<div class="tw"><table class="data"><thead><tr><th scope="col">Out-of-sample-Fenster</th>'
                 '<th scope="col">bisher benutzt (Anzahl)</th></tr></thead><tbody>%s</tbody></table></div>'
                 % "".join("<tr><td>%s</td><td>%s</td></tr>" % (_e(k), _e(_value_text(mt[k]))) for k in sorted(mt, key=str)))
    else:
        o.append('<p class="muted">Keine Zählerstände für Out-of-sample-Fenster gespeichert.</p>')
    o.append("</div></section>\n")
    for i, idea in enumerate(ideas, 1):
        o.append(_idea_section(i, idea))
        o.append("\n")
    # Footer
    o.append('<footer><h2>Ehrlicher Vertrag</h2><div class="two"><div class="card"><h3>Das System KANN</h3><ul>%s</ul></div>'
             '<div class="card"><h3>Das System KANN NICHT</h3><ul>%s</ul><p>%s</p></div></div>'
             '<p class="nfr">Kein Finanzrat. Alle Angaben sind Ergebnisse historischer Tests und keine Empfehlung zum Kauf oder Verkauf.</p></footer>\n'
             % ("".join("<li>%s</li>" % _e(x) for x in CONTRACT_CAN),
                "".join("<li>%s</li>" % _e(x) for x in CONTRACT_CANNOT), _e(CONTRACT_NOTE)))
    o.append("</div>\n</body>\n</html>\n")
    return "".join(o)


def write_dashboard(path: Any, run: Optional[Dict[str, Any]], ideas: Optional[List[Dict[str, Any]]]) -> Path:
    """Dashboard nach path schreiben (UTF-8, \\n); gibt den Pfad zurueck."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = render_dashboard(run, ideas)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return p
