"""Befehl research: Ideen (Templates) je Symbol durch Gate 1 und Gate 2 schicken (SPEC §6).

Ablauf je Symbol (run_research):

1. Bars laden (data.load_bars; fehlende Daten -> net.DataError an den Aufrufer).
2. Datenaufteilung (split.split_dev_wf): Entwicklungsfenster = erste train_days Tage,
   Rest = Walk-forward-Bereich (mindestens gates.wf_min_days Tage). Zu wenig Daten ->
   je Template ein Ergebnis mit Urteil "insufficient_data" (kein Absturz).
3. Fuer JEDES Template unabhaengig: neues Entwicklungsfenster-Objekt (split.dev_bars,
   eigener Indikator-Cache) und gates.run_gates_1_2 (Gate 1, nur bei Bestehen Gate 2).
   Gate 1 + 2 sehen ausschliesslich das Entwicklungsfenster - der Walk-forward-Bereich
   wird in Phase 4a ueberhaupt nicht gelesen (er gehoert Gate 3 + 4 in Phase 4b).
   Ein Fehler in einem Template ergibt das Urteil "fehler: ..." und es geht weiter.

Grundsatz (SPEC §6/§13): Ideen werden nie anhand von Ergebnissen gegeneinander
ausgewaehlt oder sortiert. Jedes Template wird fuer sich bewertet; die Ausgabe behaelt
die Reihenfolge Symbol x Template aus der Eingabe bei, egal wie die Urteile ausfallen.

Urteile: "bestanden bis Gate 2", "abgelehnt in Gate 1", "abgelehnt in Gate 2",
"insufficient_data", "fehler: <Meldung>". passed_all ist in Phase 4a True genau dann,
wenn Gate 1 und Gate 2 bestanden sind.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence

from .split import InsufficientData, Split, dev_bars, split_dev_wf

__all__ = [
    "ResearchResult",
    "VERDICT_PASSED",
    "VERDICT_INSUFFICIENT",
    "VERDICT_ERROR_PREFIX",
    "PHASE_HINT",
    "resolve_templates",
    "run_research",
    "format_header",
    "format_block",
    "format_symbol",
    "format_summary",
    "format_research",
]

VERDICT_PASSED = "bestanden bis Gate 2"
VERDICT_INSUFFICIENT = "insufficient_data"
VERDICT_ERROR_PREFIX = "fehler: "
PHASE_HINT = "Walk-forward (Gate 3+4) folgt in Phase 4b"


def _verdict_rejected(gate: int) -> str:
    return "abgelehnt in Gate %d" % gate


@dataclass
class ResearchResult:
    """Ergebnis eines Symbols x Templates.

    split: Datenaufteilung (None bei insufficient_data / Ladefehler); gates: Liste der
    GateResult-Objekte in Ausfuehrungsreihenfolge (leer bei insufficient_data/fehler);
    seconds: Laufzeit der Gates fuer dieses Template; started_utc: Startzeit (ISO, UTC).
    Zusatzfelder fuer die Ausgabe: tf, source, n_bars, data_start/data_end (Zeitraum
    der geladenen Daten), notes (Hinweise der Datenquelle), settings (verwendete
    Einstellungen: train_days, wf_min_days, perm2, g2_alpha, workers).
    """

    symbol: str
    template: str
    objective: str
    split: Optional[Split]
    gates: List[Any]
    passed_all: bool
    verdict: str
    reason: str
    edge: str
    who_loses: str
    started_utc: str
    seconds: float
    tf: str = ""
    source: str = ""
    n_bars: int = 0
    data_start: Any = None
    data_end: Any = None
    notes: List[str] = field(default_factory=list)
    settings: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_error(self) -> bool:
        return self.verdict.startswith(VERDICT_ERROR_PREFIX)

    def gate(self, number: int) -> Optional[Any]:
        """GateResult mit der Nummer number oder None (nicht ausgefuehrt)."""
        for g in self.gates:
            if getattr(g, "gate", None) == number:
                return g
        return None


# ---------------------------------------------------------------------------
# Ablauf
# ---------------------------------------------------------------------------
def resolve_templates(cfg: Any) -> List[str]:
    """Template-Namen fuer den Lauf: cfg.research.templates oder (leer) alle registrierten.

    Doppelte Namen werden entfernt (erste Nennung zaehlt, Reihenfolge bleibt). Unbekannter
    Name -> ValueError mit der Liste aller Templates (vor dem Laden der Daten pruefbar).
    Die Auswahl haengt nie von Ergebnissen ab.
    """
    from . import strategies

    wanted = list(getattr(getattr(cfg, "research", None), "templates", None) or []) or strategies.names()
    out: List[str] = []
    for name in wanted:
        strategies.get(name)  # unbekannt -> ValueError
        if name not in out:
            out.append(name)
    return out


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _exc_text(exc: BaseException) -> str:
    from .net import DataError

    msg = str(exc).strip() or type(exc).__name__
    if isinstance(exc, (DataError, ValueError)):
        return msg
    return "%s: %s" % (type(exc).__name__, msg)


def _settings(cfg: Any) -> Dict[str, Any]:
    return {
        "train_days": cfg.train_days,
        "wf_min_days": cfg.gates.wf_min_days,
        "perm2": cfg.perm2,
        "g2_alpha": cfg.gates.g2_alpha,
        "workers": cfg.workers,
    }


def _verdict(gate_results: Sequence[Any]):
    """(verdict, reason, passed_all) aus den Gate-Ergebnissen (erster Durchfall zaehlt)."""
    if not gate_results:
        return VERDICT_ERROR_PREFIX + "keine Gate-Ergebnisse", "keine Gate-Ergebnisse", False
    for g in gate_results:
        if not bool(getattr(g, "passed", False)):
            num = int(getattr(g, "gate", 0))
            reason = str(getattr(g, "reason", "") or "").strip() or "Gate %d nicht bestanden" % num
            return _verdict_rejected(num), reason, False
    nums = [int(getattr(g, "gate", 0)) for g in gate_results]
    if 1 not in nums or 2 not in nums:
        text = "Gate 1+2 unvollstaendig (ausgefuehrt: Gate %s)" % ", ".join(str(n) for n in nums)
        return VERDICT_ERROR_PREFIX + text, text, False
    g2 = [g for g in gate_results if int(getattr(g, "gate", 0)) == 2][0]
    from .metrics import format_p
    p2 = getattr(g2, "p_value", None)
    alpha2 = (getattr(g2, "metrics", None) or {}).get("alpha")
    p_txt = format_p(p2, alpha2) if p2 is not None else "n/a"
    reason = "Gate 1 und Gate 2 bestanden (p = %s); %s" % (p_txt, PHASE_HINT)
    return VERDICT_PASSED, reason, True


def run_research(
    symbol: str,
    cfg: Any,
    bars: Any = None,
    progress: Any = None,
    *,
    log: Optional[Callable[[str], None]] = None,
) -> List[ResearchResult]:
    """Gate 1 + 2 fuer alle gewaehlten Templates auf einem Symbol (Ablauf: Modul-Docstring).

    bars: fertige Bars (sonst data.load_bars(symbol, cfg); Ladefehler -> DataError).
    progress: wird unveraendert an gates.run_gates_1_2 weitergegeben (None = Standard-
    Fortschritt auf stderr, False = aus). log: optionaler Callback fuer eine Statuszeile
    je Template (z. B. cli.err). Rueckgabe: ein ResearchResult je Template, in der
    Reihenfolge von resolve_templates(cfg). Unbekanntes Template -> ValueError (vor dem Laden).
    """
    from . import strategies

    names = resolve_templates(cfg)
    templates = [strategies.get(n) for n in names]
    objective = cfg.engine.objective
    if bars is None:
        from . import data

        bars = data.load_bars(symbol, cfg)
    sym = str(getattr(bars, "symbol", None) or symbol)
    meta = getattr(bars, "meta", None) or {}
    notes = [str(meta["notice"])] if meta.get("notice") else []
    n_bars = len(bars)
    idx = bars.df.index
    common = dict(
        tf=str(getattr(bars, "tf", "")),
        source=str(getattr(bars, "source", "")),
        n_bars=int(n_bars),
        data_start=idx[0] if n_bars else None,
        data_end=idx[-1] if n_bars else None,
        notes=notes,
        settings=_settings(cfg),
    )

    try:
        split = split_dev_wf(bars, cfg.train_days, cfg.gates.wf_min_days)
    except InsufficientData as exc:
        started = _utc_now()
        if log is not None:
            log("%s: %s" % (sym, exc))
        return [
            ResearchResult(
                symbol=sym, template=t.name, objective=objective, split=None, gates=[],
                passed_all=False, verdict=VERDICT_INSUFFICIENT, reason=str(exc),
                edge=t.edge, who_loses=t.who_loses, started_utc=started, seconds=0.0,
                **_copy_common(common),
            )
            for t in templates
        ]

    from . import gates  # lazy: Gate-Modul erst laden, wenn wirklich gerechnet wird

    results: List[ResearchResult] = []
    for i, tpl in enumerate(templates):
        started = _utc_now()
        t0 = time.perf_counter()
        if log is not None:
            log("[%s %d/%d] %s: Gate 1 (+ Gate 2) auf dem Entwicklungsfenster (%d Bars) ..."
                % (sym, i + 1, len(templates), tpl.name, split.n_dev))
        try:
            dev = dev_bars(bars, split)  # je Template neu: eigener Cache, keine Abhaengigkeit
            gate_results = list(gates.run_gates_1_2(dev, tpl, cfg, progress=progress))
            verdict, reason, passed = _verdict(gate_results)
            if passed:
                from .config import spec_warnings
                warn = spec_warnings(cfg)
                if warn:
                    reason += " | ACHTUNG nicht SPEC-konform: " + "; ".join(warn)
        except Exception as exc:  # ein kaputtes Template stoppt den Lauf nicht
            gate_results = []
            text = _exc_text(exc)
            verdict, reason, passed = VERDICT_ERROR_PREFIX + text, text, False
        results.append(ResearchResult(
            symbol=sym, template=tpl.name, objective=objective, split=split, gates=gate_results,
            passed_all=passed, verdict=verdict, reason=reason, edge=tpl.edge,
            who_loses=tpl.who_loses, started_utc=started, seconds=time.perf_counter() - t0,
            **_copy_common(common),
        ))
    return results


def _copy_common(common: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(common)
    out["notes"] = list(common["notes"])
    out["settings"] = dict(common["settings"])
    return out


# ---------------------------------------------------------------------------
# Ausgabe (nur ASCII, deterministisch; Laufzeiten mit show_times=False ausblendbar)
# ---------------------------------------------------------------------------
def _ascii(text: str) -> str:
    from .cli import to_ascii  # lazy: cli importiert dieses Modul ebenfalls nur lazy

    return to_ascii(text)


def _num(value: Any, fmt: str = "%.2f") -> str:
    """Feste Zahlenformatierung; None/NaN -> "n/a", inf -> "inf", "-0.00" -> "0.00"."""
    if value is None or isinstance(value, bool):
        return "n/a"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(v):
        return "n/a"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    text = fmt % v
    if text.startswith("-") and not any(ch in "123456789" for ch in text):
        text = text[1:]
    return text


def _pct(value: Any, fmt: str = "%.2f") -> str:
    if value is None:
        return "n/a"
    try:
        v = float(value) * 100.0
    except (TypeError, ValueError):
        return str(value)
    s = _num(v, fmt)
    return s if s in ("n/a", "inf", "-inf") else s + " %"


def _int(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return "n/a"
    try:
        return "%d" % int(value)
    except (TypeError, ValueError):
        return str(value)


def _fmt_t(ts: Any) -> str:
    if ts is None:
        return "n/a"
    try:
        return ts.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(ts)


def _fmt_param(v: Any) -> str:
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return "%g" % v
    try:
        import numpy as np

        if isinstance(v, np.integer):
            return str(int(v))
        if isinstance(v, np.floating):
            return "%g" % float(v)
    except Exception:  # pragma: no cover
        pass
    return str(v)


def _fmt_params(p: Any) -> str:
    if not p:
        return "(keine Parameter)"
    return " ".join("%s=%s" % (k, _fmt_param(v)) for k, v in dict(p).items())


def _fmt_days(v: Any) -> str:
    return _num(v, "%.1f")


_W = 14


def _row(label: str, value: str) -> str:
    return "%-*s %s" % (_W, label, value)


def _gate1_lines(g: Any, objective: str, show_times: bool) -> List[str]:
    m = dict(getattr(g, "metrics", None) or {})
    lines = ["--- Gate 1: In-sample-Optimierung auf dem Entwicklungsfenster ---"]
    params = getattr(g, "chosen_params", None)
    lines.append(_row("Wahl", "%s (Plateau-Mitte, nicht die Spitze)" % _fmt_params(params)))
    lines.append(_row("Kennzahlen", "PF %s | Sharpe %s | Trades %s | Gesamtreturn %s | Max-DD %s" % (
        _num(m.get("pf")), _num(m.get("sharpe")), _int(m.get("n_trades")),
        _pct(m.get("total_return")), _pct(m.get("max_drawdown")))))
    obj = m.get("objective") or objective
    lines.append(_row("Ziel", "%s = %s an der Wahl" % (obj, _num(m.get("value_at"), "%.3f"))))
    sw = getattr(g, "sweep", None)
    plateau_ok = getattr(sw, "plateau_ok", None)
    state = "n/a" if plateau_ok is None else ("ok" if plateau_ok else "NICHT ok")
    lines.append(_row("Plateau", "%s | Quote %s | PF > 1 in %s der Zellen" % (
        state, _num(m.get("plateau_ratio")), _pct(m.get("frac_pf_gt_1"), "%.1f"))))
    if getattr(g, "passed", False):
        lines.append(_row("Ergebnis", "BESTANDEN"))
    else:
        lines.append(_row("Ergebnis", "ABGELEHNT - %s" % (str(getattr(g, "reason", "")) or "ohne Grund")))
    if show_times:
        lines.append(_row("Laufzeit", "%s s" % _num(getattr(g, "seconds", None), "%.1f")))
    return lines


def _gate2_lines(g: Any, objective: str, alpha: Any, show_times: bool) -> List[str]:
    m = dict(getattr(g, "metrics", None) or {})
    lines = ["--- Gate 2: Permutationstest (jede Permutation komplett neu optimiert) ---"]
    n_perm = getattr(g, "n_perm", None)
    if n_perm is None:
        n_perm = m.get("n_perm")
    n_done = getattr(g, "n_perm_done", None)
    if n_done is None:
        n_done = m.get("n_perm_done")
    p = getattr(g, "p_value", None)
    if p is None:
        p = m.get("p_value")
    if m.get("alpha") is not None:
        alpha = m.get("alpha")
    early = bool(getattr(g, "early_stopped", False))
    notes = (["untere Schranke"] if early else []) + (
        [] if alpha is None else ["bestanden bei p < %s" % _num(alpha, "%g")])
    from .metrics import format_p
    p_txt = "n/a" if p is None else format_p(p, alpha)
    lines.append(_row("p-Wert", "%s%s%s" % (">= " if early else "", p_txt,
                                            " (%s)" % "; ".join(notes) if notes else "")))
    lines.append(_row("Permutationen", "%s von %s gerechnet | Treffer perm >= real: %s" % (
        _int(n_done), _int(n_perm), _int(m.get("hits")))))
    if early:
        lines.append(_row("", "frueh abgebrochen: p kann alpha nicht mehr unterschreiten"))
    lines.append(_row("Werte (%s)" % objective, "real %s | perm Mittel %s, Std %s, Max %s" % (
        _num(m.get("real"), "%.3f"), _num(m.get("perm_mean"), "%.3f"),
        _num(m.get("perm_std"), "%.3f"), _num(m.get("perm_max"), "%.3f"))))
    if getattr(g, "passed", False):
        lines.append(_row("Ergebnis", "BESTANDEN"))
    else:
        lines.append(_row("Ergebnis", "ABGELEHNT - %s" % (str(getattr(g, "reason", "")) or "ohne Grund")))
    if show_times:
        lines.append(_row("Laufzeit", "%s s" % _num(getattr(g, "seconds", None), "%.1f")))
    return lines


def format_header(cfg: Any, templates: Sequence[str], symbols: Optional[Sequence[str]] = None) -> str:
    """Kopfzeilen eines research-Laufs (Einstellungen, ASCII)."""
    syms = list(symbols if symbols is not None else cfg.data.symbols)
    lines = [
        "=== Research (Gate 1+2): %d Symbol(e) x %d Template(s) ===" % (len(syms), len(templates)),
        _row("Symbole", " ".join(syms)),
        _row("Templates", ", ".join(templates)),
        _row("Daten", "Quelle %s, tf %s" % (cfg.data.source, cfg.data.tf)),
        _row("Ziel", cfg.engine.objective),
        _row("Aufteilung", "Entwicklungsfenster = erste %s Tage (Gate 1+2), Rest = Walk-forward "
                           "(mind. %s Tage, Gate 3+4, Phase 4b)" % (cfg.train_days, cfg.gates.wf_min_days)),
        _row("Gate 2", "%d Permutationen, bestanden bei p < %s, Seed %d, workers %d" % (
            cfg.perm2, _num(cfg.gates.g2_alpha, "%g"), cfg.gates.seed, cfg.workers)),
    ]
    from .config import spec_warnings
    warn = spec_warnings(cfg)
    if warn:
        lines.append("ACHTUNG nicht SPEC-konform: %s - Ergebnisse nur als Demo/Test werten." % "; ".join(warn))
    return _ascii("\n".join(lines))


def format_block(r: ResearchResult, show_times: bool = True) -> str:
    """Block eines Symbols x Templates: Edge, Wer verliert, Split, Gate 1, Gate 2, Urteil."""
    lines = ["=== Research %s | %s | Ziel %s ===" % (r.symbol, r.template, r.objective)]
    lines.append(_row("Edge", r.edge or "n/a"))
    lines.append(_row("Wer verliert", r.who_loses or "n/a"))
    lines.append(_row("Daten", "%s %s, %d Bars, %s .. %s UTC" % (
        r.source or "?", r.tf or "?", r.n_bars, _fmt_t(r.data_start), _fmt_t(r.data_end))))
    s = r.split
    if s is None:
        lines.append(_row("Aufteilung", "nicht moeglich" if r.verdict == VERDICT_INSUFFICIENT else "n/a"))
    else:
        lines.append(_row("Entwicklung", "%s .. %s UTC | %s Tage, %d Bars -> Gate 1+2" % (
            _fmt_t(s.dev_start_time), _fmt_t(s.dev_end_time), _fmt_days(s.dev_days), s.n_dev)))
        lines.append(_row("Walk-forward", "%s .. %s UTC | %s Tage, %d Bars -> Gate 3+4 "
                                          "(Phase 4b, hier nicht gelesen)" % (
            _fmt_t(s.wf_start_time), _fmt_t(s.wf_end_time), _fmt_days(s.wf_days), s.n_wf)))
    if show_times:
        lines.append(_row("Start (UTC)", r.started_utc))
    if r.split is not None and not r.is_error:
        g1 = r.gate(1)
        if g1 is not None:
            lines += _gate1_lines(g1, r.objective, show_times)
        g2 = r.gate(2)
        if g2 is not None:
            lines += _gate2_lines(g2, r.objective, r.settings.get("g2_alpha"), show_times)
        elif g1 is not None and not getattr(g1, "passed", False):
            lines.append("--- Gate 2: nicht ausgefuehrt (Gate 1 abgelehnt; Reihenfolge fest, "
                         "Abbruch beim ersten Durchfall) ---")
    lines.append("--- Urteil ---")
    lines.append(_row("Urteil", r.verdict))
    lines.append(_row("Grund", r.reason or "-"))
    if show_times:
        lines.append(_row("Laufzeit", "%s s (Template gesamt)" % _num(r.seconds, "%.1f")))
    return _ascii("\n".join(line.rstrip() for line in lines))


def format_symbol(results: Sequence[ResearchResult], show_times: bool = True) -> str:
    """Hinweise der Datenquelle (einmal je Symbol) und alle Bloecke in Eingabereihenfolge."""
    parts: List[str] = []
    seen_notes: List[str] = []
    for r in results:
        for note in r.notes:
            if note not in seen_notes:
                seen_notes.append(note)
                parts.append("Hinweis %s: %s" % (r.symbol, note))
    blocks = [format_block(r, show_times=show_times) for r in results]
    text = "\n".join(parts)
    if blocks:
        text = (text + "\n\n" if text else "") + "\n\n".join(blocks)
    return _ascii(text)


def _short_verdict(r: ResearchResult) -> str:
    return "fehler" if r.is_error else r.verdict


def format_summary(results: Sequence[ResearchResult]) -> str:
    """Tabelle Symbol | Template | Urteil | Grund (Eingabereihenfolge, nie nach Ergebnis
    sortiert), Zaehler und Hinweis auf Phase 4b."""
    results = list(results)
    syms = list(dict.fromkeys(r.symbol for r in results))
    tpls = list(dict.fromkeys(r.template for r in results))
    objs = list(dict.fromkeys(r.objective for r in results))
    lines = ["=== Zusammenfassung: %d Kombination(en) (%d Symbol(e) x %d Template(s))%s ===" % (
        len(results), len(syms), len(tpls), (", Ziel %s" % "/".join(objs)) if objs else "")]
    if not results:
        lines.append("Keine Ergebnisse.")
    else:
        head = ("Symbol", "Template", "Urteil", "Grund")
        rows = [(r.symbol, r.template, _short_verdict(r), r.reason or "-") for r in results]
        w = [max(len(head[j]), max(len(row[j]) for row in rows)) for j in range(3)]
        fmt = "%-*s | %-*s | %-*s | %s"
        lines.append(fmt % (w[0], head[0], w[1], head[1], w[2], head[2], head[3]))
        lines.append("%s-+-%s-+-%s-+-%s" % ("-" * w[0], "-" * w[1], "-" * w[2], "-" * 5))
        for row in rows:
            lines.append(fmt % (w[0], row[0], w[1], row[1], w[2], row[2], row[3]))
        n_pass = sum(1 for r in results if r.passed_all)
        n_rej = sum(1 for r in results if r.verdict.startswith("abgelehnt"))
        n_ins = sum(1 for r in results if r.verdict == VERDICT_INSUFFICIENT)
        n_err = sum(1 for r in results if r.is_error)
        lines.append("Bestanden bis Gate 2: %d von %d | abgelehnt: %d | insufficient_data: %d | fehler: %d"
                     % (n_pass, len(results), n_rej, n_ins, n_err))
        lines.append("Hinweis: %d Kombinationen getestet - je mehr Ideen man testet, desto eher "
                     "besteht eine nur durch Zufall (Mehrfachtests)." % len(results))
    lines.append("Hinweis: %s." % PHASE_HINT)
    return _ascii("\n".join(line.rstrip() for line in lines))


def format_research(results: Sequence[ResearchResult], show_times: bool = True) -> str:
    """Kompletter Text: je Symbol (Reihenfolge des ersten Auftretens) die Bloecke, dann
    die Zusammenfassung. show_times=False blendet Laufzeiten und Startzeiten aus
    (dann ist der Text fuer gleiche Eingaben bitgleich, z. B. --workers 1 vs. N)."""
    results = list(results)
    parts: List[str] = []
    for sym in dict.fromkeys(r.symbol for r in results):
        parts.append(format_symbol([r for r in results if r.symbol == sym], show_times=show_times))
    parts.append(format_summary(results))
    return "\n\n".join(parts)
