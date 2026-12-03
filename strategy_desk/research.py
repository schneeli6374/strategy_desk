"""Befehl research: Ideen (Templates) je Symbol durch die 4 Gates schicken (SPEC §6, §13).

Ablauf je Symbol (run_research):

1. Bars laden (data.load_bars; fehlende Daten -> net.DataError an den Aufrufer).
2. Datenaufteilung (split.split_dev_wf): Entwicklungsfenster = erste train_days Tage,
   Rest = Walk-forward-Bereich (mindestens gates.wf_min_days Tage). Zu wenig Daten ->
   je Template ein Ergebnis mit Urteil "insufficient_data" (kein Absturz).
3. Fuer JEDES Template unabhaengig: neue Kopie der vollen Bars (eigener Indikator-Cache)
   und gates.run_gates (Gate 1 -> 2 -> 3 -> 4, Abbruch beim ersten Durchfall). Gate 1 + 2
   sehen dort nur das Entwicklungsfenster (split.dev_bars), Gate 3 + 4 den Walk-forward-
   Bereich. Ein Fehler in einem Template ergibt das Urteil "fehler: ..." und es geht mit
   dem naechsten Template weiter; meldet die Kette selbst zu wenig Daten (z. B. keine
   Walk-forward-Fold moeglich), lautet das Urteil "insufficient_data".
4. OOS-Nutzungszaehler (Modul oos_usage, SPEC §13): jede Idee, die Gate 3 erreicht (also
   die Out-of-sample-Daten benutzt hat, egal ob sie Gate 3/4 besteht), erhoeht sofort den
   dauerhaften Zaehler ihres OOS-Fensters in state/oos_usage.json. Ideen, die schon an
   Gate 1/2 scheitern, Fehler und insufficient_data zaehlen nicht (sie haben kein Urteil
   auf OOS-Daten erzeugt). Am Ende traegt jedes Ergebnis des Symbols den Stand des Zaehlers
   (ResearchResult.oos_usage); ab count > 1 warnt die Ausgabe vor Multiple Testing.
   Eine beschaedigte Zaehler-Datei bricht VOR jeder Rechnung mit klarer Meldung ab
   (oos_usage.OOSUsageError); record_usage=False schaltet das Zaehlen ab (nur fuer Tests).

Grundsatz (SPEC §6/§13): Ideen werden nie anhand von Ergebnissen - schon gar nicht von
OOS-Ergebnissen - gegeneinander ausgewaehlt oder sortiert. Jedes Template wird fuer sich
bewertet; Urteil und Grund haengen nur von der Idee selbst ab (nicht von den anderen
Ideen und nicht vom Zaehlerstand), und die Ausgabe behaelt die Reihenfolge Symbol x
Template aus der Eingabe bei, egal wie die Urteile ausfallen. Der Multiple-Testing-
Hinweis steht getrennt davon (eigener Abschnitt je Symbol und in der Zusammenfassung).

Urteile: "bestanden (alle 4 Gates)", "abgelehnt in Gate N" (N = 1..4),
"insufficient_data", "fehler: <Meldung>". passed_all ist True genau dann, wenn alle 4
Gates bestanden sind.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence

from .split import InsufficientData, Split, split_dev_wf

__all__ = [
    "ResearchResult",
    "VERDICT_PASSED",
    "VERDICT_INSUFFICIENT",
    "VERDICT_ERROR_PREFIX",
    "N_GATES",
    "MAX_FOLD_ROWS",
    "resolve_templates",
    "run_research",
    "format_header",
    "format_block",
    "format_usage",
    "format_symbol",
    "format_summary",
    "format_research",
]

N_GATES = 4
VERDICT_PASSED = "bestanden (alle 4 Gates)"
VERDICT_INSUFFICIENT = "insufficient_data"
VERDICT_ERROR_PREFIX = "fehler: "
MAX_FOLD_ROWS = 12  # Fold-Tabelle in der Ausgabe: hoechstens so viele Zeilen (erste + letzte)


def _verdict_rejected(gate: int) -> str:
    return "abgelehnt in Gate %d" % gate


@dataclass
class ResearchResult:
    """Ergebnis eines Symbols x Templates.

    split: Datenaufteilung (None bei insufficient_data der Aufteilung); gates: Liste der
    GateResult-Objekte in Ausfuehrungsreihenfolge (leer bei insufficient_data/fehler);
    seconds: Laufzeit der Gates fuer dieses Template; started_utc: Startzeit (ISO, UTC).
    Zusatzfelder fuer die Ausgabe: tf, source, n_bars, data_start/data_end (Zeitraum
    der geladenen Daten), notes (Hinweise der Datenquelle), settings (verwendete
    Einstellungen: train_days, wf_min_days, perm2, g2_alpha, perm4, Gate-3/4-Schwellen,
    workers). oos_used: diese Idee hat Gate 3 erreicht (OOS-Daten benutzt, zaehlt im
    OOS-Nutzungszaehler); oos_usage: Stand des Zaehlers (oos_usage.UsageState) fuer das
    OOS-Fenster dieses Symbols nach allen Templates des Laufs, None wenn nicht gezaehlt.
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
    oos_used: bool = False
    oos_usage: Optional[Any] = None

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
    g = cfg.gates
    return {
        "train_days": cfg.train_days,
        "wf_min_days": g.wf_min_days,
        "perm2": cfg.perm2,
        "g2_alpha": g.g2_alpha,
        "wf_step_days": g.wf_step_days,
        "wf_last_fold_min_frac": g.wf_last_fold_min_frac,
        "g3_min_pf": g.g3_min_pf,
        "g3_min_sharpe": g.g3_min_sharpe,
        "g3_min_profitable_folds": g.g3_min_profitable_folds,
        "perm4": cfg.perm4,
        "g4_alpha_short": g.g4_alpha_short,
        "g4_alpha_long": g.g4_alpha_long,
        "g4_long_oos_days": g.g4_long_oos_days,
        "workers": cfg.workers,
    }


def _gate_num(g: Any) -> int:
    try:
        return int(getattr(g, "gate", 0))
    except (TypeError, ValueError):
        return 0


def _p_of(g: Any) -> Any:
    p = getattr(g, "p_value", None)
    if p is None:
        p = (getattr(g, "metrics", None) or {}).get("p_value")
    return p


def _p_text(g: Any) -> str:
    from .metrics import format_p

    p = _p_of(g)
    if p is None:
        return "n/a"
    return format_p(p, (getattr(g, "metrics", None) or {}).get("alpha"))


def _verdict(gate_results: Sequence[Any]):
    """(verdict, reason, passed_all) aus den Gate-Ergebnissen (erster Durchfall zaehlt).

    Bestanden nur, wenn genau die Gates 1, 2, 3, 4 in dieser Reihenfolge gerechnet und
    alle bestanden wurden; eine unvollstaendige Kette ohne Durchfall ist ein Fehler.
    """
    if not gate_results:
        return VERDICT_ERROR_PREFIX + "keine Gate-Ergebnisse", "keine Gate-Ergebnisse", False
    for g in gate_results:
        if not bool(getattr(g, "passed", False)):
            num = _gate_num(g)
            reason = str(getattr(g, "reason", "") or "").strip() or "Gate %d nicht bestanden" % num
            return _verdict_rejected(num), reason, False
    nums = [_gate_num(g) for g in gate_results]
    if nums != list(range(1, N_GATES + 1)):
        text = "Gate-Kette unvollstaendig (ausgefuehrt: Gate %s)" % ", ".join(str(n) for n in nums)
        return VERDICT_ERROR_PREFIX + text, text, False
    g2, g3, g4 = gate_results[1], gate_results[2], gate_results[3]
    m3 = dict(getattr(g3, "metrics", None) or {})
    reason = "alle 4 Gates bestanden (Gate 2: p = %s; Gate 3: WF-PF %s, WF-Sharpe %s, Gesamtreturn %s; " \
             "Gate 4: p = %s)" % (_p_text(g2), _num(m3.get("pf")), _num(m3.get("sharpe")),
                                   _pct(m3.get("total_return")), _p_text(g4))
    return VERDICT_PASSED, reason, True


def _spec_warn(cfg: Any) -> List[str]:
    """SPEC-Abweichungen fuer Gate 2 und Gate 4 (config.spec_warnings + spec_warnings_g4)."""
    from .config import spec_warnings, spec_warnings_g4

    return list(spec_warnings(cfg)) + list(spec_warnings_g4(cfg))


def _fresh_bars(bars: Any) -> Any:
    """Neue Kopie der vollen Bars (tiefe Kopie, eigener leerer Indikator-Cache).

    Gleiche Klasse wie die Eingabe (data.Bars), symbol/tf/source uebernommen,
    meta = Kopie mit role "full"; das Original (und sein Cache) bleibt unberuehrt.
    """
    meta = dict(getattr(bars, "meta", None) or {})
    meta["role"] = "full"
    return type(bars)(bars.df.copy(deep=True), bars.symbol, bars.tf, bars.source, meta=meta)


def run_research(
    symbol: str,
    cfg: Any,
    bars: Any = None,
    progress: Any = None,
    *,
    log: Optional[Callable[[str], None]] = None,
    record_usage: bool = True,
    templates: Optional[Sequence[Any]] = None,
) -> List[ResearchResult]:
    """Gate 1 -> 4 fuer alle gewaehlten Templates auf einem Symbol (Ablauf: Modul-Docstring).

    bars: fertige Bars (sonst data.load_bars(symbol, cfg); Ladefehler -> DataError).
    progress: wird unveraendert an gates.run_gates weitergegeben (None = Standard-
    Fortschritt auf stderr, False = aus). log: optionaler Callback fuer Statuszeilen je
    Template (z. B. cli.err). record_usage: OOS-Nutzung in <state>/oos_usage.json zaehlen
    (Standard; False nur fuer Tests). Rueckgabe: ein ResearchResult je Template, in der
    Reihenfolge von resolve_templates(cfg). Unbekanntes Template -> ValueError (vor dem
    Laden); beschaedigte Zaehler-Datei -> oos_usage.OOSUsageError (vor jeder Rechnung).
    templates: optional fertige Template-Objekte (z. B. ideas.idea_template fuer den
    Nachtlauf); dann genau diese in dieser Reihenfolge statt resolve_templates(cfg).
    """
    from . import oos_usage, strategies

    if templates is not None:
        templates = list(templates)
        if not templates:
            raise ValueError("run_research: templates ist leer")
    else:
        templates = [strategies.get(n) for n in resolve_templates(cfg)]
    objective = cfg.engine.objective
    if bars is None:
        from . import data, registry

        registry.require_tradable(symbol, cfg)  # SPEC §2; fehlt -> DataError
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

    usage_file = oos_usage.usage_path(cfg) if record_usage else None
    key = oos_usage.split_key(bars, split)
    if usage_file is not None:
        oos_usage.load_usage(usage_file)  # beschaedigt -> Abbruch, bevor gerechnet wird

    from . import gates  # lazy: Gate-Modul erst laden, wenn wirklich gerechnet wird

    results: List[ResearchResult] = []
    for i, tpl in enumerate(templates):
        started = _utc_now()
        t0 = time.perf_counter()
        tag = "[%s %d/%d] %s" % (sym, i + 1, len(templates), tpl.name)
        if log is not None:
            log("%s: Gate 1+2 auf dem Entwicklungsfenster (%d Bars), Gate 3+4 auf dem Walk-forward-"
                "Bereich (%d Bars) ..." % (tag, split.n_dev, split.n_wf))
        counted = {"done": False}

        def _on_oos(_tpl_name: str = tpl.name, _counted: Dict[str, bool] = counted) -> None:
            # SPEC §13: zaehlen, BEVOR Gate 3 den OOS-Bereich liest - auch wenn Gate 3/4
            # danach mit Fehler oder Strg+C abbrechen; Schreibfehler -> Abbruch
            if not _counted["done"]:
                _counted["done"] = True
                if usage_file is not None:
                    oos_usage.record(usage_file, key, _tpl_name)

        try:
            full = _fresh_bars(bars)  # je Template neu: eigener Cache, keine Abhaengigkeit
            try:
                raw = gates.run_gates(full, split, tpl, cfg, progress=progress, on_oos=_on_oos)
            except TypeError as exc:  # aeltere/gefakte run_gates ohne on_oos
                if "on_oos" not in str(exc):
                    raise
                raw = gates.run_gates(full, split, tpl, cfg, progress=progress)
            gate_results = list(raw)
            verdict, reason, passed = _verdict(gate_results)
            if passed:
                warn = _spec_warn(cfg)
                if warn:
                    reason += " | ACHTUNG nicht SPEC-konform: " + "; ".join(warn)
        except InsufficientData as exc:  # z. B. keine Walk-forward-Fold moeglich
            gate_results = list(getattr(exc, "partial_results", None) or [])
            verdict, reason, passed = VERDICT_INSUFFICIENT, str(exc), False
        except Exception as exc:  # ein kaputtes Template stoppt den Lauf nicht
            gate_results = list(getattr(exc, "partial_results", None) or [])  # fertige Gates behalten
            text = _exc_text(exc)
            verdict, reason, passed = VERDICT_ERROR_PREFIX + text, text, False
        # Fallback fuer run_gates ohne on_oos (Fakes): nach Ergebnis zaehlen
        if not counted["done"] and any(_gate_num(g) >= 3 for g in gate_results):
            _on_oos()
        oos_used = bool(counted["done"])
        seconds = time.perf_counter() - t0
        if log is not None:
            log("%s: %s (%.1f s)" % (tag, verdict, seconds))
        results.append(ResearchResult(
            symbol=sym, template=tpl.name, objective=objective, split=split, gates=gate_results,
            passed_all=passed, verdict=verdict, reason=reason, edge=tpl.edge,
            who_loses=tpl.who_loses, started_utc=started, seconds=seconds, oos_used=oos_used,
            **_copy_common(common),
        ))
    if usage_file is not None:
        state = oos_usage.lookup(usage_file, key)
        for r in results:
            r.oos_usage = state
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


def _g(value: Any) -> str:
    return _num(value, "%g")


_W = 14


def _row(label: str, value: str) -> str:
    return "%-*s %s" % (_W, label, value)


def _result_lines(g: Any, show_times: bool) -> List[str]:
    lines: List[str] = []
    if getattr(g, "passed", False):
        lines.append(_row("Ergebnis", "BESTANDEN"))
    else:
        lines.append(_row("Ergebnis", "ABGELEHNT - %s" % (str(getattr(g, "reason", "")) or "ohne Grund")))
    if show_times:
        lines.append(_row("Laufzeit", "%s s" % _num(getattr(g, "seconds", None), "%.1f")))
    return lines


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
    return lines + _result_lines(g, show_times)


def _perm_lines(g: Any, title: str, objective: str, alpha: Any, alpha_note: str,
                show_times: bool, what: str = "real") -> List[str]:
    """Gemeinsame Zeilen fuer Gate 2 und Gate 4 (p-Wert, Permutationen, Werte, Ergebnis)."""
    m = dict(getattr(g, "metrics", None) or {})
    lines = [title]
    n_perm = getattr(g, "n_perm", None)
    if n_perm is None:
        n_perm = m.get("n_perm")
    n_done = getattr(g, "n_perm_done", None)
    if n_done is None:
        n_done = m.get("n_perm_done")
    p = _p_of(g)
    if m.get("alpha") is not None:
        alpha = m.get("alpha")
    early = bool(getattr(g, "early_stopped", False))
    notes = (["untere Schranke"] if early else []) + (
        [] if alpha is None else ["bestanden bei p < %s" % _g(alpha)])
    from .metrics import format_p
    if p is None:
        p_txt = "n/a"
        notes.insert(0, "nicht gerechnet")
    else:
        p_txt = ("%s%s" % (">= " if early else "", format_p(p, alpha)))
    lines.append(_row("p-Wert", "%s%s" % (p_txt, " (%s)" % "; ".join(notes) if notes else "")))
    if alpha_note:
        lines.append(_row("alpha", alpha_note))
    lines.append(_row("Permutationen", "%s von %s gerechnet | Treffer perm >= real: %s" % (
        _int(n_done), _int(n_perm), _int(m.get("hits")))))
    if early:
        lines.append(_row("", "frueh abgebrochen: p kann alpha nicht mehr unterschreiten"))
    lines.append(_row("Werte (%s)" % (m.get("objective") or objective), "%s %s | perm Mittel %s, Std %s, Max %s" % (
        what, _num(m.get("real"), "%.3f"), _num(m.get("perm_mean"), "%.3f"),
        _num(m.get("perm_std"), "%.3f"), _num(m.get("perm_max"), "%.3f"))))
    return lines + _result_lines(g, show_times)


def _gate2_lines(g: Any, objective: str, alpha: Any, show_times: bool) -> List[str]:
    return _perm_lines(g, "--- Gate 2: Permutationstest (jede Permutation komplett neu optimiert) ---",
                       objective, alpha, "", show_times)


def _fold_table(wf: Any) -> List[str]:
    """Fold-Tabelle aus walkforward.format_folds (bei vielen Folds gekuerzt), eingerueckt."""
    try:
        from . import walkforward

        try:
            text = walkforward.format_folds(wf, max_rows=MAX_FOLD_ROWS)
        except TypeError:  # aeltere Signatur ohne max_rows
            text = walkforward.format_folds(wf)
    except Exception as exc:  # Ausgabe darf nie am Tabellenformat scheitern
        return ["  (Fold-Tabelle nicht verfuegbar: %s)" % _exc_text(exc)]
    return ["  " + line if line else line for line in str(text).splitlines()]


def _gate3_lines(g: Any, r: "ResearchResult", show_times: bool) -> List[str]:
    m = dict(getattr(g, "metrics", None) or {})
    st = r.settings
    wf = getattr(g, "wf", None)
    train = m.get("train_days", st.get("train_days"))
    step = m.get("wf_step_days", st.get("wf_step_days"))
    lines = ["--- Gate 3: Walk-forward (auf den letzten %s Tagen optimieren, %s Tage handeln, neu optimieren, "
             "weiterrollen) ---" % (_g(train), _g(step))]
    folds = list(getattr(wf, "folds", None) or [])
    n_folds = m.get("n_folds", len(folds) if wf is not None else None)
    times = getattr(wf, "oos_times", None)
    span = "n/a"
    if times is not None and len(times):
        span = "%s .. %s UTC" % (_fmt_t(times[0]), _fmt_t(times[-1]))
    oos_days = m.get("oos_days", getattr(wf, "oos_days", None))
    dropped = m.get("dropped_last", getattr(wf, "dropped_last", None))
    if dropped is None:
        drop_txt = "letzte Fold: n/a"
    elif dropped:
        drop_txt = "letzte Fold verworfen (< %s der Schrittlaenge, zaehlt nicht als OOS)" % (
            _frac_txt(st.get("wf_last_fold_min_frac")))
    else:
        drop_txt = "letzte Fold behalten"
    lines.append(_row("Folds", "%s | OOS %s, %s Tage | %s" % (_int(n_folds), span, _fmt_days(oos_days), drop_txt)))
    lines.append(_row("Kennzahlen", "WF-PF %s | WF-Sharpe %s | Gesamtreturn %s | Max-DD %s | Trades %s" % (
        _num(m.get("pf")), _num(m.get("sharpe")), _pct(m.get("total_return")),
        _pct(m.get("max_drawdown")), _int(m.get("n_trades")))))
    obj = m.get("objective") or r.objective
    lines.append(_row("Ziel", "%s = %s (OOS-Returns aneinandergehaengt; realer Wert fuer Gate 4)" % (
        obj, _num(m.get("value", getattr(wf, "value", None)), "%.3f"))))
    n_prof = m.get("n_profitable_folds")
    if n_prof is None and folds:
        n_prof = sum(1 for f in folds if getattr(f, "profitable", False))
    lines.append(_row("Profit. Folds", "%s von %s (%s; Minimum %s)" % (
        _int(n_prof), _int(n_folds), _pct(m.get("profitable_folds_frac"), "%.1f"),
        _pct(m.get("g3_min_profitable_folds", st.get("g3_min_profitable_folds")), "%.0f"))))
    plateau = m.get("n_folds_plateau_ok")
    extra = "" if plateau is None else "; Plateau ok in %s von %s Folds" % (_int(plateau), _int(n_folds))
    lines.append(_row("Letzte Wahl", "%s (Plateau-Mitte der letzten Fold%s)" % (
        _fmt_params(getattr(g, "chosen_params", None)), extra)))
    lines.append(_row("Schwellen", "WF-PF >= %s, WF-Sharpe >= %s, Gesamtreturn > 0, profitable Folds >= %s" % (
        _num(m.get("g3_min_pf", st.get("g3_min_pf"))), _num(m.get("g3_min_sharpe", st.get("g3_min_sharpe"))),
        _pct(m.get("g3_min_profitable_folds", st.get("g3_min_profitable_folds")), "%.0f"))))
    if wf is not None and folds:
        lines.append("Folds (Parameter je Fold nur auf Daten vor ihrem OOS-Bereich gewaehlt):")
        lines += _fold_table(wf)
    return lines + _result_lines(g, show_times)


def _frac_txt(v: Any) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "n/a"
    if abs(f - 1.0 / 3.0) < 1e-12:
        return "1/3"
    return _pct(f, "%.0f")


def _gate4_lines(g: Any, r: "ResearchResult", show_times: bool) -> List[str]:
    m = dict(getattr(g, "metrics", None) or {})
    st = r.settings
    alpha = m.get("alpha")
    oos_days = m.get("oos_days")
    long_days = m.get("long_oos_days", st.get("g4_long_oos_days"))
    note = ""
    if alpha is not None and oos_days is not None and long_days is not None:
        try:
            short = float(oos_days) < float(long_days)
        except (TypeError, ValueError):
            short = None
        if short is True:
            note = "%s, weil OOS %s Tage < %s Tage (ab %s Tagen: %s)" % (
                _g(alpha), _fmt_days(oos_days), _g(long_days), _g(long_days), _g(st.get("g4_alpha_long")))
        elif short is False:
            note = "%s, weil OOS %s Tage >= %s Tage" % (_g(alpha), _fmt_days(oos_days), _g(long_days))
    title = ("--- Gate 4: Walk-forward-Permutation (nur Daten nach dem ersten Fenster permutiert, "
             "auf jeder Version kompletter Walk-forward) ---")
    return _perm_lines(g, title, r.objective, alpha, note, show_times, what="real (WF)")


def _not_run_line(last: Any) -> Optional[str]:
    """Hinweis auf nicht ausgefuehrte Gates nach dem ersten Durchfall."""
    if getattr(last, "passed", False):
        return None
    num = _gate_num(last)
    if not 1 <= num < N_GATES:
        return None
    nxt = num + 1
    rng = "Gate 4" if nxt == 4 else ("Gate 3+4" if nxt == 3 else "Gate %d-4" % nxt)
    text = "--- %s: nicht ausgefuehrt (Gate %d abgelehnt; Reihenfolge fest, Abbruch beim ersten Durchfall" % (
        rng, num)
    if num < 3:
        text += "; Walk-forward-Bereich (OOS) nicht bewertet"
    return text + ") ---"


def format_header(cfg: Any, templates: Sequence[str], symbols: Optional[Sequence[str]] = None) -> str:
    """Kopfzeilen eines research-Laufs (Einstellungen, SPEC-Warnungen Gate 2 + 4, ASCII)."""
    syms = list(symbols if symbols is not None else cfg.data.symbols)
    g = cfg.gates
    lines = [
        "=== Research (Gate 1-4): %d Symbol(e) x %d Template(s) ===" % (len(syms), len(templates)),
        _row("Symbole", " ".join(syms)),
        _row("Templates", ", ".join(templates)),
        _row("Daten", "Quelle %s, tf %s" % (cfg.data.source, cfg.data.tf)),
        _row("Ziel", cfg.engine.objective),
        _row("Aufteilung", "Entwicklungsfenster = erste %s Tage (Gate 1+2), Rest = Walk-forward-Bereich "
                           "(mind. %s Tage, Gate 3+4)" % (cfg.train_days, g.wf_min_days)),
        _row("Gate 1", "PF >= %s, Sharpe >= %s, >= %d Trades, Plateau ok, nicht verdaechtig perfekt "
                       "(PF <= %s, Sharpe <= %s)" % (
                           _num(g.g1_min_pf), _num(g.g1_min_sharpe), int(g.g1_min_trades),
                           _num(g.g1_max_pf), _num(g.g1_max_sharpe))),
        _row("Gate 2", "%d Permutationen, bestanden bei p < %s, Seed %d, workers %d" % (
            cfg.perm2, _g(g.g2_alpha), g.seed, cfg.workers)),
        _row("Gate 3", "Training letzte %s Tage, %s Tage handeln, neu optimieren; bestanden bei WF-PF >= %s, "
                       "WF-Sharpe >= %s, Gesamtreturn > 0, >= %s profitable Folds" % (
                           cfg.train_days, _g(g.wf_step_days), _num(g.g3_min_pf), _num(g.g3_min_sharpe),
                           _pct(g.g3_min_profitable_folds, "%.0f"))),
        _row("Gate 4", "%d Permutationen ab Walk-forward-Start (je Version kompletter Walk-forward), "
                       "bestanden bei p < %s (OOS < %s Tage) bzw. p < %s, Seed %d, workers %d" % (
                           cfg.perm4, _g(g.g4_alpha_short), _g(g.g4_long_oos_days), _g(g.g4_alpha_long),
                           g.seed4, cfg.workers)),
        _row("Hinweis", "Gate 4 ist langsam (je Permutation ein kompletter Walk-forward) - lange Laeufe "
                        "vor dem Schlafen starten."),
    ]
    warn = _spec_warn(cfg)
    if warn:
        lines.append("ACHTUNG nicht SPEC-konform: %s - Ergebnisse nur als Demo/Test werten." % "; ".join(warn))
    return _ascii("\n".join(lines))


def format_block(r: ResearchResult, show_times: bool = True) -> str:
    """Block eines Symbols x Templates: Edge, Wer verliert, Split, Gate 1-4, Urteil."""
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
        lines.append(_row("Walk-forward", "%s .. %s UTC | %s Tage, %d Bars -> Gate 3+4 (OOS)" % (
            _fmt_t(s.wf_start_time), _fmt_t(s.wf_end_time), _fmt_days(s.wf_days), s.n_wf)))
    if show_times:
        lines.append(_row("Start (UTC)", r.started_utc))
    if r.split is not None and r.gates:
        for g in r.gates:
            num = _gate_num(g)
            if num == 1:
                lines += _gate1_lines(g, r.objective, show_times)
            elif num == 2:
                lines += _gate2_lines(g, r.objective, r.settings.get("g2_alpha"), show_times)
            elif num == 3:
                lines += _gate3_lines(g, r, show_times)
            elif num == 4:
                lines += _gate4_lines(g, r, show_times)
        not_run = _not_run_line(r.gates[-1])
        if not_run:
            lines.append(not_run)
    lines.append("--- Urteil ---")
    lines.append(_row("Urteil", r.verdict))
    lines.append(_row("Grund", r.reason or "-"))
    if r.split is not None and not r.is_error and r.verdict != VERDICT_INSUFFICIENT:
        lines.append(_row("OOS benutzt", "ja (Gate 3 erreicht, zaehlt im OOS-Nutzungszaehler)" if r.oos_used
                          else "nein (Walk-forward-Bereich nicht bewertet)"))
    if r.passed_all:
        from .oos_usage import warning_lines

        for w in warning_lines(r.oos_usage):
            lines.append(_row("Mehrfachtest", w))
    if show_times:
        lines.append(_row("Laufzeit", "%s s (Template gesamt)" % _num(r.seconds, "%.1f")))
    return _ascii("\n".join(line.rstrip() for line in lines))


def format_usage(results: Sequence[ResearchResult], show_times: bool = True) -> str:
    """Abschnitt OOS-Nutzung eines Symbols (Stand des Zaehlers, Warnung ab count > 1).

    Leerer Text, wenn fuer diese Ergebnisse nicht gezaehlt wurde (insufficient_data der
    Aufteilung oder record_usage=False). show_times=False blendet die Zeitstempel der
    ersten/letzten Bewertung aus.
    """
    from .oos_usage import warning_lines

    results = list(results)
    state = next((r.oos_usage for r in results if r.oos_usage is not None), None)
    if state is None:
        return ""
    sym = results[0].symbol
    lines = ["--- OOS-Nutzung %s (Multiple Testing, SPEC 13) ---" % sym]
    lines.append(_row("Fenster", "%s %s %s, OOS %s .. %s" % (
        state.source, state.symbol, state.tf, state.wf_start, state.wf_end)))
    tpl = ", ".join(state.templates) if state.templates else "-"
    lines.append(_row("Bewertet", "%d Idee(n) insgesamt auf diesem Fenster (%s)" % (state.count, tpl)))
    if show_times and state.first_utc:
        lines.append(_row("Zeitraum", "erste Bewertung %s, letzte %s" % (state.first_utc, state.last_utc)))
    n_used = sum(1 for r in results if r.oos_used)
    lines.append(_row("Dieser Lauf", "%d von %d Idee(n) auf OOS bewertet (Gate 3 erreicht)" % (n_used, len(results))))
    warn = warning_lines(state)
    lines += warn
    if warn:
        lines.append(_row("Hinweis", "Je mehr Ideen auf denselben ungesehenen Daten bewertet werden, desto eher "
                                     "besteht eine nur durch Zufall; benutzte OOS-Daten werden nicht wieder frisch."))
    return _ascii("\n".join(line.rstrip() for line in lines))


def format_symbol(results: Sequence[ResearchResult], show_times: bool = True) -> str:
    """Hinweise der Datenquelle (einmal je Symbol), alle Bloecke in Eingabereihenfolge und
    der Abschnitt OOS-Nutzung."""
    results = list(results)
    parts: List[str] = []
    seen_notes: List[str] = []
    for r in results:
        for note in r.notes:
            if note not in seen_notes:
                seen_notes.append(note)
                parts.append("Hinweis %s: %s" % (r.symbol, note))
    blocks = [format_block(r, show_times=show_times) for r in results]
    usage = format_usage(results, show_times=show_times)
    if usage:
        blocks.append(usage)
    text = "\n".join(parts)
    if blocks:
        text = (text + "\n\n" if text else "") + "\n\n".join(blocks)
    return _ascii(text)


def _short_verdict(r: ResearchResult) -> str:
    return "fehler" if r.is_error else r.verdict


def format_summary(results: Sequence[ResearchResult]) -> str:
    """Tabelle Symbol | Template | Urteil | Grund (Eingabereihenfolge, nie nach Ergebnis
    sortiert), Zaehler je Urteil, Anzahl Ideen in diesem Lauf und davon auf OOS bewertet,
    Multiple-Testing-Warnungen je Symbol."""
    from .oos_usage import warning_lines

    results = list(results)
    syms = list(dict.fromkeys(r.symbol for r in results))
    tpls = list(dict.fromkeys(r.template for r in results))
    objs = list(dict.fromkeys(r.objective for r in results))
    lines = ["=== Zusammenfassung: %d Idee(n) (%d Symbol(e) x %d Template(s))%s ===" % (
        len(results), len(syms), len(tpls), (", Ziel %s" % "/".join(objs)) if objs else "")]
    if not results:
        lines.append("Keine Ergebnisse.")
        return _ascii("\n".join(lines))
    head = ("Symbol", "Template", "Urteil", "Grund")
    rows = [(r.symbol, r.template, _short_verdict(r), r.reason or "-") for r in results]
    w = [max(len(head[j]), max(len(row[j]) for row in rows)) for j in range(3)]
    fmt = "%-*s | %-*s | %-*s | %s"
    lines.append(fmt % (w[0], head[0], w[1], head[1], w[2], head[2], head[3]))
    lines.append("%s-+-%s-+-%s-+-%s" % ("-" * w[0], "-" * w[1], "-" * w[2], "-" * 5))
    for row in rows:
        lines.append(fmt % (w[0], row[0], w[1], row[1], w[2], row[2], row[3]))
    n_pass = sum(1 for r in results if r.passed_all)
    by_gate = [sum(1 for r in results if r.verdict == _verdict_rejected(k)) for k in range(1, N_GATES + 1)]
    n_rej = sum(1 for r in results if r.verdict.startswith("abgelehnt"))
    n_ins = sum(1 for r in results if r.verdict == VERDICT_INSUFFICIENT)
    n_err = sum(1 for r in results if r.is_error)
    lines.append("Bestanden (alle 4 Gates): %d von %d | abgelehnt: %d (%s) | insufficient_data: %d | fehler: %d" % (
        n_pass, len(results), n_rej, ", ".join("Gate %d: %d" % (k + 1, c) for k, c in enumerate(by_gate)),
        n_ins, n_err))
    n_oos = sum(1 for r in results if r.oos_used)
    lines.append("Ideen in diesem Lauf: %d (alle Symbol x Template) | davon auf OOS bewertet (Gate 3 erreicht): %d"
                 % (len(results), n_oos))
    for sym in syms:
        state = next((r.oos_usage for r in results if r.symbol == sym and r.oos_usage is not None), None)
        if state is not None:
            lines += warning_lines(state, label="%s %s %s" % (sym, state.source, state.tf))
    lines.append("Hinweis: je mehr Ideen man testet, desto eher besteht eine nur durch Zufall (Mehrfachtests) - "
                 "Ueberlebende auf mehrfach benutzten OOS-Daten mit Vorsicht werten.")
    return _ascii("\n".join(line.rstrip() for line in lines))


def format_research(results: Sequence[ResearchResult], show_times: bool = True) -> str:
    """Kompletter Text: je Symbol (Reihenfolge des ersten Auftretens) die Bloecke und die
    OOS-Nutzung, dann die Zusammenfassung. show_times=False blendet Laufzeiten, Start- und
    Bewertungszeiten aus (dann ist der Text fuer gleiche Eingaben bitgleich, z. B.
    --workers 1 vs. N bei gleichem Zaehlerstand)."""
    results = list(results)
    parts: List[str] = []
    for sym in dict.fromkeys(r.symbol for r in results):
        parts.append(format_symbol([r for r in results if r.symbol == sym], show_times=show_times))
    parts.append(format_summary(results))
    return "\n\n".join(parts)
