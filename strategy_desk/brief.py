"""Morgen-Brief brief.md (SPEC §7): Ueberlebende, Ablehnungen mit Grund, genau eine Entscheidung.

Arbeitet nur auf den JSON-Dicts aus results.jsonl (Schema v1, siehe report.py): ein
run-Dict und die idea-Dicts dieses Laufs in Lauf-Reihenfolge. Damit ist der Brief aus
einer vorhandenen results.jsonl jederzeit byte-identisch neu erzeugbar (keine Uhrzeit,
kein Zufall, keine Python-Objekte).

Aufbau: Kopf (Datum, Lauf-ID, Symbole/Templates, SPEC-Warnungen), "## Ueberlebende",
"## Abgelehnt" (je Idee eine Zeile: Symbol | Template | Gate | Grund), "## Hinweise"
(Multiple Testing, insufficient_data, Fehler, Datenhinweise) und am Ende
"## Deine Entscheidung" mit genau einem Spiegelstrich. Die Entscheidung ist regelbasiert
(decision()) und waehlt nie nach OOS-Ergebnis aus: bei mehreren Ueberlebenden wird die
erste in Lauf-Reihenfolge genannt.

Fehlende Werte erscheinen als "n/a", nie als 0 (SPEC §0).
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

VERDICT_PASSED = "bestanden (alle 4 Gates)"
VERDICT_INSUFFICIENT = "insufficient_data"
VERDICT_ERROR_PREFIX = "fehler: "
DECISION_HEADING = "## Deine Entscheidung"
NA = "n/a"


# ---------------------------------------------------------------------------
# Kleine Helfer (nur Dicts, robuste Formatierung)
# ---------------------------------------------------------------------------
def _one_line(value: Any) -> str:
    """Text auf eine Zeile bringen (Zeilenumbrueche/Mehrfach-Leerzeichen -> ein Leerzeichen)."""
    return re.sub(r"\s+", " ", str(value if value is not None else "")).strip()


def _free_text(value: Any) -> str:
    """Freitext (z. B. Edge/Wer verliert aus der Ideen-API) einzeilig und mit maskiertem
    HTML (& < > -> &amp; &lt; &gt;), damit kein Markup aus fremdem Text im Brief landet."""
    return _one_line(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _is_num(v: Any) -> bool:
    if isinstance(v, bool) or v is None:
        return False
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _num(v: Any, fmt: str = "%.2f") -> str:
    return fmt % float(v) if _is_num(v) else NA


def _pct(v: Any) -> str:
    return "%.2f %%" % (100.0 * float(v)) if _is_num(v) else NA


def _p(v: Any, alpha: Any) -> str:
    if not _is_num(v):
        return NA
    from .metrics import format_p

    a = float(alpha) if _is_num(alpha) else None
    text = "p = %s" % format_p(float(v), a)
    if a is not None:
        text += " (alpha %g)" % a
    return text


def _param_value(v: Any) -> str:
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    if isinstance(v, float):
        return "%g" % v
    return _one_line(v)


def _params(p: Any) -> str:
    if not isinstance(p, dict) or not p:
        return NA
    return ", ".join("%s=%s" % (k, _param_value(p[k])) for k in sorted(p))


def _gates(idea: Dict[str, Any]) -> List[Dict[str, Any]]:
    g = idea.get("gates")
    return [x for x in g if isinstance(x, dict)] if isinstance(g, list) else []


def _gate(idea: Dict[str, Any], number: int) -> Optional[Dict[str, Any]]:
    for g in _gates(idea):
        if g.get("gate") == number:
            return g
    return None


def _metrics(g: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    m = g.get("metrics") if g else None
    return m if isinstance(m, dict) else {}


def _verdict(idea: Dict[str, Any]) -> str:
    return _one_line(idea.get("verdict"))


def is_survivor(idea: Dict[str, Any]) -> bool:
    return idea.get("passed_all") is True and _verdict(idea) == VERDICT_PASSED


def is_error(idea: Dict[str, Any]) -> bool:
    return _verdict(idea).startswith(VERDICT_ERROR_PREFIX.strip())


def is_insufficient(idea: Dict[str, Any]) -> bool:
    return _verdict(idea) == VERDICT_INSUFFICIENT


def _name(idea: Dict[str, Any]) -> str:
    return "%s auf %s" % (_one_line(idea.get("template")) or NA, _one_line(idea.get("symbol")) or NA)


def _failed_gate(idea: Dict[str, Any]) -> str:
    for g in _gates(idea):
        if g.get("passed") is not True:
            return "Gate %s" % _one_line(g.get("gate"))
    m = re.search(r"Gate (\d+)", _verdict(idea))
    return "Gate %s" % m.group(1) if m else NA


def _list(value: Any) -> List[str]:
    if not isinstance(value, (list, tuple)):
        return []
    return [_one_line(v) for v in value if _one_line(v)]


def _date(run: Dict[str, Any]) -> str:
    s = _one_line(run.get("started_utc"))
    if re.match(r"^\d{4}-\d{2}-\d{2}", s):
        return s[:10]
    rid = _one_line(run.get("run_id"))
    m = re.match(r"^(\d{4})(\d{2})(\d{2})T", rid)
    return "%s-%s-%s" % m.groups() if m else NA


# ---------------------------------------------------------------------------
# Entscheidung (regelbasiert, deterministisch)
# ---------------------------------------------------------------------------
def decision(run: Dict[str, Any], ideas: Sequence[Dict[str, Any]]) -> str:
    """Genau ein Satz fuer den Nutzer (ohne Spiegelstrich, ohne Zeilenumbruch).

    Regeln (Vertrag Phase 5): Ueberlebende ohne SPEC-Warnung -> erste Ueberlebende in
    Lauf-Reihenfolge pruefen (weitere nur aufgezaehlt, nie nach OOS sortiert);
    Ueberlebende mit SPEC-Warnung -> Lauf mit vollen Einstellungen wiederholen;
    keine Ueberlebende -> bei Fehlern/insufficient_data "Daten/Fehler pruefen", sonst
    "Nichts zu tun".
    """
    survivors = [i for i in ideas if is_survivor(i)]
    warnings = _list(run.get("spec_warnings"))
    if survivors and not warnings:
        first = survivors[0]
        more = ""
        if len(survivors) > 1:
            more = " (weitere: %s)" % ", ".join(_name(i) for i in survivors[1:])
        return ("Pruefe %s auf %s%s und verfolge es im Paper-Trading "
                "(python -m strategy_desk status)." % (_one_line(first.get("template")) or NA,
                                                  _one_line(first.get("symbol")) or NA, more))
    if survivors:
        return ("Lauf war nicht SPEC-konform (%s): mit vollen Einstellungen wiederholen, "
                "bevor du etwas entscheidest." % "; ".join(warnings))
    errors = [i for i in ideas if is_error(i)]
    insufficient = [i for i in ideas if is_insufficient(i)]
    failed_symbols = _list(run.get("failed_symbols"))
    if errors or insufficient or failed_symbols:
        parts = []
        if failed_symbols:
            parts.append("Laden fehlgeschlagen fuer %s" % ", ".join(failed_symbols))
        if errors:
            parts.append("%d Idee(n) mit Fehler (%s)" % (len(errors), ", ".join(_name(i) for i in errors)))
        if insufficient:
            parts.append("%d Idee(n) mit insufficient_data (%s)"
                         % (len(insufficient), ", ".join(_name(i) for i in insufficient)))
        return "Daten/Fehler pruefen: %s." % "; ".join(parts)
    return "Nichts zu tun - keine Idee hat alle 4 Gates bestanden. Neue Ideen testen oder abwarten."


# ---------------------------------------------------------------------------
# Abschnitte
# ---------------------------------------------------------------------------
def _header(run: Dict[str, Any], ideas: Sequence[Dict[str, Any]]) -> List[str]:
    symbols = _list(run.get("symbols")) or sorted({_one_line(i.get("symbol")) for i in ideas} - {""})
    templates = _list(run.get("templates"))
    if not templates:
        seen: List[str] = []
        for i in ideas:
            t = _one_line(i.get("template"))
            if t and t not in seen:
                seen.append(t)
        templates = seen
    settings = run.get("settings") if isinstance(run.get("settings"), dict) else {}
    lines = [
        "# Morgen-Brief %s" % _date(run),
        "",
        "Kein Finanzrat - Forschungsergebnis auf historischen Daten, keine Handelsempfehlung.",
        "",
        "- Lauf: %s (Start %s, Ende %s)" % (_one_line(run.get("run_id")) or NA,
                                           _one_line(run.get("started_utc")) or NA,
                                           _one_line(run.get("finished_utc")) or NA),
        "- Symbole: %s | Templates: %s" % (", ".join(symbols) or NA, ", ".join(templates) or NA),
        "- Daten: %s, Timeframe %s | Ziel %s | perm2 %s, perm4 %s, train_days %s" % (
            _one_line(run.get("source")) or NA, _one_line(run.get("tf")) or NA,
            _one_line(settings.get("objective")) or NA, _one_line(settings.get("perm2")) or NA,
            _one_line(settings.get("perm4")) or NA, _one_line(settings.get("train_days")) or NA),
    ]
    warnings = _list(run.get("spec_warnings"))
    if warnings:
        lines.append("- SPEC-Warnungen (Lauf nicht SPEC-konform): %s" % "; ".join(warnings))
    else:
        lines.append("- SPEC-Warnungen: keine")
    return lines


def _survivor_lines(idea: Dict[str, Any], k: int) -> List[str]:
    g1, g2, g3, g4 = (_gate(idea, n) for n in (1, 2, 3, 4))
    m3 = _metrics(g3)
    n_prof, n_folds = m3.get("n_profitable_folds"), m3.get("n_folds")
    folds = "%s/%s" % (_num(n_prof, "%d"), _num(n_folds, "%d")) if _is_num(n_prof) and _is_num(n_folds) else NA
    return [
        "### %d. %s" % (k, _name(idea)),
        "",
        "- Edge: %s" % (_free_text(idea.get("edge")) or NA),
        "- Wer verliert: %s" % (_free_text(idea.get("who_loses")) or NA),
        "- Parameter: aktuell (letzte WF-Fold) %s; Entwicklungsfenster (Gate 1) %s"
        % (_params(g3.get("chosen_params") if g3 else None), _params(g1.get("chosen_params") if g1 else None)),
        "- p-Werte: Gate 2 %s; Gate 4 %s" % (_p(g2.get("p_value") if g2 else None, g2.get("alpha") if g2 else None),
                                           _p(g4.get("p_value") if g4 else None, g4.get("alpha") if g4 else None)),
        "- Walk-forward: PF %s, Sharpe %s, Gesamtrendite %s, profitable Folds %s, OOS %s Tage"
        % (_num(m3.get("pf")), _num(m3.get("sharpe")), _pct(m3.get("total_return")), folds,
           _num(m3.get("oos_days"), "%.0f")),
    ]


def _usage_text(run: Dict[str, Any]) -> str:
    mt = run.get("multiple_testing")
    if not isinstance(mt, dict) or not mt:
        return "keine"
    parts = []
    for key in sorted(mt):
        val = mt[key]
        parts.append("%s: %s" % (_one_line(key), _num(val, "%d") if _is_num(val) else NA))
    return "; ".join(parts)


def _hint_lines(run: Dict[str, Any], ideas: Sequence[Dict[str, Any]]) -> List[str]:
    n_ideas = run.get("n_ideas") if _is_num(run.get("n_ideas")) else len(ideas)
    n_oos = run.get("n_ideas_oos")
    lines = [
        "- Multiple Testing: %s Idee(n) getestet, davon %s auf OOS-Daten bewertet (Gate 3 erreicht). "
        "Zaehlerstand je OOS-Fenster: %s." % (_num(n_ideas, "%d"), _num(n_oos, "%d"), _usage_text(run)),
    ]
    mt = run.get("multiple_testing")
    if isinstance(mt, dict) and any(_is_num(v) and float(v) >= 2 for v in mt.values()):
        lines.append("- Achtung: mindestens ein OOS-Fenster wurde mehrfach benutzt - jeder weitere Test auf "
                     "denselben Daten erhoeht die Zufallstreffer-Gefahr (SPEC 13).")
    reasons = run.get("failed_reasons") if isinstance(run.get("failed_reasons"), dict) else {}
    for sym in _list(run.get("failed_symbols")):
        why = _one_line(reasons.get(sym)) if reasons.get(sym) else ""
        if why:
            lines.append("- Fehler: %s uebersprungen: %s" % (sym, why))
        else:
            lines.append("- Fehler: %s konnte nicht geladen werden." % sym)
    for i in ideas:
        if is_insufficient(i):
            lines.append("- insufficient_data: %s | %s | %s" % (_one_line(i.get("symbol")) or NA,
                                                              _one_line(i.get("template")) or NA,
                                                              _one_line(i.get("reason")) or NA))
    for i in ideas:
        if is_error(i):
            lines.append("- Fehler: %s | %s | %s" % (_one_line(i.get("symbol")) or NA,
                                                   _one_line(i.get("template")) or NA,
                                                   _one_line(i.get("reason")) or _verdict(i) or NA))
    seen: List[str] = []
    for i in ideas:
        for note in _list(i.get("notes")):
            text = "- Datenhinweis %s: %s" % (_one_line(i.get("symbol")) or NA, note)
            if text not in seen:
                seen.append(text)
    lines.extend(seen)
    return lines


# ---------------------------------------------------------------------------
# Oeffentliche API
# ---------------------------------------------------------------------------
def render_brief(run: Dict[str, Any], ideas: Sequence[Dict[str, Any]]) -> str:
    """Morgen-Brief als Markdown-Text (endet mit genau einem Zeilenumbruch)."""
    run = run if isinstance(run, dict) else {}
    ideas = [i for i in (ideas or []) if isinstance(i, dict)]
    survivors = [i for i in ideas if is_survivor(i)]
    rejected = [i for i in ideas if not is_survivor(i) and not is_error(i) and not is_insufficient(i)]

    lines = _header(run, ideas)
    lines += ["", "## Ueberlebende (%d)" % len(survivors), ""]
    if survivors:
        for k, idea in enumerate(survivors, 1):
            lines += _survivor_lines(idea, k) + [""]
        lines.pop()
    else:
        lines.append("Keine - keine Idee hat alle 4 Gates bestanden.")
    lines += ["", "## Abgelehnt (%d)" % len(rejected), ""]
    if rejected:
        lines += ["- %s | %s | %s | %s" % (_one_line(i.get("symbol")) or NA, _one_line(i.get("template")) or NA,
                                          _failed_gate(i), _one_line(i.get("reason")) or NA)
                  for i in rejected]
    else:
        lines.append("Keine.")
    lines += ["", "## Hinweise", ""] + _hint_lines(run, ideas)
    lines += ["", DECISION_HEADING, "", "- " + decision(run, ideas)]
    return "\n".join(lines) + "\n"


def write_brief(path: Any, run: Dict[str, Any], ideas: Sequence[Dict[str, Any]]) -> Path:
    """brief.md schreiben (UTF-8, Zeilenende \\n, ueberschreibt). Rueckgabe: Pfad."""
    p = Path(path)
    text = render_brief(run, ideas)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return p
