"""Nachtlauf (Befehl nightly, SPEC §8) und die Strategien-Datei state/desk.json.

Feste Reihenfolge (jeder Schritt loggt eine ASCII-Zeile mit UTC-Zeitstempel):
  1. Registry auffrischen (nur Netzquellen binance_perp/binance_spot/hyperliquid);
     Abruf-Fehler -> Warnung + gespeicherte Registry; keine Registry -> alle Symbole
     werden uebersprungen (SPEC §2: ohne Pruefung kein Backtest), der Lauf schreibt
     trotzdem seinen Bericht. synthetic/csv brauchen keine Registry.
  2. Symbole pruefen (registry.exists auf Hyperliquid x Binance), sonst ueberspringen.
  3. Daten nachladen (data.load_bars); Ladefehler -> Symbol ueberspringen, weiter.
  4. Ideen erzeugen (ideas.generate_ideas: API oder eingebaute Liste); verworfene loggen.
  5. Je Idee x Symbol Gate 1-4 (research.run_research mit dem Template der Idee).
     Jede Idee wird fuer sich bewertet - Ideen werden NIE anhand von OOS-Ergebnissen
     gegeneinander ausgewaehlt (SPEC §13); jede Idee zaehlt im OOS-Nutzungszaehler.
  6. results.jsonl + dashboard.html + brief.md (dieselbe Logik wie research).
  7. Ueberlebende (alle 4 Gates bestanden) -> state/desk.json mit Stufe "paper".

desk.json (Schema 1) wird atomar geschrieben (temp-Datei + fsync + os.replace); eine
kaputte Datei fuehrt zu einer klaren DataError und wird nie still ueberschrieben.
Bestehende Strategien behalten ihre Stufe (keine Ruecksetzung, kein Ueberspringen),
"retired" wird nie automatisch reaktiviert. Ist der Lauf nicht SPEC-konform
(config.spec_warnings / spec_warnings_g4), werden Ueberlebende nur geloggt - ausser
mit allow_nonspec (CLI --allow-nonspec, fuer Tests/Demo), dann mit spec_warnings im Eintrag.

ideas.py wird erst im Lauf importiert (Modul des Ideen-Agents, nur Vertrags-API).
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from .net import DataError

__all__ = [
    "DESK_FILENAME",
    "DESK_SCHEMA",
    "NET_SOURCES",
    "NightlyResult",
    "STAGE_PAPER",
    "STAGE_RETIRED",
    "base_template",
    "desk_path",
    "empty_desk",
    "format_summary",
    "load_desk",
    "run_nightly",
    "save_desk",
    "strategy_id",
    "update_desk",
]

DESK_FILENAME = "desk.json"
DESK_SCHEMA = 1
STAGE_PAPER = "paper"
STAGE_RETIRED = "retired"
NET_SOURCES = ("binance_perp", "binance_spot", "hyperliquid")
N_STEPS = 7
WF_KEYS = ("mean", "std", "max_drawdown", "n_bars", "pf", "sharpe", "total_return")

LogFn = Callable[[str], None]


# ---------------------------------------------------------------------------
# Hilfen
# ---------------------------------------------------------------------------
def _utc_iso(now: Optional[datetime] = None) -> str:
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ascii(text: Any) -> str:
    s = str(text)
    if s.isascii():
        return s
    from .cli import to_ascii

    return to_ascii(s)


def _plain(v: Any) -> Any:
    """numpy/Python-Wert -> JSON-tauglicher Python-Wert (NaN/inf -> None)."""
    if v is None or isinstance(v, (bool, str)):
        return v
    try:
        import numpy as np

        if isinstance(v, np.bool_):
            return bool(v)
        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, np.floating):
            v = float(v)
    except ImportError:  # pragma: no cover
        pass
    if isinstance(v, int):
        return int(v)
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, Mapping):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return str(v)


def _gate(r: Any, number: int) -> Any:
    for g in getattr(r, "gates", None) or []:
        if getattr(g, "gate", None) == number:
            return g
    return None


def _fmt_value(v: Any) -> str:
    v = _plain(v)
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else repr(v)
    return str(v)


def base_template(name: str) -> str:
    """'ema_cross@i03' -> 'ema_cross' (Template einer Idee -> registriertes Basis-Template)."""
    return str(name).split("@", 1)[0]


def strategy_id(symbol: str, template: str, params: Optional[Mapping[str, Any]]) -> str:
    """Deterministische ID: 'BTC|ema_cross|fast=10,mult=1.5' (Schluessel sortiert;
    ganzzahlige Floats ohne Nachkommastellen, damit 10 und 10.0 dieselbe ID ergeben)."""
    p = ",".join("%s=%s" % (k, _fmt_value(v)) for k, v in sorted((params or {}).items()))
    return "%s|%s|%s" % (symbol, base_template(template), p)


# ---------------------------------------------------------------------------
# desk.json
# ---------------------------------------------------------------------------
def desk_path(cfg: Any) -> Path:
    return Path(cfg.paths.state) / DESK_FILENAME


def empty_desk() -> Dict[str, Any]:
    return {"schema": DESK_SCHEMA, "updated_utc": None, "strategies": {}}


def load_desk(cfg: Any) -> Dict[str, Any]:
    """desk.json lesen; fehlt -> leeres Schema; unlesbar/falsches Format -> DataError."""
    path = desk_path(cfg)
    if not path.exists():
        return empty_desk()
    hint = "Datei pruefen/reparieren (sie wird nicht automatisch ueberschrieben)"
    try:
        desk = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DataError("desk.json unlesbar (%s: %s): %s - %s" % (type(exc).__name__, exc, path, hint))
    if not isinstance(desk, dict) or not isinstance(desk.get("strategies"), dict):
        raise DataError("desk.json hat ein unerwartetes Format (kein 'strategies'-Objekt): %s - %s"
                        % (path, hint))
    if desk.get("schema") != DESK_SCHEMA or isinstance(desk.get("schema"), bool):
        raise DataError("desk.json: unbekanntes schema %r (unterstuetzt: %d): %s"
                        % (desk.get("schema"), DESK_SCHEMA, path))
    for sid, st in desk["strategies"].items():
        if not isinstance(st, dict) or not isinstance(st.get("stage"), str):
            raise DataError("desk.json: Eintrag %r ohne gueltige Stufe: %s - %s" % (sid, path, hint))
    return desk


def save_desk(cfg: Any, desk: Mapping[str, Any]) -> Path:
    """Atomar schreiben: temp-Datei im selben Ordner + flush + fsync + os.replace (UTF-8).

    Bricht das Schreiben ab, bleibt die alte Datei unveraendert (temp-Datei wird entfernt).
    """
    path = desk_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_plain(dict(desk)), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, str(path))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def _wf_dict(r: Any) -> Dict[str, Any]:
    g3 = _gate(r, 3)
    wf = getattr(g3, "wf", None) if g3 is not None else None
    if wf is None:
        g4 = _gate(r, 4)
        wf = getattr(g4, "wf", None) if g4 is not None else None
    stats = dict(getattr(wf, "stats", None) or {})
    out = {k: _plain(stats.get(k)) for k in WF_KEYS}
    out["oos_days"] = _plain(getattr(wf, "oos_days", None)) if wf is not None else None
    return out


def _gates_dict(r: Any) -> Dict[str, Any]:
    g2, g4 = _gate(r, 2), _gate(r, 4)

    def p_alpha(g: Any):
        if g is None:
            return None, None
        m = dict(getattr(g, "metrics", None) or {})
        p = getattr(g, "p_value", None)
        return _plain(p if p is not None else m.get("p_value")), _plain(m.get("alpha"))

    p2, a2 = p_alpha(g2)
    p4, a4 = p_alpha(g4)
    return {"p2": p2, "p4": p4, "alpha2": a2, "alpha4": a4}


def _params(r: Any) -> Dict[str, Any]:
    for n in (3, 4):  # Gate 3: Params der letzten Walk-forward-Fold (Gate 4 uebernimmt sie)
        g = _gate(r, n)
        if g is not None and getattr(g, "chosen_params", None):
            return {str(k): _plain(v) for k, v in dict(g.chosen_params).items()}
    return {}


def _idea_info(r: Any, ideas: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    name = str(getattr(r, "template", ""))
    idea_id = name.split("@", 1)[1] if "@" in name else None
    idea = (ideas or {}).get(idea_id) if idea_id else None
    return {
        "id": idea_id,
        "edge": str(getattr(idea, "edge", None) or getattr(r, "edge", "") or ""),
        "who_loses": str(getattr(idea, "who_loses", None) or getattr(r, "who_loses", "") or ""),
        "axes": _plain(dict(getattr(idea, "axes", None) or {})),
        "source": getattr(idea, "source", None),
    }


def update_desk(
    desk: Dict[str, Any],
    results: Sequence[Any],
    run_id: str,
    now: Optional[datetime] = None,
    allow_nonspec: bool = False,
    spec_warnings: Optional[Sequence[str]] = None,
    *,
    ideas: Optional[Mapping[str, Any]] = None,
    log: Optional[LogFn] = None,
) -> List[str]:
    """Ueberlebende (passed_all) in desk eintragen (in place). Rueckgabe: geaenderte IDs.

    Neu -> Stufe "paper" mit history-Eintrag. Vorhanden -> Stufe bleibt, nur
    last_confirmed_utc, run_id, wf, gates + history "erneut bestaetigt". "retired" ->
    nur last_confirmed_utc (+ Hinweis), nie reaktiviert. spec_warnings nicht leer und
    allow_nonspec False -> nichts eingetragen. ideas: Idee-ID -> Idee (fuer idea.axes/source).
    """
    say = log or (lambda _m: None)
    warn = [str(w) for w in (spec_warnings or [])]
    survivors = [r for r in results if bool(getattr(r, "passed_all", False))]
    if not survivors:
        return []
    if warn and not allow_nonspec:
        for r in survivors:
            say("%s %s: nicht SPEC-konform - nicht in desk.json uebernommen (%s)"
                % (r.symbol, r.template, "; ".join(warn)))
        return []
    ts = _utc_iso(now)
    strategies = desk.setdefault("strategies", {})
    changed: List[str] = []
    for r in survivors:
        params = _params(r)
        sid = strategy_id(r.symbol, r.template, params)
        if sid in changed:
            say("%s: in diesem Lauf schon eingetragen (%s) - nicht doppelt gezaehlt" % (sid, r.template))
            continue
        wf, gates = _wf_dict(r), _gates_dict(r)
        st = strategies.get(sid)
        if st is None:
            st = {
                "id": sid,
                "symbol": str(r.symbol),
                "template": base_template(r.template),
                "params": params,
                "tf": str(getattr(r, "tf", "") or ""),
                "source": str(getattr(r, "source", "") or ""),
                "idea": _idea_info(r, ideas),
                "stage": STAGE_PAPER,
                "stage_since_utc": ts,
                "history": [{"utc": ts, "from": None, "to": STAGE_PAPER,
                             "reason": "nightly: alle 4 Gates bestanden (run %s)" % run_id}],
                "created_utc": ts,
                "last_confirmed_utc": ts,
                "run_id": run_id,
                "wf": wf,
                "gates": gates,
                "spec_warnings": list(warn),
            }
            strategies[sid] = st
            say("%s: neu in desk.json, Stufe paper" % sid)
        elif st.get("stage") == STAGE_RETIRED:
            st["last_confirmed_utc"] = ts
            say("%s: Stufe retired - bleibt retired (nur last_confirmed_utc aktualisiert)" % sid)
        else:
            stage = str(st.get("stage"))
            st.update({"last_confirmed_utc": ts, "run_id": run_id, "wf": wf, "gates": gates})
            if warn:
                st["spec_warnings"] = list(warn)
            st.setdefault("history", []).append(
                {"utc": ts, "from": stage, "to": stage, "reason": "nightly: erneut bestaetigt (run %s)" % run_id})
            say("%s: schon in desk.json (Stufe %s bleibt) - erneut bestaetigt" % (sid, stage))
        changed.append(sid)
    if changed:
        desk["schema"] = DESK_SCHEMA
        desk["updated_utc"] = ts
    return changed


# ---------------------------------------------------------------------------
# Nachtlauf
# ---------------------------------------------------------------------------
@dataclass
class NightlyResult:
    """Ergebnis von run_nightly.

    skipped_symbols: [{"symbol", "reason"}] (Registry/Laden); results: alle
    ResearchResult (Idee x Symbol); desk_changes: geaenderte desk.json-IDs; outputs:
    [results.jsonl, dashboard.html, brief.md] (leer, wenn nicht geschrieben); errors:
    Fehlertexte (-> exit_code 1); survivors_blocked: Ueberlebende, die wegen fehlender
    SPEC-Konformitaet nicht eingetragen wurden.
    """

    run_id: str
    results: List[Any] = field(default_factory=list)
    ideaset: Any = None
    skipped_symbols: List[Dict[str, str]] = field(default_factory=list)
    desk_changes: List[str] = field(default_factory=list)
    outputs: List[Path] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    exit_code: int = 0
    loaded_symbols: List[str] = field(default_factory=list)
    spec_warnings: List[str] = field(default_factory=list)
    survivors_blocked: int = 0
    desk_file: Optional[Path] = None
    seconds: float = 0.0

    @property
    def survivors(self) -> List[Any]:
        return [r for r in self.results if bool(getattr(r, "passed_all", False))]


def _norm(sym: str) -> str:
    from .symbols import normalize_user_symbol

    try:
        return normalize_user_symbol(str(sym))
    except Exception:
        return str(sym).strip().upper()


def _exc_text(exc: BaseException) -> str:
    msg = str(exc).strip() or type(exc).__name__
    if isinstance(exc, (DataError, ValueError)):
        return _ascii(msg)
    return _ascii("%s: %s" % (type(exc).__name__, msg))


def run_nightly(
    cfg: Any,
    *,
    n_ideas: int = 10,
    use_registry: bool = True,
    session: Any = None,
    log: Optional[LogFn] = None,
    progress: Any = None,
    allow_nonspec: bool = False,
    now: Optional[Callable[[], datetime]] = None,
) -> NightlyResult:
    """Nachtlauf in der festen Reihenfolge von SPEC §8 (Modul-Docstring).

    Vorab (nichts gerechnet): beschaedigte desk.json oder state/oos_usage.json ->
    DataError. Danach isoliert jeder Fehler nur seine Idee/sein Symbol; der Bericht
    wird immer geschrieben. use_registry=False (--no-registry): Registry nicht neu
    abrufen, gespeicherte benutzen. now: Uhr (fuer Tests), Standard UTC jetzt.
    """
    import time

    from . import oos_usage, report

    clock = now or (lambda: datetime.now(timezone.utc))
    emit = log or print

    def say(msg: str) -> None:
        emit("[%s] %s" % (clock().astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"), _ascii(msg)))

    if int(n_ideas) < 1:
        raise ValueError("--ideas muss >= 1 sein, nicht %r" % n_ideas)
    load_desk(cfg)  # kaputte desk.json -> DataError, bevor gerechnet wird
    oos_usage.load_usage(oos_usage.usage_path(cfg))  # beschaedigter Zaehler -> Abbruch vorab

    t0 = time.perf_counter()
    started = clock()
    res = NightlyResult(run_id=report.new_run_id(started))
    res.desk_file = desk_path(cfg)
    source = str(cfg.data.source)
    symbols = list(dict.fromkeys(str(s) for s in cfg.data.symbols))
    say("Nachtlauf %s: Quelle %s, tf %s, Symbole %s, %d Idee(n), perm2 %d, perm4 %d, workers %d"
        % (res.run_id, source, cfg.data.tf, " ".join(symbols), int(n_ideas), cfg.perm2, cfg.perm4, cfg.workers))
    from .config import spec_warnings, spec_warnings_g4

    res.spec_warnings = list(spec_warnings(cfg)) + list(spec_warnings_g4(cfg))
    if res.spec_warnings:
        say("ACHTUNG nicht SPEC-konform: %s%s" % ("; ".join(res.spec_warnings),
            " (--allow-nonspec: Ueberlebende werden trotzdem eingetragen)" if allow_nonspec
            else " - Ueberlebende werden NICHT in desk.json eingetragen"))

    def skip(sym: str, reason: str) -> None:
        res.skipped_symbols.append({"symbol": sym, "reason": _ascii(reason)})
        say("  %s uebersprungen: %s" % (sym, reason))

    # 1. Registry -------------------------------------------------------------
    say("Schritt 1/%d: Registry auffrischen" % N_STEPS)
    reg: Optional[dict] = None
    need_registry = source in NET_SOURCES
    if not need_registry:
        say("  Quelle %s: keine Registry-Pruefung noetig" % source)
    else:
        from . import registry

        if use_registry:
            try:
                reg = registry.refresh_registry(cfg, session=session)
                say("  Registry neu aufgebaut: %d Ticker auf Hyperliquid x Binance"
                    % len(reg.get("entries") or []))
            except Exception as exc:
                say("  WARNUNG: Registry-Abruf fehlgeschlagen (%s) - gespeicherte Registry wird benutzt"
                    % _exc_text(exc))
        else:
            say("  --no-registry: Registry nicht neu aufgebaut, gespeicherte wird benutzt")
        if reg is None:
            try:
                reg = registry.load_registry(cfg)
            except Exception as exc:
                say("  WARNUNG: gespeicherte Registry unbrauchbar: %s" % _exc_text(exc))
                reg = None
        if reg is None:
            text = "Registry-Pruefung nicht moeglich (keine Registry, zuerst: python -m strategy_desk registry)"
            say("  WARNUNG: %s - ohne Pruefung kein Backtest (SPEC 2), alle Symbole werden uebersprungen" % text)
            res.errors.append(text)

    # 2. Symbole pruefen -------------------------------------------------------
    say("Schritt 2/%d: Symbole pruefen" % N_STEPS)
    checked: List[str] = []
    for sym in symbols:
        if not need_registry:
            checked.append(sym)
            continue
        if reg is None:
            skip(sym, "Registry-Pruefung nicht moeglich")
            continue
        from . import registry

        try:
            ok = registry.exists(sym, "hyperliquid", cfg, reg=reg)
        except Exception as exc:
            skip(sym, "Registry-Pruefung fehlgeschlagen: %s" % _exc_text(exc))
            continue
        if not ok:
            skip(sym, "nicht in der Registry (nicht auf Hyperliquid und Binance handelbar)")
            continue
        checked.append(sym)
    say("  pruefbar: %s" % (" ".join(checked) or "-"))

    # 3. Daten ----------------------------------------------------------------
    say("Schritt 3/%d: Daten nachladen" % N_STEPS)
    from . import data

    bars_by: Dict[str, Any] = {}
    failed_symbols: List[str] = []
    failed_reasons: Dict[str, str] = {}
    for sym in checked:
        try:
            bars = data.load_bars(sym, cfg)
        except Exception as exc:
            text = "Daten nicht ladbar: %s" % _exc_text(exc)
            failed_symbols.append(sym)
            failed_reasons[sym] = _exc_text(exc)
            res.errors.append("%s: %s" % (sym, text))
            skip(sym, text)
            continue
        bars_by[sym] = bars
        idx = bars.df.index
        span = "%s -> %s" % (idx[0], idx[-1]) if len(bars) else "keine Bars"
        say("  %s: %d Bars (%s)" % (sym, len(bars), span))
    res.loaded_symbols = list(bars_by)

    # 4. Ideen ----------------------------------------------------------------
    say("Schritt 4/%d: Ideen erzeugen" % N_STEPS)
    idea_list: List[Any] = []
    try:
        from . import ideas as ideas_mod

        ideaset = ideas_mod.generate_ideas(int(n_ideas), cfg, session=session, log=lambda m: say("  " + str(m)))
        res.ideaset = ideaset
        idea_list = list(getattr(ideaset, "ideas", None) or [])
        say("  Quelle %s%s: %d Idee(n), %d verworfen" % (
            getattr(ideaset, "source", "?"),
            (" (Modell %s)" % ideaset.model) if getattr(ideaset, "model", None) else "",
            len(idea_list), len(getattr(ideaset, "rejected", None) or [])))
        for rj in getattr(ideaset, "rejected", None) or []:
            raw = getattr(rj, "raw", None)
            tpl = raw.get("template") if isinstance(raw, dict) else None
            say("  verworfen (%s): %s" % (tpl or "?", getattr(rj, "reason", "")))
    except Exception as exc:
        text = "Ideen konnten nicht erzeugt werden: %s" % _exc_text(exc)
        res.errors.append(text)
        say("  FEHLER: %s" % text)

    # 5. Idee x Symbol -> Gate 1-4 -------------------------------------------
    say("Schritt 5/%d: je Idee x Symbol Gate 1-4" % N_STEPS)
    from . import research

    loaded_norm = {_norm(s): s for s in bars_by}
    run_symbols_norm = {_norm(s) for s in symbols}
    templates_run: List[str] = []
    ideas_by_id: Dict[str, Any] = {}
    for idea in idea_list:
        iid = str(getattr(idea, "id", "?"))
        ideas_by_id[iid] = idea
        try:
            tpl = ideas_mod.idea_template(idea)
        except Exception as exc:
            text = "Idee %s: Template nicht baubar: %s" % (iid, _exc_text(exc))
            res.errors.append(text)
            say("  FEHLER: %s" % text)
            continue
        templates_run.append(tpl.name)
        wanted = [str(s) for s in (getattr(idea, "symbols", None) or [])]
        if wanted:
            outside = [s for s in wanted if _norm(s) not in run_symbols_norm]
            if outside:
                say("  Idee %s: Symbol(e) %s nicht im Lauf - ignoriert" % (iid, " ".join(outside)))
            targets = list(dict.fromkeys(loaded_norm[_norm(s)] for s in wanted if _norm(s) in loaded_norm))
        else:
            targets = list(bars_by)
        if not targets:
            say("  Idee %s (%s): kein geladenes Symbol - nicht getestet" % (iid, tpl.name))
            continue
        for sym in targets:
            say("  Idee %s (%s) auf %s ..." % (iid, tpl.name, sym))
            try:
                out = research.run_research(sym, cfg, bars=bars_by[sym], progress=progress,
                                            log=lambda m: say("    " + str(m)), templates=[tpl])
            except Exception as exc:
                text = "Idee %s auf %s: %s" % (iid, sym, _exc_text(exc))
                res.errors.append(text)
                say("  FEHLER: %s" % text)
                continue
            for r in out:
                if r.is_error:
                    res.errors.append("Idee %s auf %s: %s" % (iid, sym, r.verdict))
                say("  -> %s %s: %s" % (r.symbol, r.template, r.verdict))
            res.results.extend(out)

    # 6. Bericht --------------------------------------------------------------
    say("Schritt 6/%d: results.jsonl, dashboard.html, brief.md schreiben" % N_STEPS)
    ideaset = res.ideaset
    run_meta = {
        "run_id": res.run_id,
        "started_utc": started,
        "finished_utc": clock(),
        "command": "nightly",
        "symbols": symbols,
        "templates": templates_run,
        "failed_symbols": failed_symbols,
        "failed_reasons": failed_reasons,
    }
    extra_run = {
        "ideas_source": getattr(ideaset, "source", None),
        "ideas_model": getattr(ideaset, "model", None),
        "ideas_notice": _ascii(ideaset.notice) if getattr(ideaset, "notice", None) else None,
        "ideas_rejected": [
            {"reason": _ascii(getattr(rj, "reason", "")),
             "template": (rj.raw.get("template") if isinstance(getattr(rj, "raw", None), dict) else None)}
            for rj in (getattr(ideaset, "rejected", None) or [])
        ],
        "ideas": [
            {"id": str(getattr(i, "id", "")), "template": str(getattr(i, "template", "")),
             "edge": str(getattr(i, "edge", "")), "who_loses": str(getattr(i, "who_loses", "")),
             "axes": _plain(dict(getattr(i, "axes", None) or {})),
             "symbols": [str(s) for s in (getattr(i, "symbols", None) or [])],
             "source": getattr(i, "source", None)}
            for i in idea_list
        ],
        "skipped_symbols": list(res.skipped_symbols),
        "allow_nonspec": bool(allow_nonspec),
    }
    from .cli import write_outputs

    try:
        paths = write_outputs(cfg, res.results, run_meta, extra_run=extra_run, show_paths=False)
    except Exception as exc:  # write_outputs meldet Schreibfehler selbst; Rest hier auffangen
        paths = None
        say("  FEHLER: %s" % _exc_text(exc))
    if paths:
        res.outputs = list(paths)
        for p in paths:
            say("  %s" % p)
    else:
        res.errors.append("Bericht konnte nicht (vollstaendig) geschrieben werden")

    # 7. desk.json ------------------------------------------------------------
    say("Schritt 7/%d: Ueberlebende -> desk.json (Stufe paper)" % N_STEPS)
    survivors = res.survivors
    say("  Ueberlebende (alle 4 Gates): %d von %d Idee x Symbol" % (len(survivors), len(res.results)))
    try:
        desk = load_desk(cfg)  # frisch lesen (Datei kann sich waehrend des Laufs geaendert haben)
        existed = desk_path(cfg).exists()
        res.desk_changes = update_desk(desk, res.results, res.run_id, clock(), allow_nonspec,
                                       res.spec_warnings, ideas=ideas_by_id, log=lambda m: say("  " + m))
        # synthetische Daten reproduzierbar machen: paper-tick/recheck brauchen dieselben Parameter
        for sid in res.desk_changes:
            st = desk.get("strategies", {}).get(sid)
            if isinstance(st, dict) and st.get("source") == "synthetic":
                st["synthetic"] = {"edge": cfg.data.synthetic_edge, "seed": int(cfg.data.synthetic_seed),
                                   "bars": int(cfg.data.synthetic_bars)}
        if survivors and res.spec_warnings and not allow_nonspec:
            res.survivors_blocked = len(survivors)
        if res.desk_changes or not existed:
            save_desk(cfg, desk)
            say("  desk.json geschrieben (%d Aenderung(en)): %s" % (len(res.desk_changes), res.desk_file))
        else:
            say("  desk.json unveraendert: %s" % res.desk_file)
    except Exception as exc:
        text = "desk.json nicht aktualisiert: %s" % _exc_text(exc)
        res.errors.append(text)
        say("  FEHLER: %s" % text)

    res.seconds = time.perf_counter() - t0
    res.exit_code = 1 if res.errors else 0
    say("Nachtlauf fertig in %.1f s (Exit-Code %d)" % (res.seconds, res.exit_code))
    return res


def format_summary(res: NightlyResult) -> str:
    """ASCII-Zusammenfassung am Ende des Nachtlaufs."""
    iset = res.ideaset
    ideas = list(getattr(iset, "ideas", None) or [])
    rejected = list(getattr(iset, "rejected", None) or [])
    lines = [
        "=== Nachtlauf %s: Zusammenfassung ===" % res.run_id,
        "Ideen:                %d (Quelle %s%s), verworfen %d" % (
            len(ideas), getattr(iset, "source", "-") or "-",
            (", Modell %s" % iset.model) if getattr(iset, "model", None) else "", len(rejected)),
        "Symbole getestet:     %s" % (" ".join(res.loaded_symbols) or "-"),
        "Symbole uebersprungen: %d%s" % (len(res.skipped_symbols), "".join(
            "\n  - %s: %s" % (s["symbol"], s["reason"]) for s in res.skipped_symbols)),
        "Idee x Symbol:        %d gerechnet, %d Ueberlebende (alle 4 Gates)" % (
            len(res.results), len(res.survivors)),
    ]
    for r in res.survivors:
        lines.append("  + %s %s" % (r.symbol, r.template))
    if res.survivors_blocked:
        lines.append("Nicht SPEC-konform: %d Ueberlebende NICHT in desk.json uebernommen (%s)"
                     % (res.survivors_blocked, "; ".join(res.spec_warnings)))
    lines.append("desk.json:            %d Aenderung(en)%s" % (
        len(res.desk_changes), "".join("\n  * %s" % c for c in res.desk_changes)))
    lines.append("  Datei: %s" % (res.desk_file or "-"))
    if res.outputs:
        lines.append("Berichte:")
        for p in res.outputs:
            lines.append("  %-15s %s" % (Path(p).name, p))
    else:
        lines.append("Berichte:             nicht geschrieben (siehe Fehler)")
    if res.errors:
        lines.append("Fehler (%d):" % len(res.errors))
        lines += ["  ! %s" % e for e in res.errors]
    lines.append("Exit-Code: %d (%s)" % (res.exit_code, "ok" if res.exit_code == 0 else "mit Fehlern"))
    lines.append("Kein Finanzrat. Nur Paper - keine echte Order-Ausfuehrung.")
    return _ascii("\n".join(lines))
