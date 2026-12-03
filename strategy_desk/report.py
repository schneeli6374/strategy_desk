"""Ergebnis-Log results.jsonl (SPEC §7, Schema v1).

Jeder research-Lauf haengt an <root>/results/<YYYY-MM-DD>/results.jsonl an (Datum = UTC-
Datum des Laufstarts; nie ueberschreiben): zuerst je Idee (Symbol x Template) eine Zeile
{"type": "idea", ...}, danach GENAU EINE Zeile {"type": "run", "schema": 1, ...}. run_id
verbindet beide. Eine run-Zeile markiert einen vollstaendigen Lauf; idea-Zeilen ohne
run-Zeile (abgebrochener Lauf) werden von select_run ignoriert.

Zeilenformat: json.dumps(..., ensure_ascii=False, sort_keys=True, allow_nan=False), UTF-8.
numpy-Typen -> Python, NaN/inf -> null (nie 0 einsetzen), Zeiten ISO-UTC
("YYYY-MM-DDTHH:MM:SSZ"). Weil sort_keys die Reihenfolge von Objekt-Schluesseln aendert,
traegt SWEEP zusaetzlich "axis_names" (Achsenreihenfolge passend zu "shape").

dashboard.py und brief.py arbeiten nur auf den hier erzeugten Dicts (load_jsonl +
select_run), nicht auf Python-Objekten - Neu-Erzeugen ohne Rechnen ist damit trivial.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .net import DataError

__all__ = [
    "SCHEMA",
    "MAX_EQUITY_POINTS",
    "RESULTS_FILENAME",
    "RUN_REQUIRED",
    "IDEA_REQUIRED",
    "to_jsonable",
    "iso_utc",
    "dumps",
    "new_run_id",
    "results_dir",
    "settings_of",
    "serialize_gate",
    "serialize_sweep",
    "serialize_wf",
    "serialize_result",
    "build_run_record",
    "append_jsonl",
    "write_run",
    "validate_idea",
    "validate_run",
    "load_jsonl",
    "select_run",
    "thin_indices",
]

SCHEMA = 1
MAX_EQUITY_POINTS = 600
RESULTS_FILENAME = "results.jsonl"
RUN_REQUIRED = ("type", "schema", "run_id", "started_utc", "n_ideas", "n_ideas_oos", "settings")
IDEA_REQUIRED = ("type", "run_id", "symbol", "template", "verdict", "reason", "gates")

_ISO_FMT = "%Y-%m-%dT%H:%M:%SZ"


# ---------------------------------------------------------------------------
# Umwandlung in JSON-faehige Werte
# ---------------------------------------------------------------------------
def iso_utc(ts: Any) -> Optional[str]:
    """Zeitpunkt -> "YYYY-MM-DDTHH:MM:SSZ" (UTC). None/NaT -> None.

    Naive Zeiten gelten als UTC. Strings werden geparst und normalisiert; nicht
    parsebare Strings bleiben unveraendert (nie raten, nie verwerfen).
    """
    if ts is None:
        return None
    if isinstance(ts, str):
        try:
            t = pd.Timestamp(ts)
        except (ValueError, TypeError):
            return ts
    else:
        try:
            t = pd.Timestamp(ts)
        except (ValueError, TypeError):
            return str(ts)
    if t is pd.NaT or pd.isna(t):
        return None
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")
    return t.strftime(_ISO_FMT)


def _float(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def to_jsonable(x: Any) -> Any:
    """Rekursiv in JSON-Typen: numpy -> Python, NaN/inf -> None, Zeiten -> ISO-UTC,
    Dict-Schluessel -> str, Tupel/Arrays/Mengen -> Listen, Pfade -> str, sonst str()."""
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return _float(x)
    if isinstance(x, (pd.Timestamp, datetime, np.datetime64, date)):
        return iso_utc(x)
    if isinstance(x, (pd.Timedelta, timedelta, np.timedelta64)):
        try:
            return _float(pd.Timedelta(x).total_seconds())
        except (ValueError, TypeError):
            return None
    if isinstance(x, Mapping):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (np.ndarray, pd.Index, pd.Series)):
        return [to_jsonable(v) for v in np.asarray(x).tolist()]
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, (set, frozenset)):
        return sorted((to_jsonable(v) for v in x), key=lambda v: json.dumps(v, sort_keys=True))
    if isinstance(x, Path):
        return str(x)
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: to_jsonable(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if x is pd.NA or x is pd.NaT:
        return None
    return str(x)


def dumps(record: Mapping[str, Any]) -> str:
    """Eine JSON-Zeile (ohne Zeilenumbruch) nach Schema-Regeln."""
    return json.dumps(to_jsonable(record), ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":"))


def _flat(a: Any) -> Optional[List[Any]]:
    if a is None:
        return None
    return [_float(v) for v in np.asarray(a, dtype=float).ravel(order="C").tolist()]


def _opt_int(x: Any) -> Optional[int]:
    if x is None:
        return None
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Lauf-ID, Ordner, Einstellungen
# ---------------------------------------------------------------------------
def _utc_dt(when: Any = None) -> datetime:
    if when is None:
        return datetime.now(timezone.utc)
    t = pd.Timestamp(when)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return t.to_pydatetime()


def new_run_id(now: Any = None) -> str:
    """"<YYYYmmddTHHMMSSZ>-<6 hex>" (Startzeit UTC + Zufall aus os.urandom; nur eine ID)."""
    return "%s-%s" % (_utc_dt(now).strftime("%Y%m%dT%H%M%SZ"), os.urandom(3).hex())


def results_dir(cfg: Any, started_utc: Any = None) -> Path:
    """<root>/results/<YYYY-MM-DD> (UTC-Datum des Laufstarts; None = jetzt)."""
    return Path(cfg.paths.results) / _utc_dt(started_utc).strftime("%Y-%m-%d")


def settings_of(cfg: Any) -> Dict[str, Any]:
    """Alle fuer das Ergebnis relevanten Config-Werte (flach + gates/sweep/engine/data)."""
    def _dc(obj: Any) -> Dict[str, Any]:
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}

    d = cfg.data
    return {
        "train_days": int(cfg.train_days),
        "perm2": int(cfg.perm2),
        "perm4": int(cfg.perm4),
        "workers": int(cfg.workers),
        "objective": str(cfg.engine.objective),
        "templates": [str(t) for t in (cfg.research.templates or [])],
        "gates": _dc(cfg.gates),
        "sweep": _dc(cfg.sweep),
        "engine": _dc(cfg.engine),
        "data": {
            "source": str(d.source), "tf": str(d.tf), "synthetic_edge": to_jsonable(d.synthetic_edge),
            "synthetic_seed": int(d.synthetic_seed), "synthetic_bars": int(d.synthetic_bars),
        },
    }


# ---------------------------------------------------------------------------
# Serialisierung der Ergebnisobjekte
# ---------------------------------------------------------------------------
def serialize_sweep(sw: Any) -> Optional[Dict[str, Any]]:
    """SweepResult -> SWEEP-Dict (Gitter flach in C-Order)."""
    if sw is None:
        return None
    shape = [int(s) for s in getattr(sw, "shape", ()) or ()]
    grid = list(getattr(sw, "grid", []) or [])
    try:
        from .sweep import _axis_values

        names, values = _axis_values(grid, tuple(shape))
    except Exception:  # nicht-standard Gitter: Werte in Reihenfolge des ersten Auftretens
        names = list(grid[0].keys()) if grid else []
        values = []
        for n in names:
            seen: List[Any] = []
            for p in grid:
                if p.get(n) not in seen:
                    seen.append(p.get(n))
            values.append(seen)

    def _prop(name: str) -> Any:
        try:
            return getattr(sw, name)
        except Exception:
            return None

    return {
        "axis_names": [str(n) for n in names],
        "axes": {str(n): to_jsonable(v) for n, v in zip(names, values)},
        "shape": shape,
        "metric_grid": _flat(getattr(sw, "metric_grid", None)),
        "pf_grid": _flat(getattr(sw, "pf_grid", None)),
        "smoothed": _flat(getattr(sw, "smoothed", None)),
        "chosen_idx": _opt_int(getattr(sw, "chosen_idx", None)),
        "chosen_params": to_jsonable(getattr(sw, "chosen_params", None)),
        "peak_idx": _opt_int(_prop("peak_idx")),
        "value_at": _float(getattr(sw, "value_at", None)),
        "smoothed_at": _float(getattr(sw, "smoothed_at", None)),
        "peak": _float(getattr(sw, "peak", None)),
        "ratio": _float(getattr(sw, "ratio", None)),
        "frac_pf_gt_1": _float(getattr(sw, "frac_pf_gt_1", None)),
        "plateau_ok": bool(getattr(sw, "plateau_ok", False)),
        "reasons": [str(r) for r in (getattr(sw, "reasons", None) or [])],
        "at_border": to_jsonable(_prop("at_border")),
        "base": _float(_prop("base")),
        "objective": str(getattr(sw, "objective", "") or ""),
    }


def thin_indices(n: int, max_points: int = MAX_EQUITY_POINTS) -> List[int]:
    """Deterministische, gleichmaessige Auswahl von hoechstens max_points Indizes aus
    0..n-1 (erster und letzter immer dabei)."""
    if n <= 0:
        return []
    if n <= max_points:
        return list(range(n))
    idx = np.unique(np.round(np.linspace(0, n - 1, max_points)).astype(np.int64))
    return [int(i) for i in idx]


def _bar_delta(times: pd.DatetimeIndex, tf: str) -> Optional[pd.Timedelta]:
    if tf:
        try:
            from .config import tf_ms

            return pd.Timedelta(milliseconds=tf_ms(tf))
        except Exception:
            pass
    if len(times) >= 2:
        diffs = np.diff(np.asarray(times.values).astype("datetime64[ns]").astype(np.int64))
        return pd.Timedelta(int(np.median(diffs)), unit="ns")
    return None


def _equity(wf: Any, tf: str) -> Dict[str, List[Any]]:
    r = np.asarray(getattr(wf, "oos_returns", None) if getattr(wf, "oos_returns", None) is not None else [],
                   dtype=float).ravel()
    raw_times = getattr(wf, "oos_times", None)
    if r.size == 0 or raw_times is None or len(raw_times) != r.size:
        return {"times": [], "values": []}
    times = pd.DatetimeIndex(raw_times)
    # Start 1.0 zur Oeffnung der ersten OOS-Bar, danach Equity am Ende jeder OOS-Bar
    eq = np.concatenate([[1.0], np.exp(np.cumsum(r))])
    delta = _bar_delta(times, tf)
    if delta is not None:
        tpts = [times[0]] + list(times + delta)
    else:  # einzelne Bar ohne bekannten Timeframe: Endpunkt = Startzeit
        tpts = [times[0]] + list(times)
    keep = thin_indices(len(eq))
    return {"times": [iso_utc(tpts[i]) for i in keep], "values": [_float(eq[i]) for i in keep]}


def serialize_wf(wf: Any, tf: str = "") -> Optional[Dict[str, Any]]:
    """WFResult -> WF-Dict (Folds gekuerzt auf die angezeigten Felder, Equity ausgeduennt)."""
    if wf is None:
        return None
    folds = []
    for f in getattr(wf, "folds", None) or []:
        folds.append({
            "k": _opt_int(getattr(f, "k", None)),
            "oos_start_time": iso_utc(getattr(f, "oos_start_time", None)),
            "oos_end_time": iso_utc(getattr(f, "oos_end_time", None)),
            "train_start_time": iso_utc(getattr(f, "train_start_time", None)),
            "train_end_time": iso_utc(getattr(f, "train_end_time", None)),
            "n_oos": _opt_int(getattr(f, "n_oos", None)),
            "params": to_jsonable(getattr(f, "params", None)),
            "oos_return": _float(getattr(f, "oos_return", None)),
            "oos_pf": _float(getattr(f, "oos_pf", None)),
            "oos_sharpe": _float(getattr(f, "oos_sharpe", None)),
            "n_trades": _opt_int(getattr(f, "n_trades", None)),
            "profitable": to_jsonable(getattr(f, "profitable", None)),
            "plateau_ok": to_jsonable(getattr(f, "plateau_ok", None)),
        })
    return {
        "D": _opt_int(getattr(wf, "D", None)),
        "dropped_last": bool(getattr(wf, "dropped_last", False)),
        "oos_days": _float(getattr(wf, "oos_days", None)),
        "value": _float(getattr(wf, "value", None)),
        "stats": to_jsonable(dict(getattr(wf, "stats", None) or {})),
        "folds": folds,
        "equity": _equity(wf, tf),
    }


def serialize_gate(g: Any, tf: str = "") -> Dict[str, Any]:
    """GateResult -> GATE-Dict. perm_values vollstaendig (Laenge n_perm_done);
    perm_partial = True, wenn nur eine Teilverteilung vorliegt (frueh abgebrochen)."""
    metrics = to_jsonable(dict(getattr(g, "metrics", None) or {}))
    p = getattr(g, "p_value", None)
    if p is None:
        p = metrics.get("p_value")
    pv_raw = getattr(g, "perm_values", None)
    perm_values = None if pv_raw is None else _flat(pv_raw)
    n_perm = _opt_int(getattr(g, "n_perm", 0)) or 0
    n_done = _opt_int(getattr(g, "n_perm_done", 0)) or 0
    early = bool(getattr(g, "early_stopped", False))
    partial = perm_values is not None and (early or (n_perm > 0 and len(perm_values) < n_perm))
    return {
        "gate": _opt_int(getattr(g, "gate", None)),
        "name": str(getattr(g, "name", "") or ""),
        "passed": bool(getattr(g, "passed", False)),
        "reason": str(getattr(g, "reason", "") or ""),
        "seconds": _float(getattr(g, "seconds", None)),
        "chosen_params": to_jsonable(getattr(g, "chosen_params", None)),
        "metrics": metrics,
        "p_value": _float(p),
        "alpha": _float(metrics.get("alpha")),
        "n_perm": n_perm,
        "n_perm_done": n_done,
        "early_stopped": early,
        "perm_values": perm_values,
        "perm_partial": bool(partial),
        "sweep": serialize_sweep(getattr(g, "sweep", None)),
        "wf": serialize_wf(getattr(g, "wf", None), tf),
    }


def _split_dict(sp: Any) -> Optional[Dict[str, Any]]:
    if sp is None:
        return None
    if dataclasses.is_dataclass(sp):
        return {f.name: to_jsonable(getattr(sp, f.name)) for f in dataclasses.fields(sp)}
    return to_jsonable(dict(vars(sp)))


def _usage_dict(u: Any) -> Optional[Dict[str, Any]]:
    if u is None:
        return None
    if dataclasses.is_dataclass(u):
        d = {f.name: to_jsonable(getattr(u, f.name)) for f in dataclasses.fields(u)}
    else:
        d = to_jsonable(dict(vars(u)))
    d.pop("path", None)  # lokaler Dateipfad gehoert nicht ins Ergebnis
    return d


def serialize_result(res: Any, run_id: str) -> Dict[str, Any]:
    """ResearchResult -> idea-Dict (Schema v1). Auch insufficient_data/fehler: gates ist
    dann [] oder enthaelt die fertigen Teilergebnisse."""
    tf = str(getattr(res, "tf", "") or "")
    return {
        "type": "idea",
        "run_id": str(run_id),
        "symbol": str(res.symbol),
        "template": str(res.template),
        "edge": str(getattr(res, "edge", "") or ""),
        "who_loses": str(getattr(res, "who_loses", "") or ""),
        "objective": str(getattr(res, "objective", "") or ""),
        "tf": tf,
        "source": str(getattr(res, "source", "") or ""),
        "started_utc": iso_utc(getattr(res, "started_utc", None)),
        "seconds": _float(getattr(res, "seconds", None)),
        "verdict": str(res.verdict),
        "reason": str(getattr(res, "reason", "") or ""),
        "passed_all": bool(getattr(res, "passed_all", False)),
        "oos_used": bool(getattr(res, "oos_used", False)),
        "n_bars": _opt_int(getattr(res, "n_bars", None)),
        "data_start": iso_utc(getattr(res, "data_start", None)),
        "data_end": iso_utc(getattr(res, "data_end", None)),
        "notes": [str(n) for n in (getattr(res, "notes", None) or [])],
        "split": _split_dict(getattr(res, "split", None)),
        "oos_usage": _usage_dict(getattr(res, "oos_usage", None)),
        "gates": [serialize_gate(g, tf) for g in (getattr(res, "gates", None) or [])],
    }


def _unique(values: Iterable[Any]) -> List[str]:
    out: List[str] = []
    for v in values:
        s = str(v)
        if s and s not in out:
            out.append(s)
    return out


def build_run_record(cfg: Any, results: Sequence[Any], run_meta: Optional[Mapping[str, Any]] = None,
                     run_id: Optional[str] = None) -> Dict[str, Any]:
    """run-Dict (Schema v1). run_meta (optional): run_id, started_utc, finished_utc, command,
    symbols, templates, tf, source - fehlende Werte kommen aus results bzw. cfg."""
    from . import __version__
    from .config import spec_warnings, spec_warnings_g4

    meta = dict(run_meta or {})
    starts = [iso_utc(getattr(r, "started_utc", None)) for r in results]
    starts = [s for s in starts if s]
    started = iso_utc(meta.get("started_utc")) or (min(starts) if starts else iso_utc(_utc_dt()))
    finished = meta.get("finished_utc", None)
    finished = iso_utc(finished) if finished is not None else iso_utc(_utc_dt())
    rid = str(run_id or meta.get("run_id") or new_run_id(started))
    tfs = _unique(getattr(r, "tf", "") for r in results)
    srcs = _unique(getattr(r, "source", "") for r in results)
    mt: Dict[str, int] = {}
    for r in results:
        u = getattr(r, "oos_usage", None)
        if u is not None and getattr(u, "key", None):
            mt[str(u.key)] = int(getattr(u, "count", 0) or 0)
    return {
        "type": "run",
        "schema": SCHEMA,
        "run_id": rid,
        "started_utc": started,
        "finished_utc": finished,
        "command": str(meta.get("command") or "research"),
        "symbols": [str(s) for s in (meta.get("symbols") or _unique(r.symbol for r in results))],
        "templates": [str(t) for t in (meta.get("templates") or _unique(r.template for r in results))],
        "tf": str(meta.get("tf") or (", ".join(tfs) if tfs else cfg.data.tf)),
        "source": str(meta.get("source") or (", ".join(srcs) if srcs else cfg.data.source)),
        "settings": settings_of(cfg),
        "spec_warnings": [str(w) for w in (list(spec_warnings(cfg)) + list(spec_warnings_g4(cfg)))],
        "n_ideas": len(results),
        "n_ideas_oos": sum(1 for r in results if bool(getattr(r, "oos_used", False))),
        "multiple_testing": mt,
        "failed_symbols": [str(s) for s in (meta.get("failed_symbols") or [])],
        "failed_reasons": {str(k): str(v) for k, v in dict(meta.get("failed_reasons") or {}).items()},
        "version": str(__version__),
    }


# ---------------------------------------------------------------------------
# Schreiben
# ---------------------------------------------------------------------------
def append_jsonl(path: Any, records: Iterable[Mapping[str, Any]]) -> Path:
    """Haengt records als JSON-Zeilen an path an (Ordner werden angelegt). Erst wird alles
    serialisiert (Fehler -> nichts geschrieben), dann Zeile fuer Zeile geschrieben, flush +
    os.fsync. Bestehende Zeilen bleiben unveraendert; endet die Datei nicht mit einem
    Zeilenumbruch (abgebrochener Schreibvorgang), beginnt der Anhang auf einer neuen Zeile."""
    p = Path(path)
    lines = [dumps(r) + "\n" for r in records]
    p.parent.mkdir(parents=True, exist_ok=True)
    needs_nl = False
    if p.exists() and p.stat().st_size > 0:
        with p.open("rb") as fh:
            fh.seek(-1, os.SEEK_END)
            needs_nl = fh.read(1) != b"\n"
    with p.open("a", encoding="utf-8", newline="\n") as fh:
        if needs_nl:
            fh.write("\n")
        for line in lines:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
    return p


def write_run(cfg: Any, results: Sequence[Any], run_meta: Optional[Mapping[str, Any]] = None) -> Path:
    """Schreibt einen kompletten Lauf: idea-Zeilen (Reihenfolge wie results) + eine run-Zeile
    nach <root>/results/<UTC-Datum des Starts>/results.jsonl (append). Rueckgabe: Pfad."""
    run = build_run_record(cfg, results, run_meta)
    ideas = [serialize_result(r, run["run_id"]) for r in results]
    path = results_dir(cfg, run["started_utc"]) / RESULTS_FILENAME
    return append_jsonl(path, ideas + [run])


# ---------------------------------------------------------------------------
# Lesen
# ---------------------------------------------------------------------------
def _check_fields(d: Any, required: Sequence[str], kind: str) -> None:
    if not isinstance(d, dict):
        raise DataError("%s-Eintrag ist kein JSON-Objekt" % kind)
    missing = [k for k in required if k not in d]
    if missing:
        raise DataError("%s-Eintrag: Pflichtfeld(er) fehlen: %s" % (kind, ", ".join(missing)))


def validate_idea(d: Any) -> Dict[str, Any]:
    """Prueft Pflichtfelder und Grundtypen einer idea-Zeile; Fehler -> DataError."""
    _check_fields(d, IDEA_REQUIRED, "idea")
    if d["type"] != "idea":
        raise DataError("idea-Eintrag: type %r statt 'idea'" % (d["type"],))
    for k in ("run_id", "symbol", "template", "verdict", "reason"):
        if not isinstance(d[k], str):
            raise DataError("idea-Eintrag: Feld %r muss Text sein" % k)
    if not isinstance(d["gates"], list) or not all(isinstance(g, dict) for g in d["gates"]):
        raise DataError("idea-Eintrag: 'gates' muss eine Liste von Objekten sein")
    for g in d["gates"]:
        if not isinstance(g.get("gate"), int) or isinstance(g.get("gate"), bool):
            raise DataError("idea-Eintrag: Gate ohne gueltige Nummer")
    return d


def validate_run(d: Any) -> Dict[str, Any]:
    """Prueft Pflichtfelder, schema und Grundtypen einer run-Zeile; Fehler -> DataError."""
    _check_fields(d, RUN_REQUIRED, "run")
    if d["type"] != "run":
        raise DataError("run-Eintrag: type %r statt 'run'" % (d["type"],))
    if d["schema"] != SCHEMA or isinstance(d["schema"], bool):
        raise DataError("run-Eintrag: unbekanntes schema %r (unterstuetzt: %d)" % (d["schema"], SCHEMA))
    if not isinstance(d["run_id"], str) or not d["run_id"]:
        raise DataError("run-Eintrag: run_id fehlt")
    for k in ("n_ideas", "n_ideas_oos"):
        if not isinstance(d[k], int) or isinstance(d[k], bool):
            raise DataError("run-Eintrag: %r muss eine ganze Zahl sein" % k)
    if not isinstance(d["settings"], dict):
        raise DataError("run-Eintrag: 'settings' muss ein Objekt sein")
    return d


def _reject_constant(name: str) -> Any:
    raise ValueError("%s ist im Schema nicht erlaubt (fehlende Werte = null)" % name)


def load_jsonl(path: Any) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Liest results.jsonl -> (runs, ideas) in Dateireihenfolge. Leere Zeilen werden
    uebersprungen; jede ungueltige Zeile -> DataError mit Datei und Zeilennummer."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise DataError("results.jsonl nicht gefunden: %s" % p) from None
    except (OSError, UnicodeDecodeError) as exc:
        raise DataError("results.jsonl nicht lesbar (%s): %s" % (p, exc)) from None
    runs: List[Dict[str, Any]] = []
    ideas: List[Dict[str, Any]] = []
    for no, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            d = json.loads(line, parse_constant=_reject_constant)
        except ValueError as exc:
            raise DataError("%s Zeile %d: kein gueltiges JSON (%s)" % (p, no, exc)) from None
        try:
            kind = d.get("type") if isinstance(d, dict) else None
            if kind == "run":
                runs.append(validate_run(d))
            elif kind == "idea":
                ideas.append(validate_idea(d))
            else:
                raise DataError("unbekannter Zeilentyp %r" % (kind,))
        except DataError as exc:
            raise DataError("%s Zeile %d: %s" % (p, no, exc)) from None
    return runs, ideas


def select_run(runs: Sequence[Mapping[str, Any]], ideas: Sequence[Mapping[str, Any]],
               run_id: Optional[str] = None) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """(run, ideas dieses Laufs in Dateireihenfolge). Standard: letzter vollstaendiger Lauf
    (= letzte run-Zeile); run_id waehlt gezielt. Kein Lauf / unbekannte ID -> DataError."""
    if not runs:
        raise DataError("keine vollstaendige Lauf-Zeile (type 'run') gefunden")
    if run_id is None:
        run = runs[-1]
    else:
        matches = [r for r in runs if r.get("run_id") == run_id]
        if not matches:
            known = ", ".join(str(r.get("run_id")) for r in runs)
            raise DataError("Lauf %r nicht gefunden (vorhanden: %s)" % (run_id, known))
        run = matches[-1]
    rid = run.get("run_id")
    return dict(run), [dict(i) for i in ideas if i.get("run_id") == rid]
