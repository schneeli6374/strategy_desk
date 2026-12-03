"""Ticker-Registry: Hyperliquid-Perps geschnitten mit Binance-USDT-Perps (SPEC §2).

Nur Ticker, die auf BEIDEN Boersen handelbar sind, gelten als existent. Das Mapping
HL-Name -> Binance-Symbol beachtet Kilo-Ticker (z. B. kPEPE -> 1000PEPEUSDT) und
manuelle Overrides aus der Config. Gespeichert wird als state/registry.json (UTF-8).

Dieses Modul importiert data.py NICHT (data.py importiert registry lazy).
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

from . import net
from .config import Config
from .symbols import binance_candidates, normalize_user_symbol

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
BINANCE_EXINFO_URL = "https://fapi.binance.com/fapi/v1/exchangeInfo"

EXCHANGES = ("hyperliquid", "binance")
_EXCHANGE_ALIASES = {
    "hyperliquid": "hyperliquid",
    "hl": "hyperliquid",
    "binance": "binance",
    "binance_perp": "binance",
}
MISSING_MSG = "Registry fehlt, zuerst: python -m strategy_desk registry"


# ---------------------------------------------------------------- Abruf


def fetch_hl_meta(*, session=None, cfg: Optional[Config] = None) -> dict:
    """POST {"type":"meta"} an Hyperliquid -> {"universe": [...]} (roh, ungefiltert)."""
    cfg = cfg or Config()
    data = net.request_json(
        "POST", HL_INFO_URL, json={"type": "meta"}, session=session, net=cfg.net
    )
    if not isinstance(data, dict) or not isinstance(data.get("universe"), list):
        raise net.DataError(
            "Hyperliquid meta: unerwartetes Antwortformat (kein 'universe'), URL %s" % HL_INFO_URL
        )
    return data


def fetch_binance_perps(*, session=None, cfg: Optional[Config] = None) -> Set[str]:
    """Binance-Futures exchangeInfo -> Menge der Symbole mit PERPETUAL, TRADING, USDT."""
    cfg = cfg or Config()
    data = net.request_json("GET", BINANCE_EXINFO_URL, session=session, net=cfg.net)
    if not isinstance(data, dict) or not isinstance(data.get("symbols"), list):
        raise net.DataError(
            "Binance exchangeInfo: unerwartetes Antwortformat (kein 'symbols'), URL %s"
            % BINANCE_EXINFO_URL
        )
    out: Set[str] = set()
    for s in data["symbols"]:
        if not isinstance(s, dict):
            continue
        sym = s.get("symbol")
        if (
            isinstance(sym, str)
            and s.get("contractType") == "PERPETUAL"
            and s.get("status") == "TRADING"
            and s.get("quoteAsset") == "USDT"
        ):
            out.add(sym)
    return out


# ---------------------------------------------------------------- Aufbau


def _hl_names(hl_meta: Any) -> tuple:
    """(aktive Namen, delistete Namen) aus der HL-meta-Antwort."""
    universe = hl_meta.get("universe", []) if isinstance(hl_meta, dict) else []
    active: List[str] = []
    delisted: List[str] = []
    seen: Set[str] = set()
    for item in universe:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name.strip() or name in seen:
            continue
        seen.add(name)
        if item.get("isDelisted") is True:
            delisted.append(name)
        else:
            active.append(name)
    return active, delisted


def _now_iso(now: Optional[datetime]) -> str:
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_registry(
    hl_meta: dict,
    binance_symbols: Iterable[str],
    overrides: Optional[Dict[str, str]] = None,
    now: Optional[datetime] = None,
) -> dict:
    """Schnittmenge HL (ohne delisted) und Binance-USDT-Perps.

    Mapping je HL-Name: zuerst Override (nur wenn das Ziel auf Binance handelbar ist),
    sonst die erste Kandidatin aus symbols.binance_candidates(name), die es auf Binance gibt.
    """
    bset = {str(s) for s in binance_symbols}
    active, delisted = _hl_names(hl_meta)
    ovr: Dict[str, str] = {}
    for k, v in (overrides or {}).items():
        ovr[str(k)] = str(v).strip().upper()

    entries: List[dict] = []
    hl_only: List[str] = []
    ignored: List[str] = []
    for name in active:
        target = None
        o = ovr.get(name)
        if o is None:
            o = ovr.get(normalize_user_symbol(name))
        if o is not None:
            if o in bset:
                target = o
            else:
                ignored.append("%s -> %s" % (name, o))
        if target is None:
            for cand in binance_candidates(name):
                if cand in bset:
                    target = cand
                    break
        if target is None:
            hl_only.append(name)
        else:
            entries.append({"hl": name, "binance": target})

    entries.sort(key=lambda e: e["hl"])
    return {
        "created_utc": _now_iso(now),
        "entries": entries,
        "hl_only": sorted(hl_only),
        "delisted": sorted(delisted),
        "overrides_ignored": sorted(ignored),
        "n_hl": len(active),
        "n_binance": len(bset),
        "n_both": len(entries),
    }


# ---------------------------------------------------------------- Speichern/Laden


def registry_path(cfg: Config) -> Path:
    """Pfad der Registry-Datei (state/<filename>)."""
    return cfg.paths.state / cfg.registry.filename


def save_registry(reg: dict, cfg: Config) -> Path:
    """Atomar speichern (temp-Datei im selben Ordner + os.replace), UTF-8, JSON mit Einrueckung."""
    path = registry_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(reg, indent=2, ensure_ascii=False, sort_keys=False) + "\n"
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


def load_registry(cfg: Config) -> Optional[dict]:
    """Gespeicherte Registry oder None, wenn keine Datei existiert.

    Defekte Datei -> DataError mit Hinweis auf Neuaufbau.
    """
    path = registry_path(cfg)
    if not path.is_file():
        return None
    try:
        reg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise net.DataError(
            "Registry-Datei %s unlesbar (%s); neu aufbauen: python -m strategy_desk registry"
            % (path, type(exc).__name__)
        )
    if not isinstance(reg, dict) or not isinstance(reg.get("entries"), list):
        raise net.DataError(
            "Registry-Datei %s hat ein unerwartetes Format; neu aufbauen: "
            "python -m strategy_desk registry" % path
        )
    return reg


def refresh_registry(cfg: Config, *, session=None) -> dict:
    """HL-meta und Binance-exchangeInfo holen, Registry bauen und speichern."""
    if session is None:
        session = net.default_session()
    hl_meta = fetch_hl_meta(session=session, cfg=cfg)
    bsyms = fetch_binance_perps(session=session, cfg=cfg)
    reg = build_registry(hl_meta, bsyms, overrides=cfg.registry.overrides)
    save_registry(reg, cfg)
    return reg


# ---------------------------------------------------------------- Abfragen


def _find_entry(symbol: str, reg: dict) -> Optional[dict]:
    raw = str(symbol).strip()
    if not raw:
        return None
    entries = [e for e in reg.get("entries", []) if isinstance(e, dict)]
    norm = normalize_user_symbol(raw)
    # 1) exakter HL-Name
    for e in entries:
        if e.get("hl") == raw or e.get("hl") == norm:
            return e
    # 2) Binance-Symbol (BTCUSDT, 1000PEPEUSDT, btc -> BTCUSDT)
    up = raw.upper()
    keys = {up, up + "USDT"}
    for e in entries:
        if str(e.get("binance", "")).upper() in keys:
            return e
    # 3) HL-Name ohne Beachtung der Gross-/Kleinschreibung (kpepe -> kPEPE)
    for e in entries:
        if str(e.get("hl", "")).upper() in (up, norm.upper()):
            return e
    return None


def lookup(symbol: str, cfg: Config, reg: Optional[dict] = None) -> Optional[dict]:
    """Registry-Eintrag {"hl":..., "binance":...} fuer ein Symbol in beliebiger Schreibweise.

    None, wenn kein Eintrag existiert oder (ohne reg) keine Registry-Datei vorhanden ist.
    """
    if reg is None:
        reg = load_registry(cfg)
        if reg is None:
            return None
    return _find_entry(symbol, reg)


def exists(symbol: str, exchange: str, cfg: Config, reg: Optional[dict] = None) -> bool:
    """True, wenn der Ticker in der Registry steht (= auf Hyperliquid UND Binance handelbar).

    exchange: "hyperliquid" oder "binance". Ohne gespeicherte Registry -> DataError.
    """
    ex = _EXCHANGE_ALIASES.get(str(exchange).strip().lower())
    if ex is None:
        raise ValueError(
            "unbekannte Boerse '%s' (erlaubt: %s)" % (exchange, ", ".join(EXCHANGES))
        )
    if reg is None:
        reg = load_registry(cfg)
        if reg is None:
            raise net.DataError(MISSING_MSG)
    return _find_entry(symbol, reg) is not None


NET_SOURCES = ("binance_perp", "binance_spot", "hyperliquid")


def require_tradable(symbol: str, cfg: Config, reg: Optional[dict] = None) -> None:
    """SPEC §2: vor jedem Backtest pruefen, ob Ticker+Boerse existieren.

    Nur fuer Netzquellen (synthetic/csv werden nicht geprueft) und nur bei
    cfg.registry.check. Ticker fehlt -> DataError (Aufrufer ueberspringt das Symbol
    und loggt); Registry-Datei fehlt -> DataError mit MISSING_MSG.
    """
    source = str(cfg.data.source)
    if source not in NET_SOURCES or not getattr(cfg.registry, "check", True):
        return
    exchange = "hyperliquid" if source == "hyperliquid" else "binance"
    if not exists(symbol, exchange, cfg, reg):
        raise net.DataError(
            "%s steht nicht in der Registry (Hyperliquid x Binance) - uebersprungen; "
            "Registry neu aufbauen: python -m strategy_desk registry "
            "(Pruefung abschalten nur fuer Experimente: --set registry.check=false)" % symbol
        )


def binance_symbol_for(symbol: str, cfg: Config) -> Optional[str]:
    """Binance-Symbol laut gespeicherter Registry; None bei fehlender/defekter Datei. Wirft nie."""
    try:
        entry = lookup(symbol, cfg)
        if entry is None:
            return None
        b = entry.get("binance")
        return str(b) if b else None
    except Exception:
        return None
