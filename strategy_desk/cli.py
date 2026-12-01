"""Kommandozeile: python -m strategy_desk <befehl> (SPEC §10).

Phase 1 setzt `registry` und `fetch` um, Phase 2 den Lab-`backtest`; die
uebrigen Befehle sind mit ihren Flags schon angelegt und melden, in welcher
Phase sie kommen (Exit-Code 2).

Regeln (SPEC §0): Konsolenausgabe nur ASCII, Fehler als einzeilige Meldung
ohne Traceback (Exit-Code 1). data.py und registry.py werden erst innerhalb der
Befehlsfunktionen importiert (schneller Start, -h funktioniert immer).
Mit gesetzter Umgebungsvariable DESK_DEBUG=1 werden unerwartete Fehler mit
Traceback weitergereicht (nur zur Fehlersuche).
"""
from __future__ import annotations

import argparse
import os
import sys
import unicodedata
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, TextIO

from .config import DEFAULT_TF, SOURCES, TIMEFRAMES, Config, config_from_args

PROG = "python -m strategy_desk"

# Befehl -> (Kurzbeschreibung, Beispielaufrufe). Reihenfolge = SPEC §10.
COMMANDS: Dict[str, tuple] = {
    "registry": (
        "Ticker-Registry Hyperliquid x Binance aufbauen und anzeigen",
        ["registry", "registry --show", "registry --check kPEPE"],
    ),
    "fetch": (
        "Kerzen laden (Cache in data/, 12 h gueltig)",
        [
            "fetch --symbols BTC ETH --tf 4h --source binance_perp",
            "fetch --symbols BTC --tf 4h --source synthetic --synthetic 0.5",
        ],
    ),
    "backtest": (
        "Lab-Backtest einer Strategie (Equity mit Fees, Slippage, Funding)",
        [
            "backtest --symbols BTC --tf 4h --strategy hold --capital 1000 --leverage 2",
            "backtest --source synthetic --synthetic 0.5 --strategy hold",
        ],
    ),
    "research": (
        "Idee durch die 4 Gates schicken (Phase 4a/4b)",
        ["research --symbols BTC --tf 4h --perm2 1000 --perm4 200 --workers 4"],
    ),
    "nightly": (
        "Nachtlauf: Registry, Daten, Ideen, Gates, Dashboard (Phase 6)",
        ["nightly --symbols BTC ETH SOL --tf 4h"],
    ),
    "paper-tick": (
        "Paper-Engine: neue geschlossene Bars verarbeiten (Phase 7a)",
        ["paper-tick"],
    ),
    "promote": (
        "Strategie eine Stufe hoeher setzen, nur mit --approve (Phase 7b)",
        ["promote --strategy <name> --approve"],
    ),
    "recheck": (
        "Woechentlicher Re-Check (Gate 3+4) aktiver Strategien (Phase 7b)",
        ["recheck"],
    ),
    "status": (
        "Tabelle aller Strategien mit Stufe, Paper-PF, Drift-z (Phase 7b)",
        ["status"],
    ),
    "kill": (
        "Kill-Switch setzen: Datei state/KILL stoppt alles (Phase 7a)",
        ["kill"],
    ),
    "unkill": (
        "Kill-Switch aufheben (Phase 7a)",
        ["unkill"],
    ),
    "selftest": (
        "Selbsttest (Phase 8)",
        ["selftest", "selftest --full"],
    ),
}

# Platzhalter-Befehle -> Phase, in der sie umgesetzt werden
PLACEHOLDERS: Dict[str, str] = {
    "research": "4a (Gate 1+2) und 4b (Gate 3+4)",
    "nightly": "6",
    "paper-tick": "7a",
    "kill": "7a",
    "unkill": "7a",
    "promote": "7b",
    "recheck": "7b",
    "status": "7b",
    "selftest": "8",
}

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_PLACEHOLDER = 2


# ---------------------------------------------------------------- Ausgabe (nur ASCII)

_ASCII_MAP = {
    "ä": "ae", "ö": "oe", "ü": "ue",
    "Ä": "Ae", "Ö": "Oe", "Ü": "Ue",
    "ß": "ss",
    "→": "->", "←": "<-", "↔": "<->", "⇒": "=>",
    "–": "-", "—": "-", "−": "-",
    "‘": "'", "’": "'", "‚": "'",
    "“": '"', "”": '"', "„": '"',
    "…": "...", "·": "*", "≥": ">=", "≤": "<=",
    " ": " ", "≈": "~", "×": "x",
}


def to_ascii(text: object) -> str:
    """Beliebigen Text sicher in ASCII umwandeln (Umlaute -> ae/oe/ue, Rest -> '?')."""
    s = str(text)
    if s.isascii():
        return s
    s = "".join(_ASCII_MAP.get(ch, ch) for ch in s)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return s.encode("ascii", "replace").decode("ascii")


def out(text: object = "", stream: Optional[TextIO] = None) -> None:
    stream = stream if stream is not None else sys.stdout
    stream.write(to_ascii(text) + "\n")


def err(text: object) -> None:
    out(text, sys.stderr)


# ---------------------------------------------------------------- Parser

def _epilog(name: str) -> str:
    examples = COMMANDS[name][1]
    head = "Beispiel:" if len(examples) == 1 else "Beispiele:"
    lines = [head] + ["  %s %s" % (PROG, ex) for ex in examples]
    if name in PLACEHOLDERS:
        lines += ["", "Hinweis: Befehl kommt in Phase %s (Flags schon vorhanden)." % PLACEHOLDERS[name]]
    return "\n".join(lines)


def _main_epilog() -> str:
    width = max(len(n) for n in COMMANDS)
    lines = ["Befehle mit Beispielaufruf:"]
    for name, (_desc, examples) in COMMANDS.items():
        lines.append("  %-*s  %s %s" % (width, name, PROG, examples[0]))
    lines += [
        "",
        "Hilfe zu einem Befehl: %s <befehl> -h" % PROG,
        "Kein Finanzrat. Keine echte Order-Ausfuehrung, nur Paper.",
    ]
    return "\n".join(lines)


def _root_parent() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument(
        "--root", default=None, metavar="ORDNER",
        help="Projektordner fuer data/ state/ results/ logs/ (Standard: Ordner des Pakets)",
    )
    p.add_argument(
        "--set", dest="set", action="append", default=None, metavar="FELD=WERT",
        help="beliebige Config-Einstellung ueberschreiben, mehrfach moeglich, "
             "z. B. --set data.cache_hours=6 --set net.retries=2",
    )
    return p


def _data_parent() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    g = p.add_argument_group("Daten")
    g.add_argument("--symbols", nargs="+", default=None, metavar="SYM",
                   help="Ticker, z. B. BTC ETH kPEPE (Standard: BTC)")
    g.add_argument("--tf", choices=list(TIMEFRAMES), default=None,
                   help="Timeframe (Standard: %s)" % DEFAULT_TF)
    g.add_argument("--source", choices=list(SOURCES), default=None,
                   help="Datenquelle (Standard: binance_perp)")
    g.add_argument("--synthetic", type=float, default=None, metavar="EDGE",
                   help="Zufallsmarkt mit eingepflanztem Trend-Edge EDGE (0 = reiner Zufall); "
                        "setzt --source synthetic, falls nicht angegeben")
    g.add_argument("--seed", type=int, default=None,
                   help="Seed fuer synthetic (Standard: 42)")
    g.add_argument("--csv", default=None, metavar="DATEI",
                   help="eigene CSV-Datei mit Spalten t,o,h,l,c (setzt --source csv)")
    g.add_argument("--refresh", action="store_true", default=None,
                   help="Cache ignorieren und komplett neu laden")
    return p


def _research_parent() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    g = p.add_argument_group("Forschung")
    g.add_argument("--train-days", dest="train_days", type=int, default=None, metavar="TAGE",
                   help="Laenge des ersten Trainingsfensters in Tagen (Standard: 1460)")
    g.add_argument("--perm2", type=int, default=None, metavar="N",
                   help="Permutationen Gate 2 (Standard: 1000)")
    g.add_argument("--perm4", type=int, default=None, metavar="N",
                   help="Permutationen Gate 4 (Standard: 200)")
    g.add_argument("--workers", type=int, default=None, metavar="N",
                   help="Prozesse fuer Permutationen (Standard: 1)")
    return p


def build_parser() -> argparse.ArgumentParser:
    fmt = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="strategy_desk - 24/7 Strategy Research Desk mit 4-Gate-Validierung "
                    "fuer Krypto-Perpetuals (Hyperliquid).",
        epilog=_main_epilog(),
        formatter_class=fmt,
    )
    from . import __version__

    parser.add_argument("--version", action="version", version="strategy_desk %s" % __version__)
    sub = parser.add_subparsers(dest="command", metavar="<befehl>", title="Befehle")

    root_p = _root_parent()
    data_p = _data_parent()
    research_p = _research_parent()

    def add(name: str, parents: List[argparse.ArgumentParser]) -> argparse.ArgumentParser:
        desc = COMMANDS[name][0]
        return sub.add_parser(
            name, help=desc, description=desc, epilog=_epilog(name),
            formatter_class=fmt, parents=parents,
        )

    p = add("registry", [root_p])
    p.add_argument("--show", action="store_true",
                   help="nur die gespeicherte Registry anzeigen (offline, kein Abruf)")
    p.add_argument("--check", default=None, metavar="SYMBOL",
                   help="pruefen, ob SYMBOL auf Hyperliquid und Binance existiert "
                        "(offline, gespeicherte Registry; Exit-Code 0 = auf beiden, 1 = nein)")
    p.set_defaults(func=cmd_registry)

    p = add("fetch", [root_p, data_p])
    p.set_defaults(func=cmd_fetch)

    p = add("backtest", [root_p, data_p])
    g = p.add_argument_group("Backtest")
    g.add_argument("--strategy", default=None, metavar="NAME",
                   help="Strategie (Standard: hold = immer long; Templates wie ema_cross "
                        "folgen in Phase 3)")
    g.add_argument("--params", nargs="*", default=None, metavar="K=V",
                   help="Parameter der Strategie, z. B. fast=20 mult=2.5 (hold ignoriert sie)")
    g.add_argument("--capital", type=float, default=None, help="Startkapital (Standard: 1000)")
    g.add_argument("--leverage", type=float, default=None, help="Hebel (Standard: 2)")
    g.add_argument("--size", type=float, default=None,
                   help="Anteil des freien Kapitals je Position (Standard: 0.95)")
    g.add_argument("--months", type=int, default=None,
                   help="Fenster: letzte N Monate (Standard: 12)")
    p.set_defaults(func=cmd_backtest)

    p = add("research", [root_p, data_p, research_p])
    g = p.add_argument_group("Research")
    g.add_argument("--strategy", default=None, metavar="TEMPLATE",
                   help="Template, z. B. ema_cross donchian rsi_revert zscore_revert tsmom")
    g.add_argument("--objective", choices=["pf", "sharpe"], default=None,
                   help="Optimierungsziel (Standard: pf)")
    p.set_defaults(func=None)

    p = add("nightly", [root_p, data_p, research_p])
    g = p.add_argument_group("Nachtlauf")
    g.add_argument("--ideas", type=int, default=None, metavar="N",
                   help="Anzahl Ideen (Standard: 10)")
    g.add_argument("--no-registry", dest="no_registry", action="store_true",
                   help="Registry nicht neu aufbauen")
    p.set_defaults(func=None)

    p = add("paper-tick", [root_p])
    p.set_defaults(func=None)

    p = add("promote", [root_p])
    p.add_argument("--strategy", default=None, metavar="NAME", help="Name der Strategie")
    p.add_argument("--approve", action="store_true",
                   help="ausdrueckliche Freigabe (Pflicht fuer jede Promotion)")
    p.set_defaults(func=None)

    p = add("recheck", [root_p, research_p])
    p.add_argument("--strategy", default=None, metavar="NAME",
                   help="nur diese Strategie pruefen (Standard: alle aktiven)")
    p.set_defaults(func=None)

    p = add("status", [root_p])
    p.set_defaults(func=None)

    p = add("kill", [root_p])
    p.add_argument("--reason", default=None, help="Grund (wird in state/KILL geschrieben)")
    p.set_defaults(func=None)

    p = add("unkill", [root_p])
    p.set_defaults(func=None)

    p = add("selftest", [root_p])
    p.add_argument("--full", action="store_true",
                   help="vollstaendiger Selbsttest inkl. langsamer Pruefungen")
    p.set_defaults(func=None)

    return parser


# ---------------------------------------------------------------- Befehle

def _fmt_time(ts) -> str:
    try:
        return ts.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(ts)


def cmd_fetch(args: argparse.Namespace, cfg: Config) -> int:
    from . import data
    from .net import DataError

    failed = 0
    for sym in cfg.data.symbols:
        try:
            bars = data.load_bars(sym, cfg)
        except DataError as exc:
            failed += 1
            err("FEHLER %s: %s" % (sym, exc))
            continue
        meta = getattr(bars, "meta", None) or {}
        n = len(bars)
        if n:
            span = "%s -> %s UTC" % (_fmt_time(bars.df.index[0]), _fmt_time(bars.df.index[-1]))
        else:
            span = "keine Bars"
        path = meta.get("path")
        out("%-8s %-12s %-4s bars=%-7d %s  cache=%s  datei=%s" % (
            getattr(bars, "symbol", sym), getattr(bars, "source", cfg.data.source),
            getattr(bars, "tf", cfg.data.tf), n, span,
            meta.get("cache", "-"), path if path else "-",
        ))
        notice = meta.get("notice")
        if notice:
            out("  Hinweis: %s" % notice)
    if failed:
        err("%d von %d Symbolen fehlgeschlagen." % (failed, len(cfg.data.symbols)))
        return EXIT_ERROR
    return EXIT_OK


def _registry_path(cfg: Config) -> Path:
    return cfg.paths.state / cfg.registry.filename


def _print_registry(reg: dict, cfg: Config) -> None:
    entries = list(reg.get("entries") or [])
    out("Registry erstellt (UTC): %s" % reg.get("created_utc", "-"))
    out("Hyperliquid: %s  Binance-USDT-Perps: %s  auf beiden: %s" % (
        reg.get("n_hl", "-"), reg.get("n_binance", "-"), reg.get("n_both", len(entries))))

    def renamed(e: dict) -> bool:
        return str(e.get("binance", "")) != "%sUSDT" % e.get("hl", "")

    special = [e for e in entries if renamed(e)]
    plain = [e for e in entries if not renamed(e)]
    width = max([len(str(e.get("hl", ""))) for e in entries] + [2])
    out("")
    out("%-*s    %s" % (width, "HL", "Binance"))
    for e in special:
        out("%-*s -> %s   (abweichender Name)" % (width, e.get("hl"), e.get("binance")))
    for e in plain:
        out("%-*s -> %s" % (width, e.get("hl"), e.get("binance")))
    hl_only = reg.get("hl_only") or []
    if hl_only:
        out("")
        out("Nur auf Hyperliquid (%d, nicht testbar): %s" % (len(hl_only), " ".join(map(str, hl_only))))
    out("")
    out("Datei: %s" % _registry_path(cfg))


def cmd_registry(args: argparse.Namespace, cfg: Config) -> int:
    from . import registry
    from .net import DataError

    if args.show or args.check:
        reg = registry.load_registry(cfg)
        if reg is None:
            raise DataError("Registry fehlt (%s), zuerst: %s registry" % (_registry_path(cfg), PROG))
        if args.show:
            _print_registry(reg, cfg)
        if args.check:
            sym = args.check
            from .symbols import normalize_user_symbol

            both = registry.exists(sym, "hyperliquid", cfg, reg=reg)
            entry = registry.lookup(sym, cfg, reg=reg)
            norm = normalize_user_symbol(sym)
            hl_only = {str(x).lower() for x in reg.get("hl_only", [])}
            on_hl = both or norm.lower() in hl_only
            yn = lambda b: "ja" if b else "nein"  # noqa: E731
            if both and entry:
                out("%s: hyperliquid=ja (%s) binance=ja (%s) -> testbar" % (sym, entry["hl"], entry["binance"]))
            else:
                out("%s: hyperliquid=%s binance=nein -> nicht testbar (nicht auf beiden Boersen)" % (sym, yn(on_hl)))
            return EXIT_OK if both else EXIT_ERROR
        return EXIT_OK

    out("Registry wird neu aufgebaut (Hyperliquid meta + Binance exchangeInfo) ...")
    reg = registry.refresh_registry(cfg)
    _print_registry(reg, cfg)
    return EXIT_OK


def cmd_backtest(args: argparse.Namespace, cfg: Config) -> int:
    """Lab-Backtest je Symbol (SPEC §3): Equity-Schleife mit Fees, Slippage, Funding."""
    from . import lab
    from .net import DataError

    params = lab.parse_params(getattr(args, "params", None))  # Fehlformat -> ValueError
    lab.get_position_fn(cfg.lab.strategy)  # unbekannte Strategie -> ValueError (vor dem Laden)
    if params and cfg.lab.strategy in lab.PARAMLESS_STRATEGIES:
        out("Hinweis: Strategie '%s' hat keine Parameter - --params %s wird ignoriert." % (
            cfg.lab.strategy, lab.format_params(params)))
    failed = 0
    printed = False
    for sym in cfg.data.symbols:
        try:
            res, bars, _info = lab.run_backtest(sym, cfg, params=params)
        except DataError as exc:
            failed += 1
            err("FEHLER %s: %s" % (sym, exc))
            continue
        if printed:
            out("")
        out(lab.format_result(res, getattr(bars, "symbol", sym), cfg))
        printed = True
    if failed:
        err("%d von %d Symbolen fehlgeschlagen." % (failed, len(cfg.data.symbols)))
        return EXIT_ERROR
    return EXIT_OK


def cmd_placeholder(name: str) -> int:
    out("Befehl '%s' kommt in Phase %s." % (name, PLACEHOLDERS[name]))
    return EXIT_PLACEHOLDER


# ---------------------------------------------------------------- Einstieg

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:  # -h, --version, ungueltige Flags (argparse)
        code = exc.code
        if code is None:
            return EXIT_OK
        return code if isinstance(code, int) else EXIT_ERROR

    if not args.command:
        parser.print_help()
        return EXIT_OK

    from .net import DataError

    try:
        cfg = config_from_args(args)  # prueft Flags auch fuer Platzhalter-Befehle
        if args.command in PLACEHOLDERS:
            return cmd_placeholder(args.command)
        func: Callable[[argparse.Namespace, Config], int] = args.func
        return int(func(args, cfg))
    except (DataError, ValueError) as exc:
        err("FEHLER: %s" % exc)
        return EXIT_ERROR
    except KeyboardInterrupt:
        err("Abgebrochen.")
        return 130
    except Exception as exc:  # unerwartet: trotzdem kein Traceback (ausser DESK_DEBUG)
        if os.environ.get("DESK_DEBUG"):
            raise
        err("FEHLER (%s): %s" % (type(exc).__name__, exc))
        return EXIT_ERROR
