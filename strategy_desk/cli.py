"""Kommandozeile: python -m strategy_desk <befehl> (SPEC §10).

Phase 1 setzt `registry` und `fetch` um, Phase 2 den Lab-`backtest`, Phase 4a/4b
`research` (Gate 1 -> 4 mit OOS-Nutzungszaehler), Phase 6 `nightly` (Ablauf in
nightly.py, Ideen aus ideas.py, Scheduler-Hilfe aus scheduler.py), Phase 7a `paper-tick` (Ablauf in
paper.py, Drift-Kill in drift.py), Phase 7b promote/recheck/status/kill/unkill und Phase 8
`selftest` (die 6 Pflichttests aus SPEC §11 ohne pytest, Ablauf in selftest.py). Alle
Befehle sind umgesetzt; der Platzhalter-Mechanismus (PLACEHOLDERS, Exit-Code 2) bleibt fuer
kuenftige Befehle erhalten und ist derzeit leer.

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
import textwrap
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
            "backtest --symbols BTC --tf 4h --strategy ema_cross --params fast=20 mult=2.5",
            "backtest --symbols ETH --tf 4h --strategy donchian --params n=55",
            "backtest --source synthetic --synthetic 0.5 --strategy tsmom --params n=50",
            "backtest --symbols BTC --tf 4h --strategy hold --capital 1000 --leverage 2",
        ],
    ),
    "research": (
        "Idee durch die 4 Gates schicken",
        [
            "research --source synthetic --synthetic 0.5 --perm2 100 --perm4 50 --workers 1",
            "research --symbols BTC --tf 4h --perm2 1000 --perm4 200 --workers 4",
            "research --symbols BTC ETH --strategy tsmom,donchian --objective sharpe",
            "research --rebuild results/2026-12-02/results.jsonl",
        ],
    ),
    "nightly": (
        "Nachtlauf: Registry, Daten, Ideen, Gates 1-4, Dashboard, desk.json",
        [
            "nightly --symbols BTC ETH SOL --tf 4h",
            "nightly --source synthetic --synthetic 0.5 --perm2 100 --perm4 50 --ideas 3 --allow-nonspec",
            "nightly --show-ideas",
            "nightly --scheduler",
        ],
    ),
    "paper-tick": (
        "Paper-Engine: neue geschlossene Bars aller aktiven Strategien buchen (nur Paper)",
        ["paper-tick", "paper-tick --scheduler"],
    ),
    "promote": (
        "Strategie genau eine Stufe hoeher setzen (lab->paper->match->live_small->full) oder --retire",
        [
            'promote --strategy "BTC|ema_cross|fast=10,mult=1.5"',
            'promote --strategy "BTC|ema_cross|fast=10,mult=1.5" --approve',
            'promote --strategy "BTC|ema_cross|fast=10,mult=1.5" --retire --reason "Edge-verfallen"',
        ],
    ),
    "recheck": (
        "Woechentlicher Re-Check (Gate 3+4) aktiver Strategien, stuft bei Durchfall ins Labor zurueck",
        ['recheck', 'recheck --strategy "BTC|ema_cross|fast=10,mult=1.5"', "recheck --scheduler"],
    ),
    "status": (
        "Tabelle aller Strategien: Stufe, Tage in Stufe, Paper-PF/-Return, Drift-z, Recheck (nur lesend)",
        ["status", "status --root ./mein_desk"],
    ),
    "kill": (
        "Kill-Switch setzen: Datei state/KILL stoppt paper-tick und sperrt promote",
        ['kill --reason "Wartung"', "kill"],
    ),
    "unkill": (
        "Kill-Switch aufheben (state/KILL entfernen)",
        ["unkill"],
    ),
    "selftest": (
        "Selbsttest: die 6 Pflichttests aus SPEC 11 (Kausalitaet ... Walk-forward), ohne pytest",
        ["selftest", "selftest --full"],
    ),
}

# Platzhalter-Befehle -> Phase, in der sie umgesetzt werden (seit Phase 8 leer)
PLACEHOLDERS: Dict[str, str] = {}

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
    if name in COMMAND_NOTES:
        lines += [""] + list(COMMAND_NOTES[name])
    return "\n".join(lines)


# Zusatz-Hinweise in der Hilfe einzelner Befehle (nach den Beispielen)
COMMAND_NOTES: Dict[str, tuple] = {
    "selftest": (
        "Laeuft ohne pytest (auch iPad/a-Shell), offline, nur im Speicher, feste Seeds.",
        "Prueft: 1 Kausalitaet (jedes Template), 2 Permutations-Invarianten, 3 Buchhaltung",
        "(Long = ln(End/Start)), 4 Null-Test (Gate 2 auf reinem Zufall: keine systematisch",
        "kleinen p-Werte), 5 Plant-Test (eingepflanzter Trend besteht Gate 2), 6 Walk-forward",
        "(Folds ohne Ueberlappung, keine OOS-Daten in der Parameterwahl).",
        "Standard: reduzierte Permutationen (40 x 99 bzw. 6 x 99), meist unter 1 Minute;",
        "--full: 60 x 199 bzw. 12 x 199, dauert deutlich laenger.",
        "Ausgabe je Test [OK]/[FEHLT], am Ende 'N/6 bestanden'. Exit-Code 0 = alle bestanden, 1 = sonst.",
    ),
    "recheck": (
        "Rechnet fuer jede aktive Strategie (paper/match/live_small/full) Gate 3 + Gate 4 auf den",
        "neuesten Daten neu (gleiche Funktionen/Config wie research, Teil-Gitter aus idea.axes).",
        "Durchfall oder Drift-Kill -> Stufe lab ('zurueck ins Labor'); nie nach oben.",
        "Ergebnis in desk.json unter last_recheck. Zaehlt nicht im OOS-Nutzungszaehler.",
        "--strategy: exakte Strategie-ID (keine Template-Liste). --train-days/--perm4/--workers",
        "wie bei research. Exit-Code 0 = alles gerechnet (auch bei Herabstufungen),",
        "1 = Daten-/Schreibfehler, insufficient_data oder unbekannte ID.",
        "Woechentlich per Scheduler (--scheduler; run_recheck.bat/.sh schreiben nach logs/).",
    ),
    "promote": (
        "Genau eine Stufe je Aufruf, nie automatisch nach oben:",
        "  lab->paper: nur nach neuer nightly-Bestaetigung (alter Ledger wird archiviert, kein Nachholen)",
        "  paper->match: >= 14 Tage Paper, >= 1 Trade, n >= 20, Drift-z >= -2, Drawdown im WF-Rahmen",
        "  match->live_small, live_small->full: NUR mit --approve (+ dieselben Pruefungen; full erst",
        "  nach >= 28 Tagen live_small). Echtgeld-Handel ist nicht Teil dieses Projekts - reine Buchhaltung.",
        "  retired ist endgueltig. KILL aktiv -> jede Befoerderung abgelehnt. Exit 0 = geaendert, 1 = abgelehnt.",
    ),
    "status": (
        "Kopf: Portfolio-Equity, KILL ja/nein, Tagesverlust-Sperre ja/nein, offene Positionen x/max.",
        "Tabelle sortiert nach Stufe (lab, paper, match, live_small, full, retired), dann ID;",
        "n/a, wo keine Grundlage existiert (kein Ledger, keine Returns, Drift-z nicht berechenbar).",
        "'*' bei Letzter Recheck = faellig (aelter als promo.recheck_days oder nie).",
        "Lange IDs werden in der Tabelle gekuerzt; die vollen IDs (fuer promote --strategy)",
        "stehen darunter. Liest nur - einzige Ausnahme: ein offenes paper-tick-Journal wird",
        "zuerst angewendet. Exit-Code 0, beschaedigte desk.json/Ledger -> Meldung, Exit-Code 1.",
    ),
    "paper-tick": (
        "Verarbeitet je aktiver Strategie aus state/desk.json (Stufe paper/match/live_small/full,",
        "alle NUR als Paper gebucht - nie echte Orders) alle neuen geschlossenen Bars:",
        "Fills zum Close inkl. Fee/Slippage, Funding, Risiko-Regeln (10 % je Trade, max. 1 %",
        "Risiko bei 5 % Worst-Case, Tagesverlust 3 %, max. 5 offene Positionen), Re-Optimierung",
        "alle 30 Tage (Plateau-Mitte, 4 Jahre) und Drift-Kill (z < -3 oder Drawdown > 1.5 x WF).",
        "Ledger je Strategie unter state/paper/, Portfolio in state/paper/portfolio.json.",
        "Idempotent: jede Bar wird genau einmal gebucht - mehrfach taeglich aufrufbar, ideal",
        "stuendlich per Scheduler (--scheduler zeigt die Befehle, richtet nichts ein;",
        "run_paper_tick.bat / run_paper_tick.sh schreiben ein Log nach logs/).",
        "Neue Strategie: erster Tick legt den Ledger an, kein Rueckwaerts-Handel.",
        "KILL: existiert state/KILL, wird nichts geladen, gebucht oder geschrieben (Alarm,",
        "Exit-Code 0). Nach Entfernen der Datei holt der naechste Tick die verpassten Bars nach.",
        "Exit-Code 0 = durchgelaufen (auch ohne aktive Strategien oder bei KILL), 1 = Fehler",
        "(z. B. beschaedigte Ledger-/desk.json, Datenfehler).",
    ),
    "research": (
        "Ablauf je Symbol x Template (Reihenfolge fest, Abbruch beim ersten Durchfall):",
        "Datenaufteilung (erste --train-days Tage = Entwicklungsfenster, Rest =",
        "Walk-forward-Bereich, mind. gates.wf_min_days Tage, sonst insufficient_data),",
        "Gate 1 (In-sample, Plateau-Mitte), Gate 2 (--perm2 Permutationen des",
        "Entwicklungsfensters, p < gates.g2_alpha), Gate 3 (Walk-forward: auf den letzten",
        "--train-days Tagen optimieren, gates.wf_step_days Tage handeln, weiterrollen),",
        "Gate 4 (--perm4 Permutationen nur des Walk-forward-Bereichs, je Version kompletter",
        "Walk-forward; p < 5 % bei OOS < 2 Jahren, sonst p < 1 %).",
        "Gate 4 ist langsam (je Permutation ein kompletter Walk-forward): lange Laeufe",
        "vor dem Schlafen starten, z. B. --perm4 200 --workers <CPU-Kerne - 1>.",
        "Jedes Template wird unabhaengig bewertet, nie nach OOS-Ergebnissen ausgewaehlt.",
        "Jede Idee, die Gate 3 erreicht, zaehlt im OOS-Nutzungszaehler state/oos_usage.json",
        "(Multiple Testing, SPEC 13); ab 2 Ideen auf demselben OOS-Fenster gibt es eine Warnung.",
        "--strategy: ein Template oder Komma-Liste (Standard: alle). --workers N rechnet",
        "die Permutationen parallel (gleiche Zahlen wie --workers 1).",
        "Exit-Code 0 = Lauf technisch durchgelaufen (auch wenn alles abgelehnt oder",
        "insufficient_data), 1 = Fehler (Daten nicht ladbar, Template-Fehler, Zaehler-Datei",
        "beschaedigt).",
        "Ergebnisse: jeder Lauf haengt seine Zeilen an <root>/results/<UTC-Datum>/results.jsonl an",
        "(nie ueberschrieben) und schreibt daneben dashboard.html und brief.md (zeigen den",
        "letzten Lauf der Datei). --rebuild PFAD erzeugt dashboard.html und brief.md aus einer",
        "vorhandenen results.jsonl (oder ihrem Ordner) neu - ohne Rechnen, ohne Daten zu laden;",
        "--run-id ID waehlt einen frueheren Lauf (Standard: der letzte), z. B.:",
        "  %s research --rebuild results/2026-12-02/results.jsonl" % PROG,
        "Schneller Probelauf (kurzes Entwicklungsfenster, wenige Permutationen):",
        "  %s research --source synthetic --synthetic 0.5 --train-days 365 "
        "--set gates.wf_min_days=90 --perm2 100 --perm4 100" % PROG,
    ),
    "nightly": (
        "Ablauf (SPEC 8, feste Reihenfolge, jeder Schritt mit UTC-Zeitstempel):",
        "1. Registry auffrischen (nur binance_perp/binance_spot/hyperliquid; Abruf-Fehler ->",
        "   gespeicherte Registry; keine Registry -> alle Symbole uebersprungen, SPEC 2),",
        "2. Symbole pruefen (Hyperliquid x Binance), 3. Daten nachladen,",
        "4. Ideen erzeugen (Anthropic-API mit ANTHROPIC_API_KEY, Modell DESK_MODEL; ohne Key",
        "   oder bei API-Fehler die eingebaute Ideenliste; Ideen ohne konkreten Verlierer oder",
        "   mit unbekanntem Template werden verworfen und geloggt),",
        "5. je Idee x Symbol Gate 1-4 (jede Idee fuer sich, nie nach OOS-Ergebnissen",
        "   ausgewaehlt; jede Idee zaehlt im OOS-Nutzungszaehler state/oos_usage.json),",
        "6. results.jsonl + dashboard.html + brief.md (wie research),",
        "7. Ueberlebende -> state/desk.json mit Stufe paper (bestehende Stufen bleiben,",
        "   retired bleibt retired).",
        "Nicht SPEC-konforme Laeufe (z. B. --perm2 < 1000, --perm4 < 200, --train-days != 1460)",
        "tragen nichts in desk.json ein - ausser mit --allow-nonspec (Tests/Demo).",
        "Fehler einer Idee oder eines Symbols stoppen den Lauf nicht; der Bericht wird immer",
        "geschrieben. Exit-Code 0 = durchgelaufen (auch ohne Ueberlebende), 1 = Fehler",
        "(Daten/Registry/Idee mit Urteil fehler/Schreibfehler, beschaedigte desk.json).",
        "--show-ideas zeigt nur die aktuelle Ideenliste (inkl. verworfener) und speichert",
        "state/ideas_latest.json - keine Gates. --scheduler zeigt die Befehle fuer Windows",
        "(schtasks) und cron (21:00) - es wird nichts eingerichtet. Gate 4 ist langsam:",
        "lange Laeufe vor dem Schlafen starten (run_nightly.bat / run_nightly.sh schreiben",
        "ein Log nach logs/).",
    ),
}


def _backtest_templates_text() -> str:
    """Template-Liste fuer die backtest-Hilfe (erst beim Anzeigen gebaut: schneller Start).

    Ist das Paket strategies nicht ladbar, erscheint ein Hinweis statt der Liste
    (-h funktioniert immer).
    """
    lines = ["Strategien (--strategy NAME, --params K=V ...):",
             "  hold  immer long, keine Parameter (Platzhalter)"]
    try:
        from . import strategies

        templates = [strategies.get(n) for n in strategies.names()]
    except Exception as exc:  # pragma: no cover - nur bei defekter Installation
        lines.append("  (Templates nicht ladbar: %s)" % exc)
        return "\n".join(lines)
    width = max([len(t.name) for t in templates] + [4])
    lines[1] = "  %-*s  immer long, keine Parameter (Platzhalter)" % (width, "hold")
    pad = " " * (width + 4)
    for t in templates:
        desc = textwrap.wrap(t.description, width=max(30, 78 - len(pad)), break_on_hyphens=False) or [""]
        lines.append("  %-*s  %s" % (width, t.name, desc[0]))
        lines += [pad + d for d in desc[1:]]
        for key, vals in t.axes.items():
            lines.append("  %-*s    %s: %s (Standard %s, erlaubt %s..%s)" % (
                width, "", key, " ".join(_fmt_num(v) for v in vals), _fmt_num(t.defaults[key]),
                _fmt_num(vals[0]), _fmt_num(vals[-1])))
    lines += [
        "Fehlende Parameter = Standardwert; Werte ausserhalb des Bereichs oder unbekannte",
        "Namen -> Fehler (Exit-Code 1). ema_cross: slow = fast * mult kaufmaennisch gerundet.",
    ]
    return "\n".join(lines)


def _fmt_num(v: object) -> str:
    return repr(v) if isinstance(v, float) else str(v)


class _CliParser(argparse.ArgumentParser):
    """ArgumentParser mit optionalem Zusatz-Epilog, der erst beim Anzeigen der Hilfe entsteht."""

    def __init__(self, *args, lazy_epilog: Optional[Callable[[], str]] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._lazy_epilog = lazy_epilog
        self._base_epilog = self.epilog

    def format_help(self) -> str:
        if self._lazy_epilog is not None:
            extra = self._lazy_epilog()
            self.epilog = "%s\n\n%s" % (extra, self._base_epilog) if self._base_epilog else extra
        return super().format_help()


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
        help="Projektordner fuer data/ state/ results/ logs/ (Standard: Repo-Ordner, der strategy_desk/ enthaelt)",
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
        allow_abbrev=False,  # keine abgekuerzten Flags (z. B. --a fuer --approve)
    )
    from . import __version__

    parser.add_argument("--version", action="version", version="strategy_desk %s" % __version__)
    sub = parser.add_subparsers(dest="command", metavar="<befehl>", title="Befehle",
                                parser_class=_CliParser)

    root_p = _root_parent()
    data_p = _data_parent()
    research_p = _research_parent()

    def add(name: str, parents: List[argparse.ArgumentParser], **extra) -> argparse.ArgumentParser:
        desc = COMMANDS[name][0]
        return sub.add_parser(
            name, help=desc, description=desc, epilog=_epilog(name),
            formatter_class=fmt, parents=parents, allow_abbrev=False, **extra,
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

    p = add("backtest", [root_p, data_p], lazy_epilog=_backtest_templates_text)
    g = p.add_argument_group("Backtest")
    g.add_argument("--strategy", default=None, metavar="NAME",
                   help="Strategie: hold (Standard, immer long) oder ein Template "
                        "(Liste mit Parametern unten)")
    g.add_argument("--params", nargs="*", default=None, metavar="K=V",
                   help="Parameter des Templates, z. B. fast=20 mult=2.5; fehlende = Standardwert "
                        "(hold ignoriert sie)")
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
                   help="Template oder Komma-Liste, z. B. tsmom oder ema_cross,donchian "
                        "(Standard: alle: ema_cross donchian rsi_revert zscore_revert tsmom)")
    g.add_argument("--objective", choices=["pf", "sharpe"], default=None,
                   help="Optimierungsziel (Standard: pf)")
    g = p.add_argument_group("Ergebnisse neu erzeugen")
    g.add_argument("--rebuild", default=None, metavar="PFAD",
                   help="nichts rechnen: dashboard.html und brief.md aus PFAD (results.jsonl oder "
                        "ihr Ordner) neu schreiben, z. B. --rebuild results/2026-12-02/results.jsonl")
    g.add_argument("--run-id", dest="run_id", default=None, metavar="ID",
                   help="mit --rebuild: diesen Lauf zeigen (Standard: letzter Lauf der Datei)")
    p.set_defaults(func=cmd_research)

    p = add("nightly", [root_p, data_p, research_p])
    g = p.add_argument_group("Nachtlauf")
    g.add_argument("--ideas", type=int, default=None, metavar="N",
                   help="Anzahl Ideen (Standard: 10)")
    g.add_argument("--no-registry", dest="no_registry", action="store_true",
                   help="Registry nicht neu abrufen, gespeicherte benutzen")
    g.add_argument("--allow-nonspec", dest="allow_nonspec", action="store_true",
                   help="Ueberlebende auch bei nicht SPEC-konformen Einstellungen in desk.json "
                        "eintragen (nur Tests/Demo; Warnungen werden im Eintrag gespeichert)")
    g.add_argument("--show-ideas", dest="show_ideas", action="store_true",
                   help="nur die aktuelle Ideenliste zeigen und state/ideas_latest.json speichern "
                        "(keine Gates)")
    g.add_argument("--scheduler", action="store_true",
                   help="Befehle fuer Windows-Aufgabenplanung und cron anzeigen (richtet nichts ein)")
    p.set_defaults(func=cmd_nightly)

    p = add("paper-tick", [root_p])
    g = p.add_argument_group("Paper-Tick")
    g.add_argument("--scheduler", action="store_true",
                   help="stuendliche Befehle fuer Windows-Aufgabenplanung und cron anzeigen "
                        "(richtet nichts ein)")
    p.set_defaults(func=cmd_paper_tick)

    p = add("promote", [root_p])
    p.add_argument("--strategy", default=None, metavar="ID",
                   help="exakte Strategie-ID aus desk.json, z. B. \"BTC|ema_cross|fast=10,mult=1.5\" "
                        "(IDs per status anzeigen)")
    p.add_argument("--approve", action="store_true",
                   help="ausdrueckliche Freigabe - Pflicht fuer match->live_small und live_small->full "
                        "(reine Buchhaltung, kein Echtgeld-Handel)")
    p.add_argument("--retire", action="store_true",
                   help="Strategie endgueltig auf retired setzen (jede Stufe)")
    p.add_argument("--reason", default=None, help="Grund fuer --retire (kommt in die history)")
    p.set_defaults(func=cmd_promote)

    p = add("recheck", [root_p, research_p])
    p.add_argument("--strategy", default=None, metavar="ID",
                   help="nur diese Strategie pruefen, exakte ID aus 'status' (Standard: alle aktiven)")
    p.add_argument("--scheduler", action="store_true",
                   help="woechentliche Befehle (So 20:00) fuer Windows-Aufgabenplanung und cron "
                        "anzeigen (richtet nichts ein)")
    p.set_defaults(func=cmd_recheck)

    p = add("status", [root_p])
    p.set_defaults(func=cmd_status)

    p = add("kill", [root_p])
    p.add_argument("--reason", default=None, help="Grund (wird in state/KILL geschrieben)")
    p.set_defaults(func=cmd_kill)

    p = add("unkill", [root_p])
    p.set_defaults(func=cmd_unkill)

    p = add("selftest", [root_p])
    p.add_argument("--full", action="store_true",
                   help="volle Version: mehr Seeds und Permutationen fuer Null-/Plant-Test "
                        "(dauert deutlich laenger)")
    p.set_defaults(func=cmd_selftest)

    return parser


# ---------------------------------------------------------------- Befehle

def _fmt_time(ts) -> str:
    try:
        return ts.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(ts)


def cmd_fetch(args: argparse.Namespace, cfg: Config) -> int:
    from . import data, registry
    from .net import DataError

    failed = 0
    for sym in cfg.data.symbols:
        try:
            registry.require_tradable(sym, cfg)  # SPEC §2: nur Warnung, Laden bleibt erlaubt
        except DataError as exc:
            err("WARNUNG %s: %s" % (sym, exc))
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
    # unbekannte Strategie / ungueltige Template-Params -> ValueError (vor dem Laden)
    lab.resolve_strategy(cfg.lab.strategy, params)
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


def _perm_hints(cfg: Config) -> None:
    """Hinweise, wenn Gate 2/4 mit den gewaehlten Permutationen nicht bestehbar sind."""
    min_p = 1.0 / (1.0 + cfg.perm2)
    if min_p >= cfg.gates.g2_alpha:
        out("Hinweis: mit --perm2 %d ist Gate 2 nicht bestehbar (kleinstmoegliches p = %.4f >= alpha %g)."
            % (cfg.perm2, min_p, cfg.gates.g2_alpha))
    min_p4 = 1.0 / (1.0 + cfg.perm4)
    g = cfg.gates
    if min_p4 >= g.g4_alpha_short:
        out("Hinweis: mit --perm4 %d ist Gate 4 nicht bestehbar (kleinstmoegliches p = %.4f >= alpha %g)."
            % (cfg.perm4, min_p4, g.g4_alpha_short))
    elif min_p4 >= g.g4_alpha_long:
        out("Hinweis: mit --perm4 %d ist Gate 4 bei OOS >= %g Tagen nicht bestehbar (kleinstmoegliches "
            "p = %.4f >= alpha %g)." % (cfg.perm4, g.g4_long_oos_days, min_p4, g.g4_alpha_long))


def cmd_research(args: argparse.Namespace, cfg: Config) -> int:
    """Gate 1 -> 4 je Symbol x Template (SPEC §6) mit OOS-Nutzungszaehler (SPEC §13).

    Templates und Zaehler-Datei werden vor dem Laden geprueft (unbekanntes Template oder
    beschaedigte state/oos_usage.json -> Exit 1, nichts gerechnet). Je Symbol: Bloecke
    sofort ausgeben (lange Laeufe), am Ende die Zusammenfassung. Fortschritt und
    Statuszeilen gehen nach stderr. Exit 0, wenn der Lauf technisch durchlief (auch wenn
    alles abgelehnt oder insufficient_data), 1 bei Ladefehlern oder Template-Fehlern.
    """
    if getattr(args, "rebuild", None):
        return _rebuild_outputs(args.rebuild, getattr(args, "run_id", None))
    if getattr(args, "run_id", None):
        raise ValueError("--run-id nur zusammen mit --rebuild PFAD")
    from datetime import datetime, timezone

    from . import oos_usage, report, research
    from .net import DataError

    names = research.resolve_templates(cfg)  # unbekanntes Template -> ValueError (Exit 1)
    usage_file = oos_usage.usage_path(cfg)
    oos_usage.load_usage(usage_file)  # beschaedigt -> DataError (Exit 1), Datei bleibt unveraendert
    started = datetime.now(timezone.utc)
    run_id = report.new_run_id(started)
    out(research.format_header(cfg, names))
    _perm_hints(cfg)
    results = []
    failed = 0
    failed_symbols = []
    failed_reasons = {}
    for sym in cfg.data.symbols:
        try:
            res = research.run_research(sym, cfg, log=err)
        except DataError as exc:
            failed += 1
            failed_symbols.append(sym)
            failed_reasons[sym] = str(exc)
            err("FEHLER %s: %s" % (sym, exc))
            continue
        out("")
        out(research.format_symbol(res))
        results.extend(res)
    out("")
    out(research.format_summary(results))
    n_ins = sum(1 for r in results if r.verdict == research.VERDICT_INSUFFICIENT)
    n_err = sum(1 for r in results if r.is_error)
    if n_ins:
        out("Hinweis: %d Idee(n) mit insufficient_data - mehr Historie laden (z. B. --source "
            "binance_perp); --train-days nur zum Ausprobieren verkleinern (SPEC: 1460 Tage)." % n_ins)
    err("OOS-Nutzungszaehler: %s" % usage_file)
    if failed:
        err("%d von %d Symbolen fehlgeschlagen." % (failed, len(cfg.data.symbols)))
    if n_err:
        err("%d Idee(n) mit Fehler (Urteil 'fehler')." % n_err)
    run_meta = {
        "run_id": run_id,
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc),
        "command": "research",
        "symbols": list(cfg.data.symbols),
        "templates": list(names),
        "failed_symbols": failed_symbols,  # Laden fehlgeschlagen -> im Brief/Dashboard sichtbar
        "failed_reasons": failed_reasons,
    }
    if not _write_outputs(cfg, results, run_meta):
        return EXIT_ERROR
    return EXIT_ERROR if (failed or n_err) else EXIT_OK


DEFAULT_IDEAS = 10


def cmd_nightly(args: argparse.Namespace, cfg: Config) -> int:
    """Nachtlauf (SPEC 8): Ablauf in nightly.run_nightly; hier nur Flags und Ausgabe.

    --scheduler / --show-ideas rechnen nichts (Exit 0). Sonst Exit 0, wenn der Lauf
    durchlief (auch ohne Ueberlebende), 1 bei Fehlern (Bericht wird trotzdem geschrieben).
    """
    if getattr(args, "scheduler", False):
        from .config import project_root
        from .scheduler import format_scheduler_help

        out(format_scheduler_help(project_root()))  # Wrapper liegen im Paketordner, nicht unter --root
        return EXIT_OK
    n_ideas = DEFAULT_IDEAS if getattr(args, "ideas", None) is None else int(args.ideas)
    if n_ideas < 1:
        raise ValueError("--ideas muss >= 1 sein, nicht %d" % n_ideas)
    if getattr(args, "show_ideas", False):
        from . import ideas

        iset = ideas.generate_ideas(n_ideas, cfg, log=err)
        out(ideas.format_ideas(iset))
        path = ideas.save_ideas(cfg, iset)
        out("")
        out("Gespeichert: %s (nichts gerechnet)" % path)
        return EXIT_OK
    from . import nightly

    _perm_hints(cfg)
    res = nightly.run_nightly(cfg, n_ideas=n_ideas, use_registry=not getattr(args, "no_registry", False),
                              log=out, allow_nonspec=bool(getattr(args, "allow_nonspec", False)))
    out("")
    out(nightly.format_summary(res))
    return EXIT_ERROR if res.exit_code else EXIT_OK


OUTPUT_FILES = ("results.jsonl", "dashboard.html", "brief.md")


def _render_views(jsonl: Path, run_id: Optional[str] = None) -> tuple:
    """dashboard.html + brief.md neben jsonl aus deren Inhalt (Lauf run_id, Standard: letzter).

    Arbeitet nur auf der Datei (nie auf Python-Objekten des Laufs): gleiche Datei ->
    byte-identische Ausgaben, egal ob direkt nach dem Lauf oder mit --rebuild.
    Rueckgabe: (gezeigte Lauf-ID, [dashboard-Pfad, brief-Pfad]).
    """
    from . import brief, dashboard, report

    runs, ideas = report.load_jsonl(jsonl)
    run, run_ideas = report.select_run(runs, ideas, run_id)
    dash = jsonl.parent / OUTPUT_FILES[1]
    brief_path = jsonl.parent / OUTPUT_FILES[2]
    dashboard.write_dashboard(dash, run, run_ideas)
    brief.write_brief(brief_path, run, run_ideas)
    return run.get("run_id"), [dash, brief_path]


def _print_paths(paths: Sequence[Path], run_id: object) -> None:
    out("")
    out("Ergebnisse (Lauf %s):" % run_id)
    for name, path in zip(OUTPUT_FILES[len(OUTPUT_FILES) - len(paths):], paths):
        out("  %-15s %s" % (name, path))


def write_outputs(cfg: Config, results: Sequence, run_meta: dict, *,
                  extra_run: Optional[dict] = None, show_paths: bool = True) -> Optional[List[Path]]:
    """results.jsonl anhaengen, dann dashboard.html + brief.md (letzter Lauf) schreiben.

    Gemeinsam fuer research und nightly. extra_run: Zusatzfelder fuer die run-Zeile
    (nightly: ideas_source, ideas_rejected, skipped_symbols ...); ohne extra_run genau
    report.write_run. Rueckgabe [results.jsonl, dashboard.html, brief.md] oder None nach
    klarer Fehlermeldung (Schreib-/Lesefehler).
    """
    from . import report
    from .net import DataError

    try:
        if extra_run:
            run = report.build_run_record(cfg, results, run_meta)
            run.update({str(k): v for k, v in extra_run.items() if k not in run})
            rows = [report.serialize_result(r, run["run_id"]) for r in results]
            jsonl = report.append_jsonl(report.results_dir(cfg, run["started_utc"]) / report.RESULTS_FILENAME,
                                        rows + [run])
        else:
            jsonl = report.write_run(cfg, results, run_meta)
    except (OSError, ValueError, DataError) as exc:
        err("FEHLER: results.jsonl konnte nicht geschrieben werden (%s): %s"
            % (report.results_dir(cfg, run_meta["started_utc"]), exc))
        return None
    try:
        _shown, views = _render_views(Path(jsonl))
    except (OSError, ValueError, DataError) as exc:
        err("FEHLER: dashboard.html/brief.md konnten nicht geschrieben werden (%s): %s" % (jsonl, exc))
        err("results.jsonl ist geschrieben: %s (neu erzeugen mit: %s research --rebuild %s)"
            % (jsonl, PROG, jsonl))
        return None
    paths = [Path(jsonl)] + list(views)
    if show_paths:
        _print_paths(paths, run_meta["run_id"])
    return paths


def _write_outputs(cfg: Config, results: Sequence, run_meta: dict) -> bool:
    """research: wie write_outputs; Rueckgabe False nach klarer Fehlermeldung, sonst True."""
    return write_outputs(cfg, results, run_meta) is not None


def _rebuild_outputs(path: str, run_id: Optional[str]) -> int:
    """research --rebuild PFAD: nur dashboard.html + brief.md neu schreiben (nichts rechnen/laden)."""
    from . import report
    from .net import DataError

    p = Path(path).expanduser()
    jsonl = p / report.RESULTS_FILENAME if p.is_dir() else p
    if not jsonl.is_file():
        raise DataError("results.jsonl nicht gefunden: %s" % jsonl)
    try:
        shown, views = _render_views(jsonl, run_id)
    except OSError as exc:
        err("FEHLER: dashboard.html/brief.md konnten nicht geschrieben werden (%s): %s" % (jsonl.parent, exc))
        return EXIT_ERROR
    out("Neu erzeugt aus %s (nichts gerechnet)." % jsonl)
    _print_paths(views, shown)
    return EXIT_OK


def cmd_paper_tick(args: argparse.Namespace, cfg: Config) -> int:
    """Paper-Tick (SPEC 9): Ablauf in paper.run_tick; hier nur Flags und Ausgabe.

    --scheduler rechnet nichts (Exit 0). Sonst Exit-Code aus dem Ergebnis: 0 = durchgelaufen
    (auch ohne aktive Strategien und bei KILL), 1 = Fehler. Drift-/KILL-Alarme -> stderr.
    """
    if getattr(args, "scheduler", False):
        from .config import project_root
        from .scheduler import format_paper_scheduler_help

        out(format_paper_scheduler_help(project_root()))  # Wrapper liegen im Paketordner
        return EXIT_OK
    from . import paper  # erst hier importieren (schneller Start, -h funktioniert immer)

    res = paper.run_tick(cfg, log=out, alarm=err)
    out(paper.format_tick(res))
    return EXIT_ERROR if res.exit_code else EXIT_OK


def cmd_status(args: argparse.Namespace, cfg: Config) -> int:
    """status (SPEC 9): Tabelle aller Strategien (strategy_desk.status). Liest nur; einzige
    Ausnahme: paper.load_state wendet ein offenes paper-tick-Journal an. Exit 0, kaputte
    Dateien -> DataError (Exit 1 mit Meldung in main)."""
    from . import status  # erst hier importieren (schneller Start)

    out(status.format_status(status.collect_status(cfg)))
    return EXIT_OK


def cmd_promote(args: argparse.Namespace, cfg: Config) -> int:
    """promote (SPEC 9): Ablauf in promote.promote; Exit 0 = Stufe geaendert, 1 = abgelehnt."""
    from . import promote

    if not getattr(args, "strategy", None):
        raise ValueError("--strategy ID fehlt (exakte ID aus desk.json, IDs per status anzeigen)")
    res = promote.promote(cfg, args.strategy, approve=bool(args.approve), retire=bool(args.retire),
                          reason=args.reason)
    out(promote.format_promote(res))
    return EXIT_OK if res.exit_code == 0 else EXIT_ERROR


def cmd_kill(args: argparse.Namespace, cfg: Config) -> int:
    """kill: state/KILL atomar anlegen (idempotent), Zeile in state/kill_history.jsonl."""
    from . import promote

    res = promote.kill(cfg, reason=getattr(args, "reason", None))
    (out if res.exit_code == 0 else err)(res.text)
    return EXIT_OK if res.exit_code == 0 else EXIT_ERROR


def cmd_unkill(args: argparse.Namespace, cfg: Config) -> int:
    """unkill: state/KILL entfernen (idempotent), Zeile in state/kill_history.jsonl."""
    from . import promote

    res = promote.unkill(cfg)
    (out if res.exit_code == 0 else err)(res.text)
    return EXIT_OK if res.exit_code == 0 else EXIT_ERROR


def cmd_recheck(args: argparse.Namespace, cfg: Config) -> int:
    """Re-Check (SPEC 9): Ablauf in recheck.run_recheck; hier nur Flags und Ausgabe.

    --strategy ist hier eine Strategie-ID: args.strategy wird direkt gelesen,
    cfg.research.templates (von config_from_args gesetzt) wird ignoriert.
    --scheduler rechnet nichts (Exit 0). Sonst Exit-Code aus dem Ergebnis.
    """
    if getattr(args, "scheduler", False):
        from .config import project_root
        from .scheduler import format_recheck_scheduler_help

        out(format_recheck_scheduler_help(project_root()))  # Wrapper liegen im Paketordner
        return EXIT_OK
    from . import recheck  # erst hier importieren (schneller Start)

    res = recheck.run_recheck(cfg, getattr(args, "strategy", None), log=out)
    out(recheck.format_recheck(res))
    return EXIT_ERROR if res.exit_code else EXIT_OK


def cmd_selftest(args: argparse.Namespace, cfg: Config) -> int:
    """selftest: die 6 Pflichttests (SPEC §11) aus selftest.py; Exit 0 = alle bestanden, sonst 1.

    Laeuft im Speicher mit festen Seeds (unabhaengig von --root/--set), ohne pytest und ohne Netz.
    """
    from . import selftest  # erst hier importieren (schneller Start)

    res = selftest.run_selftest(full=bool(getattr(args, "full", False)), log=out)
    return EXIT_OK if res.passed else EXIT_ERROR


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
