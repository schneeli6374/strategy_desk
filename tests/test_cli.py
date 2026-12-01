"""Tests fuer die Kommandozeile (SPEC §10). Offline; data/registry werden gefakt.

Nur ein Test nutzt das echte data-Modul (fetch --source synthetic, ohne Netz) und
wird uebersprungen, falls strategy_desk.data nicht importierbar ist.
"""
from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

import strategy_desk
from strategy_desk import cli
from strategy_desk.net import DataError

REPO = Path(__file__).resolve().parent.parent
ALL_COMMANDS = [
    "registry", "fetch", "backtest", "research", "nightly", "paper-tick",
    "promote", "recheck", "status", "kill", "unkill", "selftest",
]


def _ascii(text: str) -> None:
    text.encode("ascii")  # wirft UnicodeEncodeError bei Nicht-ASCII


def _install_fake(monkeypatch, name: str, module: types.ModuleType) -> None:
    """Ersetzt strategy_desk.<name> (sys.modules + Paket-Attribut) fuer `from . import <name>`."""
    monkeypatch.setitem(sys.modules, "strategy_desk." + name, module)
    monkeypatch.setattr(strategy_desk, name, module, raising=False)


# ---------------------------------------------------------------- Hilfe

def test_command_list_matches_spec():
    assert list(cli.COMMANDS) == ALL_COMMANDS


def test_main_help_lists_all_commands_with_example(capsys):
    assert cli.main(["-h"]) == 0
    text = capsys.readouterr().out
    _ascii(text)
    assert "Beispiel" in text
    for name in ALL_COMMANDS:
        assert "python -m strategy_desk %s" % name in text, name


def test_no_command_prints_help(capsys):
    assert cli.main([]) == 0
    assert "Befehle mit Beispielaufruf" in capsys.readouterr().out


@pytest.mark.parametrize("name", ALL_COMMANDS)
def test_each_help_has_example(name, capsys):
    assert cli.main([name, "-h"]) == 0
    text = capsys.readouterr().out
    _ascii(text)
    assert "Beispiel" in text
    assert "python -m strategy_desk %s" % name in text


def test_phase_plan_examples_parse():
    parser = cli.build_parser()
    for name, (_d, examples) in cli.COMMANDS.items():
        for ex in examples:
            args = parser.parse_args(ex.replace("<name>", "x").split())
            assert args.command == name


def test_common_flags_on_data_commands():
    parser = cli.build_parser()
    for name in ("fetch", "backtest", "research", "nightly"):
        a = parser.parse_args([name, "--symbols", "BTC", "ETH", "--tf", "1h", "--source", "binance_spot",
                               "--synthetic", "0.3", "--seed", "7", "--refresh", "--root", "x"])
        assert a.symbols == ["BTC", "ETH"] and a.tf == "1h" and a.synthetic == 0.3 and a.refresh
    for name in ("research", "nightly"):
        a = parser.parse_args([name, "--train-days", "1000", "--perm2", "10", "--perm4", "5", "--workers", "3"])
        assert (a.train_days, a.perm2, a.perm4, a.workers) == (1000, 10, 5, 3)


def test_invalid_choice_exit_2(capsys):
    assert cli.main(["fetch", "--tf", "3h"]) == 2
    assert cli.main(["gibtsnicht"]) == 2


# ---------------------------------------------------------------- Platzhalter

@pytest.mark.parametrize("name,phase", sorted(cli.PLACEHOLDERS.items()))
def test_placeholder_message_and_exit_code(name, phase, capsys):
    assert cli.main([name]) == 2
    text = capsys.readouterr().out
    _ascii(text)
    assert "Befehl '%s' kommt in Phase %s." % (name, phase) in text


def test_placeholder_phases():
    assert "backtest" not in cli.PLACEHOLDERS  # seit Phase 2 umgesetzt
    assert cli.PLACEHOLDERS["research"].startswith("4a")
    assert "4b" in cli.PLACEHOLDERS["research"]
    assert cli.PLACEHOLDERS["nightly"] == "6"
    for n in ("paper-tick", "kill", "unkill"):
        assert cli.PLACEHOLDERS[n] == "7a"
    for n in ("promote", "recheck", "status"):
        assert cli.PLACEHOLDERS[n] == "7b"
    assert cli.PLACEHOLDERS["selftest"] == "8"


def test_placeholder_flags_exist(capsys):
    assert cli.main(["promote", "--strategy", "ema_x", "--approve"]) == 2
    assert cli.main(["research", "--symbols", "BTC", "--tf", "4h", "--perm2", "1000",
                     "--perm4", "200", "--workers", "4"]) == 2
    assert cli.main(["nightly", "--symbols", "BTC", "ETH", "SOL", "--tf", "4h"]) == 2
    assert cli.main(["selftest", "--full"]) == 2
    assert "kommt in Phase" in capsys.readouterr().out


# ---------------------------------------------------------------- backtest (lab gefakt)

def _fake_run_backtest(calls, fail=()):
    def run_backtest(sym, cfg, params=None, bars=None):
        calls.append((sym, cfg, params))
        if sym in fail:
            raise DataError("keine Daten fuer %s (URL https://x/y, HTTP-Status 404)" % sym)
        return "RES-%s" % sym, types.SimpleNamespace(symbol=sym), {}
    return run_backtest


def test_backtest_flags_reach_config(monkeypatch, tmp_path, capsys):
    from strategy_desk import lab

    calls = []
    monkeypatch.setattr(lab, "run_backtest", _fake_run_backtest(calls))
    monkeypatch.setattr(lab, "format_result", lambda res, sym, cfg: "AUSGABE %s %s" % (res, sym))
    code = cli.main(["backtest", "--symbols", "BTC", "ETH", "--tf", "1h", "--source", "binance_spot",
                     "--strategy", "hold", "--capital", "500", "--leverage", "3", "--size", "0.5",
                     "--months", "6", "--root", str(tmp_path)])
    cap = capsys.readouterr()
    assert code == 0, cap.err
    assert [c[0] for c in calls] == ["BTC", "ETH"]
    cfg = calls[0][1]
    assert (cfg.lab.strategy, cfg.lab.capital, cfg.lab.leverage, cfg.lab.size_frac, cfg.lab.months) == (
        "hold", 500.0, 3.0, 0.5, 6)
    assert cfg.data.tf == "1h" and cfg.data.source == "binance_spot"
    assert calls[0][2] == {}
    assert "AUSGABE RES-BTC BTC" in cap.out and "AUSGABE RES-ETH ETH" in cap.out
    assert "kommt in Phase" not in cap.out


def test_backtest_params_hint_and_partial_failure(monkeypatch, tmp_path, capsys):
    from strategy_desk import lab

    calls = []
    monkeypatch.setattr(lab, "run_backtest", _fake_run_backtest(calls, fail=("XXX",)))
    monkeypatch.setattr(lab, "format_result", lambda res, sym, cfg: "AUSGABE %s" % sym)
    code = cli.main(["backtest", "--symbols", "XXX", "BTC", "--params", "fast=20", "mult=2.5",
                     "--root", str(tmp_path)])
    cap = capsys.readouterr()
    assert code == 1
    assert [c[0] for c in calls] == ["XXX", "BTC"]
    assert calls[0][2] == {"fast": 20, "mult": 2.5}
    assert "--params fast=20 mult=2.5 wird ignoriert" in cap.out
    assert "FEHLER XXX" in cap.err and "HTTP-Status 404" in cap.err
    assert "AUSGABE BTC" in cap.out
    assert "Traceback" not in cap.err
    _ascii(cap.out + cap.err)


def test_backtest_bad_params_and_unknown_strategy_exit_1(monkeypatch, tmp_path, capsys):
    from strategy_desk import lab

    calls = []
    monkeypatch.setattr(lab, "run_backtest", _fake_run_backtest(calls))
    assert cli.main(["backtest", "--params", "fast", "--root", str(tmp_path)]) == 1
    assert "NAME=WERT" in capsys.readouterr().err
    assert cli.main(["backtest", "--strategy", "nope", "--root", str(tmp_path)]) == 1
    e = capsys.readouterr().err
    assert "Strategie 'nope' unbekannt" in e and "Phase 3" not in e
    assert "Verfuegbar: hold, ema_cross, donchian, rsi_revert, zscore_revert, tsmom" in e
    # ungueltige Template-Params: Exit 1, ebenfalls vor dem Laden
    assert cli.main(["backtest", "--strategy", "ema_cross", "--params", "fast=1000",
                     "--root", str(tmp_path)]) == 1
    assert "ausserhalb" in capsys.readouterr().err
    assert cli.main(["backtest", "--strategy", "donchian", "--params", "k=3",
                     "--root", str(tmp_path)]) == 1
    assert "unbekannter Parameter" in capsys.readouterr().err
    assert calls == []  # vor dem Laden abgebrochen


def test_backtest_template_params_passed_through(monkeypatch, tmp_path, capsys):
    from strategy_desk import lab

    calls = []
    monkeypatch.setattr(lab, "run_backtest", _fake_run_backtest(calls))
    monkeypatch.setattr(lab, "format_result", lambda res, sym, cfg: "AUSGABE %s" % sym)
    assert cli.main(["backtest", "--strategy", "ema_cross", "--params", "fast=20", "mult=3",
                     "--root", str(tmp_path)]) == 0
    cap = capsys.readouterr()
    assert calls[0][1].lab.strategy == "ema_cross" and calls[0][2] == {"fast": 20, "mult": 3}
    assert "ignoriert" not in cap.out


def test_backtest_help_lists_templates(capsys):
    assert cli.main(["backtest", "-h"]) == 0
    text = capsys.readouterr().out
    text.encode("ascii")
    for name in ("hold", "ema_cross", "donchian", "rsi_revert", "zscore_revert", "tsmom"):
        assert "\n  %s " % name in text, name
    assert "fast: 5 8 10 13 15 20 25 30 40 50 (Standard 20" in text
    assert "mult: 1.5 2.0 2.5 3.0 4.0 5.0 (Standard 2.5" in text
    assert "n: 10 15 20 30 40 55 70 90 120 150 (Standard 55" in text
    for ex in ("backtest --symbols BTC --tf 4h --strategy ema_cross --params fast=20 mult=3",
               "backtest --symbols ETH --tf 4h --strategy donchian --params n=55",
               "backtest --source synthetic --synthetic 0.5 --strategy tsmom --params n=50"):
        assert "python -m strategy_desk " + ex in text
    assert "Phase 3" not in text


def test_config_error_clean_exit_1(capsys):
    assert cli.main(["research", "--workers", "0"]) == 1
    cap = capsys.readouterr()
    assert "FEHLER" in cap.err and "--workers" in cap.err
    assert "Traceback" not in cap.err + cap.out


# ---------------------------------------------------------------- fetch (gefakt)

class _Bars:
    """Minimaler Ersatz fuer data.Bars (df, symbol, tf, source, meta, len)."""

    def __init__(self, symbol, source, tf, n=5, notice=None, path=None):
        idx = pd.date_range("2024-01-01", periods=n, freq="4h", tz="UTC", name="t")
        self.df = pd.DataFrame({c: [1.0] * n for c in ("open", "high", "low", "close", "volume")}, index=idx)
        self.symbol, self.tf, self.source = symbol, tf, source
        self.meta = {"cache": "generated", "path": path, "notice": notice}

    def __len__(self):
        return len(self.df)


def _fake_data_module(fail=()):
    mod = types.ModuleType("strategy_desk.data")
    calls = []

    def load_bars(sym, cfg, **kw):
        calls.append((sym, cfg))
        if sym in fail:
            raise DataError("keine Daten fuer %s (URL https://x/y, HTTP-Status 404)" % sym)
        return _Bars(sym, cfg.data.source, cfg.data.tf,
                     path=cfg.paths.data / ("%s.csv" % sym),
                     notice="nur ca. 5000 Kerzen → Größe begrenzt")

    mod.load_bars = load_bars
    mod.calls = calls
    return mod


def test_fetch_with_fake_data(monkeypatch, tmp_path, capsys):
    fake = _fake_data_module()
    _install_fake(monkeypatch, "data", fake)
    code = cli.main(["fetch", "--symbols", "BTC", "ETH", "--tf", "4h", "--source", "binance_perp",
                     "--root", str(tmp_path)])
    cap = capsys.readouterr()
    assert code == 0, cap.err
    _ascii(cap.out)
    assert [c[0] for c in fake.calls] == ["BTC", "ETH"]
    cfg = fake.calls[0][1]
    assert cfg.data.tf == "4h" and cfg.data.source == "binance_perp"
    assert cfg.paths.root == tmp_path.resolve()
    assert "BTC" in cap.out and "ETH" in cap.out and "binance_perp" in cap.out
    assert "bars=5" in cap.out and "2024-01-01 00:00 -> 2024-01-01 16:00 UTC" in cap.out
    assert "cache=generated" in cap.out and "BTC.csv" in cap.out
    assert "Hinweis: nur ca. 5000 Kerzen -> Groesse begrenzt" in cap.out


def test_fetch_synthetic_flag_sets_source(monkeypatch, tmp_path, capsys):
    fake = _fake_data_module()
    _install_fake(monkeypatch, "data", fake)
    assert cli.main(["fetch", "--symbols", "BTC", "--synthetic", "0.5", "--seed", "3",
                     "--root", str(tmp_path)]) == 0
    cfg = fake.calls[0][1]
    assert cfg.data.source == "synthetic" and cfg.data.synthetic_edge == 0.5
    assert cfg.data.synthetic_seed == 3


def test_fetch_partial_failure_continues(monkeypatch, tmp_path, capsys):
    fake = _fake_data_module(fail=("XXX",))
    _install_fake(monkeypatch, "data", fake)
    code = cli.main(["fetch", "--symbols", "XXX", "BTC", "--root", str(tmp_path)])
    cap = capsys.readouterr()
    assert code == 1
    assert [c[0] for c in fake.calls] == ["XXX", "BTC"]
    assert "FEHLER XXX" in cap.err and "HTTP-Status 404" in cap.err
    assert "BTC" in cap.out
    assert "Traceback" not in cap.err
    _ascii(cap.out + cap.err)


def test_unexpected_error_no_traceback(monkeypatch, tmp_path, capsys):
    mod = types.ModuleType("strategy_desk.data")

    def load_bars(sym, cfg, **kw):
        raise RuntimeError("kaputt ä")

    mod.load_bars = load_bars
    _install_fake(monkeypatch, "data", mod)
    monkeypatch.delenv("DESK_DEBUG", raising=False)
    assert cli.main(["fetch", "--root", str(tmp_path)]) == 1
    cap = capsys.readouterr()
    assert "FEHLER (RuntimeError): kaputt ae" in cap.err
    assert "Traceback" not in cap.err


# ---------------------------------------------------------------- registry (gefakt)

REG = {
    "created_utc": "2026-12-01T20:00:00+00:00",
    "entries": [
        {"hl": "BTC", "binance": "BTCUSDT"},
        {"hl": "ETH", "binance": "ETHUSDT"},
        {"hl": "kPEPE", "binance": "1000PEPEUSDT"},
    ],
    "hl_only": ["HYPE"],
    "n_hl": 4,
    "n_binance": 300,
    "n_both": 3,
}


def _fake_registry_module(stored=None):
    mod = types.ModuleType("strategy_desk.registry")
    mod.refresh_calls = []

    def refresh_registry(cfg, **kw):
        mod.refresh_calls.append(cfg)
        return REG

    def load_registry(cfg):
        return stored

    def exists(symbol, exchange, cfg, reg=None):
        reg = reg if reg is not None else stored
        if reg is None:
            raise DataError("Registry fehlt, zuerst: python -m strategy_desk registry")
        s = symbol.upper().replace("USDT", "")
        names = {e["hl"].upper() for e in reg["entries"]} | {e["binance"].replace("USDT", "") for e in reg["entries"]}
        return s in names

    def lookup(symbol, cfg, reg=None):
        reg = reg if reg is not None else stored
        s = symbol.upper().replace("USDT", "")
        for e in (reg or {}).get("entries", []):
            if s in (e["hl"].upper(), e["binance"].replace("USDT", "")):
                return e
        return None

    mod.lookup = lookup
    mod.refresh_registry = refresh_registry
    mod.load_registry = load_registry
    mod.exists = exists
    return mod


def test_registry_refresh_prints_table(monkeypatch, tmp_path, capsys):
    fake = _fake_registry_module()
    _install_fake(monkeypatch, "registry", fake)
    assert cli.main(["registry", "--root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    _ascii(out)
    assert len(fake.refresh_calls) == 1
    assert "Hyperliquid: 4" in out and "300" in out and "auf beiden: 3" in out
    assert "kPEPE -> 1000PEPEUSDT" in out
    # abweichende Namen zuerst
    assert out.index("kPEPE") < out.index("BTC   -> BTCUSDT")
    assert "HYPE" in out
    assert str(tmp_path.resolve() / "state" / "registry.json") in out


def test_registry_show_offline(monkeypatch, tmp_path, capsys):
    fake = _fake_registry_module(stored=REG)
    _install_fake(monkeypatch, "registry", fake)
    assert cli.main(["registry", "--show", "--root", str(tmp_path)]) == 0
    assert fake.refresh_calls == []
    assert "kPEPE -> 1000PEPEUSDT" in capsys.readouterr().out


def test_registry_show_missing(monkeypatch, tmp_path, capsys):
    _install_fake(monkeypatch, "registry", _fake_registry_module(stored=None))
    assert cli.main(["registry", "--show", "--root", str(tmp_path)]) == 1
    cap = capsys.readouterr()
    assert "Registry fehlt" in cap.err and "python -m strategy_desk registry" in cap.err
    assert "Traceback" not in cap.err


def test_registry_check(monkeypatch, tmp_path, capsys):
    _install_fake(monkeypatch, "registry", _fake_registry_module(stored=REG))
    assert cli.main(["registry", "--check", "kPEPE", "--root", str(tmp_path)]) == 0
    o = capsys.readouterr().out
    assert "kPEPE: hyperliquid=ja (kPEPE) binance=ja (1000PEPEUSDT) -> testbar" in o
    assert cli.main(["registry", "--check", "NOPE", "--root", str(tmp_path)]) == 1
    assert "hyperliquid=nein" in capsys.readouterr().out
    # nur auf Hyperliquid gelistet -> hyperliquid=ja, aber nicht testbar
    assert cli.main(["registry", "--check", "HYPE", "--root", str(tmp_path)]) == 1
    o = capsys.readouterr().out
    assert "hyperliquid=ja binance=nein" in o and "nicht testbar" in o


def test_set_override_flag(tmp_path):
    from strategy_desk.config import config_from_args
    args = cli.build_parser().parse_args(
        ["fetch", "--root", str(tmp_path), "--set", "data.cache_hours=6", "--set", "net.retries=2",
         "--set", "data.history_start=2021-01-01", "--set", "registry.overrides=kFOO:1000FOOUSDT"])
    cfg = config_from_args(args)
    assert cfg.data.cache_hours == 6.0 and cfg.net.retries == 2
    assert cfg.data.history_start == "2021-01-01"
    assert cfg.registry.overrides == {"kFOO": "1000FOOUSDT"}


def test_set_override_errors(tmp_path, capsys):
    assert cli.main(["fetch", "--root", str(tmp_path), "--set", "data.nope=1"]) == 1
    assert "unbekanntes Feld" in capsys.readouterr().err
    assert cli.main(["fetch", "--root", str(tmp_path), "--set", "net.retries=abc"]) == 1


# ---------------------------------------------------------------- ASCII-Helfer

def test_to_ascii():
    assert cli.to_ascii("Größe → Änderung é") == "Groesse -> Aenderung e"
    assert cli.to_ascii("中") == "?"
    assert cli.to_ascii(Path("abc")) == "abc"


# ---------------------------------------------------------------- echtes data-Modul (offline)

def test_fetch_synthetic_real_data_module(tmp_path, capsys):
    data = pytest.importorskip("strategy_desk.data")
    assert hasattr(data, "load_bars")
    code = cli.main(["fetch", "--symbols", "BTC", "--tf", "4h", "--source", "synthetic",
                     "--synthetic", "0.5", "--root", str(tmp_path)])
    cap = capsys.readouterr()
    assert code == 0, cap.err
    _ascii(cap.out + cap.err)
    assert "BTC" in cap.out and "synthetic" in cap.out and "bars=" in cap.out
    assert list((tmp_path / "data").glob("*.csv")), "synthetic soll als CSV in data/ liegen"


# ---------------------------------------------------------------- Subprozess

def test_subprocess_main_help():
    proc = subprocess.run(
        [sys.executable, "-m", "strategy_desk", "-h"],
        cwd=str(REPO), capture_output=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    text = proc.stdout.decode("ascii")
    for name in ALL_COMMANDS:
        assert name in text


def test_subprocess_placeholder_exit_code():
    proc = subprocess.run(
        [sys.executable, "-m", "strategy_desk", "status"],
        cwd=str(REPO), capture_output=True, timeout=60,
    )
    assert proc.returncode == 2
    assert b"Befehl 'status' kommt in Phase 7b." in proc.stdout
