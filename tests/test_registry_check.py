"""SPEC §2: vor jedem Backtest/Research pruefen, ob Ticker+Boerse in der Registry stehen."""
from __future__ import annotations

import pytest

from strategy_desk import cli, registry
from strategy_desk.config import Config, PathsConfig
from strategy_desk.net import DataError


def _cfg(tmp_path, source="binance_perp"):
    cfg = Config(paths=PathsConfig(root=tmp_path))
    cfg.data.source = source
    return cfg


def _save(cfg, entries):
    registry.save_registry({"built_at": "2026-01-01T00:00:00Z", "entries": entries}, cfg)


def test_require_tradable_ok_and_missing(tmp_path):
    cfg = _cfg(tmp_path)
    _save(cfg, [{"hl": "BTC", "binance": "BTCUSDT"}, {"hl": "kPEPE", "binance": "1000PEPEUSDT"}])
    registry.require_tradable("BTC", cfg)
    registry.require_tradable("kpepe", cfg)
    with pytest.raises(DataError, match="nicht in der Registry"):
        registry.require_tradable("DOGE", cfg)


def test_require_tradable_without_registry_file(tmp_path):
    with pytest.raises(DataError, match="zuerst: python -m strategy_desk registry"):
        registry.require_tradable("BTC", _cfg(tmp_path, "hyperliquid"))


@pytest.mark.parametrize("source", ["synthetic", "csv"])
def test_offline_sources_not_checked(tmp_path, source):
    registry.require_tradable("ANY", _cfg(tmp_path, source))  # keine Registry noetig


def test_check_can_be_disabled(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.registry.check = False
    registry.require_tradable("DOGE", cfg)


def _no_load(monkeypatch):
    from strategy_desk import data

    def boom(*a, **k):
        raise AssertionError("load_bars darf nicht aufgerufen werden")

    monkeypatch.setattr(data, "load_bars", boom)


def test_backtest_skips_symbol_not_in_registry(tmp_path, monkeypatch, capsys):
    _save(_cfg(tmp_path), [{"hl": "BTC", "binance": "BTCUSDT"}])
    _no_load(monkeypatch)
    code = cli.main(["backtest", "--symbols", "DOGE", "--root", str(tmp_path)])
    cap = capsys.readouterr()
    assert code == 1
    assert "FEHLER DOGE" in cap.err and "nicht in der Registry" in cap.err


def test_research_skips_symbol_not_in_registry(tmp_path, monkeypatch, capsys):
    _save(_cfg(tmp_path), [{"hl": "BTC", "binance": "BTCUSDT"}])
    _no_load(monkeypatch)
    code = cli.main(["research", "--symbols", "DOGE", "--strategy", "tsmom", "--root", str(tmp_path)])
    cap = capsys.readouterr()
    assert code == 1
    assert "FEHLER DOGE" in cap.err and "nicht in der Registry" in cap.err


def test_set_registry_check_false_parses(tmp_path):
    from strategy_desk.config import apply_overrides

    cfg = _cfg(tmp_path)
    apply_overrides(cfg, ["registry.check=false"])
    assert cfg.registry.check is False


def test_fetch_warns_but_still_loads(tmp_path, monkeypatch, capsys):
    from strategy_desk import data
    from strategy_desk.data import Bars, make_synthetic

    _save(_cfg(tmp_path), [{"hl": "BTC", "binance": "BTCUSDT"}])
    calls = []

    def load_bars(sym, cfg, **kw):
        calls.append(sym)
        return Bars(make_synthetic("4h", 50, 1, None), sym.upper(), "4h", "binance_perp")

    monkeypatch.setattr(data, "load_bars", load_bars)
    code = cli.main(["fetch", "--symbols", "DOGE", "BTC", "--root", str(tmp_path)])
    cap = capsys.readouterr()
    assert code == 0 and calls == ["DOGE", "BTC"]
    assert "WARNUNG DOGE" in cap.err and "WARNUNG BTC" not in cap.err
