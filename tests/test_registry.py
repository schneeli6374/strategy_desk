"""Tests fuer strategy_desk.registry (offline, nur Fake-Sessions)."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import pytest

from strategy_desk import net, registry
from strategy_desk.config import Config


# ---------------------------------------------------------------- Fakes


class FakeResp:
    def __init__(self, status_code=200, payload=None, text="", headers=None):
        self.status_code = status_code
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")
        self.headers = headers or {}

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakeSession:
    """GET -> Binance exchangeInfo, POST -> Hyperliquid meta. Antworten als Listen (je Aufruf eine)."""

    def __init__(self, get_responses=None, post_responses=None):
        self.get_responses = list(get_responses or [])
        self.post_responses = list(post_responses or [])
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append(("GET", url, params))
        return self.get_responses.pop(0) if len(self.get_responses) > 1 else self.get_responses[0]

    def post(self, url, json=None, timeout=None):
        self.calls.append(("POST", url, json))
        return self.post_responses.pop(0) if len(self.post_responses) > 1 else self.post_responses[0]


def bsym(symbol, contract="PERPETUAL", status="TRADING", quote="USDT"):
    return {"symbol": symbol, "contractType": contract, "status": status, "quoteAsset": quote}


HL_META = {
    "universe": [
        {"name": "BTC", "szDecimals": 5, "maxLeverage": 40},
        {"name": "ETH", "szDecimals": 4, "maxLeverage": 25},
        {"name": "kPEPE", "szDecimals": 0, "maxLeverage": 10},
        {"name": "kBONK", "szDecimals": 0, "maxLeverage": 10},
        {"name": "kSHIB", "szDecimals": 0, "maxLeverage": 10},
        {"name": "SOL", "szDecimals": 2, "maxLeverage": 20},
        {"name": "HYPE", "szDecimals": 2, "maxLeverage": 10},          # nur HL
        {"name": "LUNA", "szDecimals": 2, "maxLeverage": 3, "isDelisted": True},
        {"name": "XRP", "szDecimals": 1, "maxLeverage": 20},          # Binance nur Quartal
        {"name": "DOGE", "szDecimals": 0, "maxLeverage": 20},         # Binance nur BUSD
        {"name": "ADA", "szDecimals": 0, "maxLeverage": 20},          # Binance nicht TRADING
    ]
}

BINANCE_INFO = {
    "symbols": [
        bsym("BTCUSDT"),
        bsym("ETHUSDT"),
        bsym("1000PEPEUSDT"),
        bsym("1000BONKUSDT"),
        bsym("SHIBUSDT"),                 # nur NAMEUSDT existiert -> kSHIB -> SHIBUSDT
        bsym("SOLUSDT"),
        bsym("LUNAUSDT"),                 # HL delisted -> darf nicht erscheinen
        bsym("XRPUSDT_261225", contract="CURRENT_QUARTER"),
        bsym("DOGEBUSD", quote="BUSD"),
        bsym("ADAUSDT", status="SETTLING"),
        bsym("ONLYBINANCEUSDT"),
    ]
}


@pytest.fixture
def cfg(tmp_path):
    c = Config()
    c.paths.root = tmp_path
    c.net.retry_pause = 0
    c.net.rate_pause = 0
    return c


def ok_session():
    return FakeSession(
        get_responses=[FakeResp(200, BINANCE_INFO)], post_responses=[FakeResp(200, HL_META)]
    )


def built():
    bs = {s["symbol"] for s in BINANCE_INFO["symbols"]
          if s["contractType"] == "PERPETUAL" and s["status"] == "TRADING" and s["quoteAsset"] == "USDT"}
    return registry.build_registry(HL_META, bs, now=datetime(2026, 12, 1, 3, 0, tzinfo=timezone.utc))


def mapping(reg):
    return {e["hl"]: e["binance"] for e in reg["entries"]}


# ---------------------------------------------------------------- Abruf


def test_fetch_binance_perps_filters(cfg):
    s = ok_session()
    syms = registry.fetch_binance_perps(session=s, cfg=cfg)
    assert "BTCUSDT" in syms and "1000PEPEUSDT" in syms and "SHIBUSDT" in syms
    assert "XRPUSDT_261225" not in syms      # nicht PERPETUAL
    assert "DOGEBUSD" not in syms            # nicht USDT
    assert "ADAUSDT" not in syms             # nicht TRADING
    assert s.calls[0][0] == "GET" and s.calls[0][1] == registry.BINANCE_EXINFO_URL


def test_fetch_hl_meta_posts_type_meta(cfg):
    s = ok_session()
    meta = registry.fetch_hl_meta(session=s, cfg=cfg)
    assert meta["universe"][0]["name"] == "BTC"
    assert s.calls[0] == ("POST", registry.HL_INFO_URL, {"type": "meta"})


def test_fetch_bad_format_raises_dataerror(cfg):
    s = FakeSession(get_responses=[FakeResp(200, {"foo": 1})], post_responses=[FakeResp(200, [1, 2])])
    with pytest.raises(net.DataError):
        registry.fetch_binance_perps(session=s, cfg=cfg)
    with pytest.raises(net.DataError):
        registry.fetch_hl_meta(session=s, cfg=cfg)


@pytest.mark.parametrize("status", [403, 500])
def test_http_error_contains_url_and_status(cfg, status):
    cfg.net.retries = 1
    s = FakeSession(
        get_responses=[FakeResp(status, None, text="nope")],
        post_responses=[FakeResp(status, None, text="nope")],
    )
    with pytest.raises(net.HttpError) as ei:
        registry.fetch_binance_perps(session=s, cfg=cfg)
    msg = str(ei.value)
    assert registry.BINANCE_EXINFO_URL in msg and ("HTTP-Status %d" % status) in msg
    with pytest.raises(net.HttpError) as ei2:
        registry.fetch_hl_meta(session=s, cfg=cfg)
    assert registry.HL_INFO_URL in str(ei2.value) and str(status) in str(ei2.value)
    # 500 wird wiederholt, 403 nicht
    n_get = sum(1 for c in s.calls if c[0] == "GET")
    assert n_get == (2 if status == 500 else 1)


# ---------------------------------------------------------------- Aufbau


def test_intersection_and_counts():
    reg = built()
    m = mapping(reg)
    assert set(m) == {"BTC", "ETH", "kPEPE", "kBONK", "kSHIB", "SOL"}
    assert "HYPE" in reg["hl_only"]
    assert "ONLYBINANCEUSDT" not in m.values()
    assert reg["n_hl"] == 10          # 11 minus delisted LUNA
    assert reg["n_binance"] == 8
    assert reg["n_both"] == 6
    assert reg["created_utc"] == "2026-12-01T03:00:00Z"
    assert [e["hl"] for e in reg["entries"]] == sorted(m)


def test_delisted_excluded():
    reg = built()
    assert "LUNA" not in mapping(reg)
    assert "LUNA" not in reg["hl_only"]
    assert "LUNA" in reg["delisted"]


def test_non_usdt_non_perpetual_non_trading_excluded():
    reg = built()
    m = mapping(reg)
    for name in ("XRP", "DOGE", "ADA"):
        assert name not in m
        assert name in reg["hl_only"]


def test_kilo_mapping():
    m = mapping(built())
    assert m["kPEPE"] == "1000PEPEUSDT"
    assert m["kBONK"] == "1000BONKUSDT"
    assert m["kSHIB"] == "SHIBUSDT"          # nur NAMEUSDT vorhanden
    assert m["BTC"] == "BTCUSDT"


def test_kilo_prefers_1000_when_both_exist():
    meta = {"universe": [{"name": "kPEPE"}]}
    reg = registry.build_registry(meta, {"1000PEPEUSDT", "PEPEUSDT"})
    assert mapping(reg)["kPEPE"] == "1000PEPEUSDT"


def test_overrides_take_precedence_and_invalid_ignored():
    meta = {"universe": [{"name": "kPEPE"}, {"name": "BTC"}, {"name": "ETH"}]}
    bs = {"1000PEPEUSDT", "PEPEUSDT", "BTCUSDT", "ETHUSDT"}
    reg = registry.build_registry(meta, bs, overrides={"kPEPE": "PEPEUSDT", "BTC": "XYZUSDT"})
    m = mapping(reg)
    assert m["kPEPE"] == "PEPEUSDT"        # Override gewinnt
    assert m["BTC"] == "BTCUSDT"           # Override-Ziel nicht handelbar -> Heuristik
    assert reg["overrides_ignored"] == ["BTC -> XYZUSDT"]


def test_override_maps_otherwise_unmatched_name():
    meta = {"universe": [{"name": "WEIRD"}]}
    reg = registry.build_registry(meta, {"WRDUSDT"}, overrides={"WEIRD": "wrdusdt"})
    assert mapping(reg) == {"WEIRD": "WRDUSDT"}


# ---------------------------------------------------------------- Speichern/Laden


def test_save_load_roundtrip_utf8(cfg):
    reg = built()
    reg["note"] = "Pruefung äöü → ok"
    path = registry.save_registry(reg, cfg)
    assert path == cfg.paths.state / "registry.json"
    raw = path.read_bytes()
    assert "äöü".encode("utf-8") in raw
    assert b"\n  " in raw                  # eingerueckt
    assert registry.load_registry(cfg) == reg
    # keine temp-Dateien uebrig
    assert sorted(p.name for p in path.parent.iterdir()) == ["registry.json"]


def test_save_overwrites_atomically(cfg, monkeypatch):
    registry.save_registry({"entries": [], "n_both": 0}, cfg)
    calls = []
    real = os.replace
    monkeypatch.setattr(registry.os, "replace", lambda a, b: (calls.append((a, b)), real(a, b)))
    registry.save_registry(built(), cfg)
    assert len(calls) == 1 and str(calls[0][1]).endswith("registry.json")
    assert registry.load_registry(cfg)["n_both"] == 6


def test_load_missing_returns_none(cfg):
    assert registry.load_registry(cfg) is None


def test_load_corrupt_raises_dataerror(cfg):
    cfg.paths.state.mkdir(parents=True)
    (cfg.paths.state / "registry.json").write_text("{kaputt", encoding="utf-8")
    with pytest.raises(net.DataError) as ei:
        registry.load_registry(cfg)
    assert "python -m strategy_desk registry" in str(ei.value)


def test_refresh_registry_fetches_builds_saves(cfg):
    s = ok_session()
    reg = registry.refresh_registry(cfg, session=s)
    assert reg["n_both"] == 6
    assert (cfg.paths.state / "registry.json").is_file()
    assert mapping(registry.load_registry(cfg))["kPEPE"] == "1000PEPEUSDT"


def test_refresh_uses_config_overrides(cfg):
    cfg.registry.overrides = {"kSHIB": "1000PEPEUSDT"}
    reg = registry.refresh_registry(cfg, session=ok_session())
    assert mapping(reg)["kSHIB"] == "1000PEPEUSDT"


# ---------------------------------------------------------------- Abfragen


@pytest.mark.parametrize("sym", ["BTC", "btc", "BTCUSDT", "btcusdt", " Btc "])
@pytest.mark.parametrize("exchange", ["hyperliquid", "binance"])
def test_exists_spellings_btc(cfg, sym, exchange):
    registry.save_registry(built(), cfg)
    assert registry.exists(sym, exchange, cfg) is True


@pytest.mark.parametrize("sym", ["kPEPE", "kpepe", "1000PEPEUSDT", "1000pepeusdt", "1000PEPE"])
def test_exists_spellings_kpepe(cfg, sym):
    reg = built()
    assert registry.exists(sym, "hyperliquid", cfg, reg=reg) is True
    assert registry.exists(sym, "binance", cfg, reg=reg) is True
    assert registry.lookup(sym, cfg, reg=reg) == {"hl": "kPEPE", "binance": "1000PEPEUSDT"}


@pytest.mark.parametrize("sym", ["HYPE", "LUNA", "ONLYBINANCE", "XRP", "ADAUSDT", "PEPE", ""])
def test_exists_false_outside_intersection(cfg, sym):
    reg = built()
    assert registry.exists(sym, "hyperliquid", cfg, reg=reg) is False
    assert registry.exists(sym, "binance", cfg, reg=reg) is False


def test_exists_kshib_via_binance_name(cfg):
    reg = built()
    assert registry.exists("SHIBUSDT", "binance", cfg, reg=reg) is True
    assert registry.lookup("kSHIB", cfg, reg=reg)["binance"] == "SHIBUSDT"


def test_exists_missing_registry_raises(cfg):
    with pytest.raises(net.DataError) as ei:
        registry.exists("BTC", "binance", cfg)
    assert "python -m strategy_desk registry" in str(ei.value)
    str(ei.value).encode("ascii")


def test_exists_unknown_exchange(cfg):
    with pytest.raises(ValueError):
        registry.exists("BTC", "kraken", cfg, reg=built())


def test_lookup_without_file_returns_none(cfg):
    assert registry.lookup("BTC", cfg) is None


def test_binance_symbol_for(cfg):
    assert registry.binance_symbol_for("kPEPE", cfg) is None       # keine Datei
    registry.save_registry(built(), cfg)
    assert registry.binance_symbol_for("kPEPE", cfg) == "1000PEPEUSDT"
    assert registry.binance_symbol_for("kbonk", cfg) == "1000BONKUSDT"
    assert registry.binance_symbol_for("eth", cfg) == "ETHUSDT"
    assert registry.binance_symbol_for("HYPE", cfg) is None


@pytest.mark.parametrize("content", ["{kaputt", "[]", '{"entries": 5}', '{"entries": [1, "x", null]}'])
def test_binance_symbol_for_never_raises(cfg, content):
    cfg.paths.state.mkdir(parents=True)
    (cfg.paths.state / "registry.json").write_text(content, encoding="utf-8")
    assert registry.binance_symbol_for("BTC", cfg) is None


def test_binance_symbol_for_odd_input(cfg):
    registry.save_registry(built(), cfg)
    assert registry.binance_symbol_for(None, cfg) is None  # type: ignore[arg-type]
