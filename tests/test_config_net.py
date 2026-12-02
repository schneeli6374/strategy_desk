"""Tests fuer config.py, net.py und symbols.py (offline, Fake-Antworten)."""
from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from strategy_desk import config as C
from strategy_desk import net, symbols


# ---------------------------------------------------------------- config
@pytest.mark.parametrize(
    "tf,expected",
    [("15m", 35040), ("30m", 17520), ("1h", 8760), ("2h", 4380),
     ("4h", 2190), ("8h", 1095), ("12h", 730), ("1d", 365)],
)
def test_bars_per_year(tf, expected):
    assert C.bars_per_year(tf) == pytest.approx(expected)


def test_unknown_tf_raises():
    with pytest.raises(ValueError):
        C.bars_per_year("3h")


def test_default_tf_is_4h():
    assert C.DEFAULT_TF == "4h"
    assert C.Config().data.tf == "4h"


def ns(**kw):
    base = dict(root=None, symbols=None, tf=None, source=None, synthetic=None, seed=None,
                csv=None, refresh=False, workers=None, train_days=None, perm2=None, perm4=None)
    base.update(kw)
    return argparse.Namespace(**base)


def test_config_from_args_overrides(tmp_path):
    cfg = C.config_from_args(ns(root=str(tmp_path), symbols=["ETH", "SOL"], tf="1h",
                                source="binance_spot", refresh=True, workers=3, perm2=50))
    assert cfg.paths.root == tmp_path.resolve()
    assert cfg.data.symbols == ["ETH", "SOL"]
    assert cfg.data.tf == "1h" and cfg.data.source == "binance_spot"
    assert cfg.data.refresh is True
    assert cfg.workers == 3 and cfg.perm2 == 50 and cfg.perm4 == 200


def test_synthetic_flag_implies_source():
    cfg = C.config_from_args(ns(synthetic=0.5))
    assert cfg.data.source == "synthetic" and cfg.data.synthetic_edge == 0.5


def test_invalid_source_rejected():
    with pytest.raises(ValueError):
        C.config_from_args(ns(source="kraken"))


def test_ensure_dirs(tmp_path):
    p = C.PathsConfig(root=tmp_path)
    p.ensure_dirs()
    for d in ("data", "results", "state", "logs"):
        assert (tmp_path / d).is_dir()


# ---------------------------------------------------------------- net
class Resp:
    def __init__(self, status, payload=None, text="", headers=None):
        self.status_code = status
        self._payload = payload
        self.text = text
        self.headers = headers or {}

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def _next(self):
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def get(self, url, params=None, timeout=None):
        self.calls.append(("GET", url, params))
        return self._next()

    def post(self, url, json=None, timeout=None):
        self.calls.append(("POST", url, json))
        return self._next()


FAST = C.NetConfig(retries=3, retry_pause=0.0, rate_pause=0.0)


def test_request_ok():
    s = FakeSession([Resp(200, {"a": 1})])
    assert net.request_json("GET", "https://x.test/a", session=s, net=FAST) == {"a": 1}


def test_retry_on_429_then_ok():
    slept = []
    s = FakeSession([Resp(429, headers={"Retry-After": "1"}), Resp(503), Resp(200, [1])])
    out = net.request_json("GET", "https://x.test/a", session=s, net=FAST, sleep=slept.append)
    assert out == [1] and len(s.calls) == 3 and slept[0] == 1.0


def test_error_contains_url_and_status():
    s = FakeSession([Resp(400, text="bad symbol")])
    with pytest.raises(net.HttpError) as ei:
        net.request_json("GET", "https://fapi.binance.com/fapi/v1/klines", session=s, net=FAST)
    msg = str(ei.value)
    assert "https://fapi.binance.com/fapi/v1/klines" in msg and "400" in msg
    assert ei.value.status == 400
    assert len(s.calls) == 1  # 4xx wird nicht wiederholt


def test_gives_up_after_retries():
    s = FakeSession([Resp(500)] * 4)
    with pytest.raises(net.HttpError) as ei:
        net.request_json("POST", "https://api.hyperliquid.xyz/info", json={}, session=s,
                         net=FAST, sleep=lambda x: None)
    assert "500" in str(ei.value) and "api.hyperliquid.xyz" in str(ei.value)
    assert len(s.calls) == 4


def test_connection_error_retried():
    s = FakeSession([ConnectionError("boom"), Resp(200, {"ok": True})])
    assert net.request_json("GET", "https://x.test", session=s, net=FAST, sleep=lambda x: None) == {"ok": True}


def test_error_message_ascii():
    e = net.HttpError("https://x.test", 404, "nicht gefunden")
    str(e).encode("ascii")


# ---------------------------------------------------------------- symbols
@pytest.mark.parametrize("raw,expected", [
    ("btc", "BTC"), ("BTCUSDT", "BTC"), ("kPEPE", "kPEPE"),
    ("1000PEPEUSDT", "kPEPE"), ("1000PEPE", "kPEPE"), ("eth", "ETH"),
])
def test_normalize(raw, expected):
    assert symbols.normalize_user_symbol(raw) == expected


def test_kpepe_maps_to_1000pepe():
    assert symbols.default_binance_symbol("kPEPE") == "1000PEPEUSDT"
    assert symbols.binance_candidates("kPEPE")[0] == "1000PEPEUSDT"
    assert symbols.default_binance_symbol("BTC") == "BTCUSDT"


# ---------------------------------------------------------------- Phase 2: Engine/Lab-Config
def test_engine_defaults_spec3():
    e = C.Config().engine
    assert (e.fee_bp, e.slippage_bp, e.funding_bp_8h, e.pf_cap, e.objective) == (4.5, 2.0, 1.0, 20.0, "pf")
    assert e.cost_per_side == pytest.approx(0.00065)
    assert e.funding_per_bar("8h") == pytest.approx(1e-4)
    assert e.funding_per_bar("4h") == pytest.approx(0.5e-4)
    assert e.funding_per_bar("1d") == pytest.approx(3e-4)


def test_lab_defaults_spec3():
    lab = C.Config().lab
    assert (lab.strategy, lab.capital, lab.leverage, lab.size_frac, lab.months) == ("hold", 1000.0, 2.0, 0.95, 12)


def test_lab_flags_and_objective():
    a = ns(strategy="hold", capital=500.0, leverage=3.0, size=0.5, months=6, objective="sharpe")
    cfg = C.config_from_args(a)
    assert (cfg.lab.capital, cfg.lab.leverage, cfg.lab.size_frac, cfg.lab.months) == (500.0, 3.0, 0.5, 6)
    assert cfg.engine.objective == "sharpe"


@pytest.mark.parametrize("kw", [
    dict(objective="cagr"), dict(capital=0.0), dict(leverage=-1.0), dict(size=1.5), dict(size=0.0), dict(months=0),
])
def test_lab_engine_validation(kw):
    with pytest.raises(ValueError):
        C.config_from_args(ns(**kw))


def test_set_engine_costs():
    cfg = C.config_from_args(ns(set=["engine.fee_bp=0", "engine.slippage_bp=0", "engine.funding_bp_8h=0"]))
    assert cfg.engine.cost_per_side == 0.0 and cfg.engine.funding_per_bar("4h") == 0.0
    with pytest.raises(ValueError):
        C.config_from_args(ns(set=["engine.fee_bp=-1"]))
