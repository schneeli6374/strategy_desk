"""Tests fuer strategy_desk.data (SPEC §2). Kein Netzwerk: nur Fake-Sessions."""
from __future__ import annotations

import os
import sys
import time
import types

import numpy as np
import pandas as pd
import pytest

import strategy_desk
from strategy_desk import data
from strategy_desk.config import TIMEFRAMES, Config, tf_ms
from strategy_desk.data import Bars, DataError

STEP = tf_ms("4h")
T0 = int(pd.Timestamp("2021-01-01", tz="UTC").value // 1_000_000)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
class FakeResp:
    def __init__(self, status=200, payload=None, text="", headers=None):
        self.status_code = status
        self._payload = payload
        self.text = text
        self.headers = headers or {}

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    """Session-Protokoll wie requests: get(url, params, timeout) / post(url, json, timeout)."""

    def __init__(self, get=None, post=None):
        self._get = get
        self._post = post
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append(("GET", url, dict(params or {})))
        if self._get is None:
            raise AssertionError("unerwarteter GET %s" % url)
        return self._get(url, params or {})

    def post(self, url, json=None, timeout=None):
        self.calls.append(("POST", url, json))
        if self._post is None:
            raise AssertionError("unerwarteter POST %s" % url)
        return self._post(url, json)


class NoNetSession(FakeSession):
    def __init__(self):
        super().__init__()


class BinanceServer:
    """Simuliert /klines: Kerzen ab T0 bis einschliesslich der laufenden (unfertigen) Kerze."""

    def __init__(self, now_ms, step=STEP, t0=T0):
        self.now = now_ms
        self.step = step
        self.t0 = t0

    def kline(self, open_ms):
        i = (open_ms - self.t0) // self.step
        p = 100.0 + i
        return [open_ms, "%.2f" % p, "%.2f" % (p + 2), "%.2f" % (p - 1), "%.2f" % (p + 1), "10.5",
                open_ms + self.step - 1, "0", 1, "0", "0", "0"]

    def __call__(self, url, params):
        start = max(int(params["startTime"]), self.t0)
        end = min(int(params["endTime"]), self.now)
        limit = int(params["limit"])
        first = self.t0 + -(-(start - self.t0) // self.step) * self.step
        rows = []
        t = first
        while t <= end and len(rows) < limit:
            rows.append(self.kline(t))
            t += self.step
        return FakeResp(200, rows)


def make_cfg(tmp_path, source="binance_perp", tf="4h"):
    cfg = Config()
    cfg.paths.root = tmp_path
    cfg.net.retry_pause = 0.0
    cfg.net.rate_pause = 0.0
    cfg.data.source = source
    cfg.data.tf = tf
    cfg.data.history_start = pd.Timestamp(T0, unit="ms", tz="UTC").isoformat()
    cfg.data.unfinished_margin_s = 0.0  # Fakes arbeiten mit exakten Kerzengrenzen
    return cfg


@pytest.fixture
def fake_registry(monkeypatch):
    """Steuert registry.binance_symbol_for; Rueckgabe = dict HL-Name -> Binance-Symbol."""
    mapping = {}
    mod = types.ModuleType("strategy_desk.registry")
    mod.binance_symbol_for = lambda sym, cfg: mapping.get(sym)
    monkeypatch.setitem(sys.modules, "strategy_desk.registry", mod)
    monkeypatch.setattr(strategy_desk, "registry", mod, raising=False)
    return mapping


def set_age(path, hours):
    t = time.time() - hours * 3600.0
    os.utime(path, (t, t))


# ---------------------------------------------------------------------------
# clean / drop_unfinished
# ---------------------------------------------------------------------------
def _df(times_ms, closes):
    n = len(times_ms)
    c = np.asarray(closes, dtype=float)
    return data._frame(times_ms, c, c + 1, c * 0.5, c, np.ones(n))


def test_clean_drops_duplicates_sorts_and_drops_nan():
    df = _df([T0 + 2 * STEP, T0, T0 + STEP, T0 + STEP, T0 + 3 * STEP], [3, 1, 2, 22, np.nan])
    out = data.clean(df)
    assert list(data._index_ms(out)) == [T0, T0 + STEP, T0 + 2 * STEP]
    assert out["close"].tolist() == [1.0, 22.0, 3.0]  # Duplikat: letzter Wert gewinnt
    assert out.index.tz is not None and out.index.name == "t"
    assert list(out.columns) == data.COLUMNS
    assert all(out[c].dtype == np.float64 for c in data.COLUMNS)


def test_clean_empty():
    assert len(data.clean(data._empty_df())) == 0


def test_drop_unfinished_boundary():
    df = _df([T0, T0 + STEP, T0 + 2 * STEP], [1, 2, 3])
    M = data.UNFINISHED_MARGIN_MS
    # letzte Kerze geschlossen + Sicherheitsmarge vorbei -> bleibt
    assert len(data.drop_unfinished(df, "4h", T0 + 3 * STEP + M)) == 3
    # genau bei Kerzenschluss (innerhalb der Marge) -> noch unsicher -> weg
    assert len(data.drop_unfinished(df, "4h", T0 + 3 * STEP)) == 2
    assert len(data.drop_unfinished(df, "4h", T0 + 3 * STEP + M - 1)) == 2
    assert len(data.drop_unfinished(df, "4h", T0 + 2 * STEP + M + 5)) == 2
    # ohne Marge: exakte Grenze
    assert len(data.drop_unfinished(df, "4h", T0 + 3 * STEP, margin_ms=0)) == 3


# ---------------------------------------------------------------------------
# Binance perp: Paginierung, Cache, inkrementell, refresh
# ---------------------------------------------------------------------------
def test_fetch_binance_perp_paginates_1500(tmp_path):
    cfg = make_cfg(tmp_path)
    now = T0 + 4000 * STEP + STEP // 2
    sess = FakeSession(get=BinanceServer(now))
    df = data.fetch_binance_perp("BTCUSDT", "4h", T0, now, session=sess, cfg=cfg)
    assert len(sess.calls) == 3
    assert [c[2]["startTime"] for c in sess.calls] == [T0, T0 + 1500 * STEP, T0 + 3000 * STEP]
    assert all(c[2]["limit"] == 1500 and c[2]["interval"] == "4h" for c in sess.calls)
    assert all(c[1] == data.BINANCE_PERP_URL for c in sess.calls)
    assert len(df) == 4001  # inkl. unfertiger Kerze; load_bars entfernt sie


def test_rate_pause_between_pages(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg.net.rate_pause = 0.5
    now = T0 + 3200 * STEP
    sleeps = []
    data.fetch_binance_perp("BTCUSDT", "4h", T0, now, session=FakeSession(get=BinanceServer(now)),
                            cfg=cfg, sleep=sleeps.append)
    assert sleeps == [0.5, 0.5]


def test_load_bars_full_then_cache_hit(tmp_path, fake_registry):
    cfg = make_cfg(tmp_path)
    now = T0 + 4000 * STEP + STEP // 2
    sess = FakeSession(get=BinanceServer(now))
    bars = data.load_bars("btc", cfg, session=sess, now_ms=now)
    assert isinstance(bars, Bars)
    assert bars.symbol == "BTC" and bars.source == "binance_perp" and bars.tf == "4h"
    assert bars.meta["cache"] == "full"
    assert len(bars) == 4000  # unfertige letzte Kerze entfernt
    assert int(data._index_ms(bars.df)[-1]) + STEP <= now
    assert sess.calls[0][2]["symbol"] == "BTCUSDT"
    path = data.cache_path(cfg, "binance_perp", "BTC", "4h")
    assert bars.meta["path"] == path and path.name == "binance_perp_BTC_4h.csv"
    assert path.parent == tmp_path / "data"
    # Cache enthaelt nur abgeschlossene Kerzen
    cached = pd.read_csv(path, encoding="utf-8")
    assert list(cached.columns) == ["t"] + data.COLUMNS
    assert int(cached["t"].iloc[-1]) + STEP <= now
    assert len(cached) == 4000
    # zweiter Aufruf: frischer Cache -> kein Netz
    bars2 = data.load_bars("BTC", cfg, session=NoNetSession(), now_ms=now)
    assert bars2.meta["cache"] == "hit"
    pd.testing.assert_frame_equal(bars.df, bars2.df)


def test_cache_validity_12h_and_incremental(tmp_path, fake_registry):
    cfg = make_cfg(tmp_path)
    now = T0 + 1000 * STEP + 10
    data.load_bars("BTC", cfg, session=FakeSession(get=BinanceServer(now)), now_ms=now)
    path = data.cache_path(cfg, "binance_perp", "BTC", "4h")

    set_age(path, 11.5)  # noch gueltig
    later = now + 3 * STEP
    b = data.load_bars("BTC", cfg, session=NoNetSession(), now_ms=later)
    assert b.meta["cache"] == "hit" and len(b) == 1000

    set_age(path, 12.5)  # abgelaufen -> inkrementell
    sess = FakeSession(get=BinanceServer(later))
    b = data.load_bars("BTC", cfg, session=sess, now_ms=later)
    assert b.meta["cache"] == "incremental"
    assert len(sess.calls) == 1
    # ab der letzten Kerze im Cache (wird neu geholt und ueberschrieben)
    assert sess.calls[0][2]["startTime"] == T0 + 999 * STEP
    assert len(b) == 1003
    assert not b.df.index.duplicated().any() and b.df.index.is_monotonic_increasing
    assert (time.time() - path.stat().st_mtime) < 60  # Cache neu geschrieben
    assert len(pd.read_csv(path, encoding="utf-8")) == 1003


def test_incremental_without_new_bars_keeps_cache(tmp_path, fake_registry):
    cfg = make_cfg(tmp_path)
    now = T0 + 200 * STEP + 10
    data.load_bars("BTC", cfg, session=FakeSession(get=BinanceServer(now)), now_ms=now)
    path = data.cache_path(cfg, "binance_perp", "BTC", "4h")
    set_age(path, 20)
    b = data.load_bars("BTC", cfg, session=FakeSession(get=BinanceServer(now)), now_ms=now)
    assert b.meta["cache"] == "incremental" and len(b) == 200
    assert (time.time() - path.stat().st_mtime) < 60


def test_refresh_forces_full_reload(tmp_path, fake_registry):
    cfg = make_cfg(tmp_path)
    now = T0 + 300 * STEP + 10
    data.load_bars("BTC", cfg, session=FakeSession(get=BinanceServer(now)), now_ms=now)
    cfg.data.refresh = True
    sess = FakeSession(get=BinanceServer(now))
    b = data.load_bars("BTC", cfg, session=sess, now_ms=now)
    assert b.meta["cache"] == "full"
    assert sess.calls[0][2]["startTime"] == T0


def test_cache_with_duplicates_and_unsorted_is_cleaned(tmp_path, fake_registry):
    cfg = make_cfg(tmp_path)
    cfg.paths.ensure_dirs()
    path = data.cache_path(cfg, "binance_perp", "ETH", "4h")
    lines = ["t,open,high,low,close,volume",
             "%d,2,3,1,2,1" % (T0 + STEP),
             "%d,1,2,0.5,1,1" % T0,
             "%d,9,9,9,9,9" % (T0 + STEP),
             "%d,3,4,2,3,1" % (T0 + 2 * STEP)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    b = data.load_bars("ETH", cfg, session=NoNetSession(), now_ms=T0 + 10 * STEP)
    assert b.meta["cache"] == "hit"
    assert list(data._index_ms(b.df)) == [T0, T0 + STEP, T0 + 2 * STEP]
    assert b.close.tolist() == [1.0, 9.0, 3.0]


def test_registry_mapping_used(tmp_path, fake_registry):
    fake_registry["kPEPE"] = "1000PEPEUSDT"
    cfg = make_cfg(tmp_path)
    now = T0 + 50 * STEP + 1
    sess = FakeSession(get=BinanceServer(now))
    b = data.load_bars("1000PEPEUSDT", cfg, session=sess, now_ms=now)
    assert b.symbol == "kPEPE"
    assert sess.calls[0][2]["symbol"] == "1000PEPEUSDT"
    assert b.meta["path"].name == "binance_perp_kPEPE_4h.csv"


def test_registry_missing_falls_back_to_heuristic(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "strategy_desk.registry", None)  # -> ImportError
    monkeypatch.delattr(strategy_desk, "registry", raising=False)
    cfg = make_cfg(tmp_path)
    now = T0 + 50 * STEP + 1
    sess = FakeSession(get=BinanceServer(now))
    data.load_bars("kPEPE", cfg, session=sess, now_ms=now)
    assert sess.calls[0][2]["symbol"] == "1000PEPEUSDT"


# ---------------------------------------------------------------------------
# Fehler, Retries, Spot-Fallback
# ---------------------------------------------------------------------------
def test_http_error_message_contains_url_and_status(tmp_path, fake_registry):
    cfg = make_cfg(tmp_path)
    sess = FakeSession(get=lambda url, p: FakeResp(400, text='{"code":-1121,"msg":"Invalid symbol."}'))
    with pytest.raises(DataError) as ei:
        data.load_bars("NOPE", cfg, session=sess, now_ms=T0 + 100 * STEP)
    msg = str(ei.value)
    assert data.BINANCE_PERP_URL in msg
    assert "HTTP-Status 400" in msg
    assert "NOPE" in msg and "binance_perp" in msg
    msg.encode("ascii")
    assert len(sess.calls) == 1  # 400 wird nicht wiederholt
    assert not data.cache_path(cfg, "binance_perp", "NOPE", "4h").exists()


def test_retry_on_429(tmp_path, fake_registry):
    cfg = make_cfg(tmp_path)
    cfg.net.retry_pause = 1.0
    now = T0 + 20 * STEP + 1
    server = BinanceServer(now)
    state = {"n": 0}

    def handler(url, params):
        state["n"] += 1
        if state["n"] == 1:
            return FakeResp(429, text="Too many requests")
        return server(url, params)

    sleeps = []
    b = data.load_bars("BTC", cfg, session=FakeSession(get=handler), now_ms=now, sleep=sleeps.append)
    assert len(b) == 20
    assert state["n"] == 2
    assert sleeps == [1.0]  # Retry-Pause injiziert, nicht wirklich geschlafen


def test_retries_exhausted_message(tmp_path, fake_registry):
    cfg = make_cfg(tmp_path)
    cfg.net.retries = 2
    sess = FakeSession(get=lambda url, p: FakeResp(503, text="busy"))
    with pytest.raises(DataError) as ei:
        data.load_bars("BTC", cfg, session=sess, now_ms=T0 + 100 * STEP, sleep=lambda s: None)
    assert "HTTP-Status 503" in str(ei.value) and data.BINANCE_PERP_URL in str(ei.value)
    assert len(sess.calls) == 3


def test_empty_response_raises_dataerror(tmp_path, fake_registry):
    cfg = make_cfg(tmp_path)
    sess = FakeSession(get=lambda url, p: FakeResp(200, []))
    with pytest.raises(DataError) as ei:
        data.load_bars("BTC", cfg, session=sess, now_ms=T0 + 100 * STEP)
    msg = str(ei.value)
    assert "BTC" in msg and "binance_perp" in msg and data.BINANCE_PERP_URL in msg
    assert not data.cache_path(cfg, "binance_perp", "BTC", "4h").exists()


def test_only_unfinished_candle_raises(tmp_path, fake_registry):
    cfg = make_cfg(tmp_path)
    now = T0 + STEP // 2  # nur die laufende Kerze existiert
    with pytest.raises(DataError):
        data.load_bars("BTC", cfg, session=FakeSession(get=BinanceServer(now)), now_ms=now)


def test_spot_fallback_to_second_host(tmp_path, fake_registry):
    cfg = make_cfg(tmp_path, source="binance_spot")
    now = T0 + 2500 * STEP + 1
    server = BinanceServer(now)

    def handler(url, params):
        if url == data.BINANCE_SPOT_URLS[0]:
            return FakeResp(451, text="restricted location")
        return server(url, params)

    sess = FakeSession(get=handler)
    b = data.load_bars("ETH", cfg, session=sess, now_ms=now)
    assert len(b) == 2500 and b.source == "binance_spot"
    assert sess.calls[0][1] == data.BINANCE_SPOT_URLS[0]
    second = [c for c in sess.calls if c[1] == data.BINANCE_SPOT_URLS[1]]
    assert len(second) == 3  # Limit 1000 -> 3 Seiten
    assert all(c[2]["limit"] == 1000 for c in second)


def test_spot_all_hosts_fail(tmp_path, fake_registry):
    cfg = make_cfg(tmp_path, source="binance_spot")
    sess = FakeSession(get=lambda url, p: FakeResp(403, text="forbidden"))
    with pytest.raises(DataError) as ei:
        data.load_bars("ETH", cfg, session=sess, now_ms=T0 + 100 * STEP)
    msg = str(ei.value)
    assert all(u in msg for u in data.BINANCE_SPOT_URLS)
    assert "HTTP-Status 403" in msg


def test_non_list_response_raises(tmp_path):
    cfg = make_cfg(tmp_path)
    sess = FakeSession(get=lambda url, p: FakeResp(200, {"code": -1}))
    with pytest.raises(DataError) as ei:
        data.fetch_binance_perp("BTCUSDT", "4h", T0, T0 + STEP * 10, session=sess, cfg=cfg)
    assert data.BINANCE_PERP_URL in str(ei.value)


# ---------------------------------------------------------------------------
# Hyperliquid
# ---------------------------------------------------------------------------
def hl_server(now, first_available, step=STEP):
    def handler(url, body):
        assert url == data.HYPERLIQUID_URL
        assert body["type"] == "candleSnapshot"
        req = body["req"]
        start = max(int(req["startTime"]), first_available)
        end = min(int(req["endTime"]), now)
        t = first_available + -(-(start - first_available) // step) * step
        rows = []
        while t <= end:
            p = 50.0 + (t - first_available) / step
            rows.append({"t": t, "T": t + step - 1, "s": req["coin"], "i": req["interval"],
                         "o": str(p), "c": str(p + 0.5), "h": str(p + 1), "l": str(p - 1),
                         "v": "123.4", "n": 7})
            t += step
        return FakeResp(200, rows)
    return handler


def test_hyperliquid_parsing_and_notice(tmp_path):
    cfg = make_cfg(tmp_path, source="hyperliquid")
    first = T0 + 1000 * STEP  # Historie beginnt spaeter als history_start
    now = first + 300 * STEP + 5
    sess = FakeSession(post=hl_server(now, first))
    b = data.load_bars("kPEPE", cfg, session=sess, now_ms=now)
    assert sess.calls[0][2]["req"]["coin"] == "kPEPE"
    assert sess.calls[0][2]["req"]["interval"] == "4h"
    assert len(b) == 300  # unfertige Kerze weg
    assert b.open[0] == 50.0 and b.close[0] == 50.5 and b.high[0] == 51.0 and b.low[0] == 49.0
    assert b.volume[0] == pytest.approx(123.4)
    assert int(data._index_ms(b.df)[0]) == first
    notice = b.meta["notice"]
    assert "5000" in notice and "4 Jahre" in notice
    assert "Erste verfuegbare Kerze" in notice
    notice.encode("ascii")
    # Cache-Hit liefert den Hinweis weiterhin
    b2 = data.load_bars("kPEPE", cfg, session=NoNetSession(), now_ms=now)
    assert b2.meta["cache"] == "hit" and "5000" in b2.meta["notice"]


def test_fetch_hyperliquid_direct_attrs(tmp_path):
    cfg = make_cfg(tmp_path, source="hyperliquid")
    now = T0 + 10 * STEP + 5
    df = data.fetch_hyperliquid("BTC", "4h", T0, now, session=FakeSession(post=hl_server(now, T0)), cfg=cfg)
    assert len(df) == 11
    assert "5000" in df.attrs["notice"]
    assert "Erste verfuegbare" not in df.attrs["notice"]


def test_hyperliquid_bad_response(tmp_path):
    cfg = make_cfg(tmp_path, source="hyperliquid")
    sess = FakeSession(post=lambda url, body: FakeResp(200, None))
    with pytest.raises(DataError) as ei:
        data.load_bars("BTC", cfg, session=sess, now_ms=T0 + 100 * STEP)
    assert data.HYPERLIQUID_URL in str(ei.value) and "BTC" in str(ei.value)


def test_hyperliquid_http_error(tmp_path):
    cfg = make_cfg(tmp_path, source="hyperliquid")
    sess = FakeSession(post=lambda url, body: FakeResp(422, text="bad coin"))
    with pytest.raises(DataError) as ei:
        data.load_bars("XYZ", cfg, session=sess, now_ms=T0 + 100 * STEP)
    assert "HTTP-Status 422" in str(ei.value) and data.HYPERLIQUID_URL in str(ei.value)


# ---------------------------------------------------------------------------
# Synthetic
# ---------------------------------------------------------------------------
def _ohlc_valid(df):
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    return (h >= np.maximum(o, c)).all() and (l <= np.minimum(o, c)).all() and (l > 0).all()


def test_synthetic_reproducible_and_valid():
    a = data.make_synthetic("4h", 3000, seed=7, edge=0.5)
    b = data.make_synthetic("4h", 3000, seed=7, edge=0.5)
    pd.testing.assert_frame_equal(a, b)
    c = data.make_synthetic("4h", 3000, seed=8, edge=0.5)
    assert not np.allclose(a["close"], c["close"])
    assert len(a) == 3000 and _ohlc_valid(a)
    assert a.index.tz is not None and a.index[-1] < pd.Timestamp(data.SYN_END, tz="UTC") and a.index[-1] + pd.Timedelta(hours=4) == pd.Timestamp(data.SYN_END, tz="UTC")
    assert (np.diff(data._index_ms(a)) == STEP).all()
    assert np.allclose(a["open"].to_numpy()[1:], a["close"].to_numpy()[:-1])


def test_synthetic_edge_changes_data_and_zero_is_none():
    base = data.make_synthetic("1h", 2000, seed=3, edge=None)
    zero = data.make_synthetic("1h", 2000, seed=3, edge=0.0)
    pd.testing.assert_frame_equal(base, zero)
    e = data.make_synthetic("1h", 2000, seed=3, edge=0.5)
    assert not np.allclose(base["close"], e["close"])
    assert _ohlc_valid(base) and _ohlc_valid(e)


def test_synthetic_invalid_args():
    with pytest.raises(ValueError):
        data.make_synthetic("4h", 1000, 1, edge=-0.1)
    with pytest.raises(ValueError):
        data.make_synthetic("3h", 1000, 1)


def _tsmom_tstat(df, n=20):
    lc = np.log(df["close"].to_numpy())
    sig = np.sign(pd.Series(lc).diff(n).fillna(0.0).to_numpy())
    r = sig[:-1] * np.diff(lc)
    return r.mean() / r.std() * np.sqrt(len(r))


def test_synthetic_trend_edge_is_exploitable():
    """edge=0.5 muss fuer Trendfolge (tsmom) klar messbar sein, edge=None nicht."""
    for seed in (1, 2, 3):
        t_edge = _tsmom_tstat(data.make_synthetic("4h", 8760, seed, edge=0.5))
        t_none = _tsmom_tstat(data.make_synthetic("4h", 8760, seed, edge=None))
        assert t_edge > 4.0
        assert abs(t_none) < 3.0


def test_load_bars_synthetic_offline(tmp_path):
    cfg = make_cfg(tmp_path, source="synthetic")
    cfg.data.synthetic_bars = 1500
    cfg.data.synthetic_edge = 0.5
    b = data.load_bars("BTC", cfg, session=NoNetSession())
    assert b.meta["cache"] == "generated" and len(b) == 1500
    path = b.meta["path"]
    assert path == tmp_path / "data" / "synthetic_BTC_4h.csv" and path.is_file()
    again = data.load_csv(path)
    np.testing.assert_allclose(again["close"].to_numpy(), b.close)
    b.meta["notice"].encode("ascii")
    for d in ("data", "results", "state", "logs"):
        assert (tmp_path / d).is_dir()


# ---------------------------------------------------------------------------
# bars_per_year, Bars
# ---------------------------------------------------------------------------
EXPECTED_BPY = {"15m": 35040.0, "30m": 17520.0, "1h": 8760.0, "2h": 4380.0,
                "4h": 2190.0, "8h": 1095.0, "12h": 730.0, "1d": 365.0}


@pytest.mark.parametrize("tf", list(TIMEFRAMES))
def test_bars_per_year_all_timeframes(tf):
    df = data.make_synthetic(tf, 10, seed=1)
    b = Bars(df, "BTC", tf, "synthetic")
    assert b.bars_per_year == pytest.approx(EXPECTED_BPY[tf])
    assert (np.diff(data._index_ms(df)) == tf_ms(tf)).all()


def test_bars_attributes():
    df = data.make_synthetic("4h", 50, seed=1)
    b = Bars(df, "ETH", "4h", "synthetic")
    assert len(b) == 50
    for arr in (b.open, b.high, b.low, b.close, b.volume):
        assert isinstance(arr, np.ndarray) and arr.dtype == np.float64 and len(arr) == 50
    assert isinstance(b.times, pd.DatetimeIndex) and str(b.times.tz) == "UTC"
    assert b.cache == {} and b.meta["cache"] is None
    repr(b).encode("ascii")


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------
def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def test_load_csv_ms_epoch(tmp_path):
    p = _write(tmp_path / "a.csv", "t,o,h,l,c,v\n%d,1,2,0.5,1.5,10\n%d,1.5,2,1,1.8,11\n" % (T0, T0 + STEP))
    df = data.load_csv(p)
    assert list(data._index_ms(df)) == [T0, T0 + STEP]
    assert df["close"].tolist() == [1.5, 1.8] and df["volume"].tolist() == [10.0, 11.0]


def test_load_csv_seconds_epoch_without_volume(tmp_path):
    s0 = T0 // 1000
    p = _write(tmp_path / "b.csv", "t,o,h,l,c\n%d,1,2,0.5,1.5\n%d,1.5,2,1,1.8\n" % (s0 + 14400, s0))
    df = data.load_csv(p)
    assert list(data._index_ms(df)) == [T0, T0 + STEP]  # sortiert
    assert df["volume"].isna().all()  # nicht erfunden


def test_load_csv_iso_dates_and_long_names(tmp_path):
    p = _write(tmp_path / "c.csv",
               "time,open,high,low,close,volume\n2021-01-01,1,2,0.5,1.5,3\n2021-01-01T04:00:00Z,1.5,2,1,1.8,4\n")
    df = data.load_csv(p)
    assert list(data._index_ms(df)) == [T0, T0 + STEP]


def test_load_csv_errors(tmp_path):
    with pytest.raises(DataError) as ei:
        data.load_csv(tmp_path / "fehlt.csv")
    assert "fehlt.csv" in str(ei.value)
    p = _write(tmp_path / "d.csv", "t,o,h,c\n1,1,1,1\n")
    with pytest.raises(DataError) as ei:
        data.load_csv(p)
    assert "l" in str(ei.value) and "Spalten fehlen" in str(ei.value)
    p = _write(tmp_path / "e.csv", "t,o,h,l,c\n")
    with pytest.raises(DataError):
        data.load_csv(p)
    p = _write(tmp_path / "f.csv", "t,o,h,l,c\n%d,x,y,z,w\n" % T0)
    with pytest.raises(DataError):
        data.load_csv(p)


def test_load_bars_csv_source(tmp_path):
    p = _write(tmp_path / "g.csv", "t,o,h,l,c\n%d,1,2,0.5,1.5\n%d,1.5,2,1,1.8\n%d,1.8,2,1,1.9\n"
               % (T0, T0 + STEP, T0 + 2 * STEP))
    cfg = make_cfg(tmp_path, source="csv")
    cfg.data.csv_path = p
    b = data.load_bars("BTC", cfg, session=NoNetSession(), now_ms=T0 + 2 * STEP + 1)
    assert b.meta["cache"] == "file" and len(b) == 2  # letzte Kerze noch unfertig
    cfg.data.csv_path = None
    with pytest.raises(DataError):
        data.load_bars("BTC", cfg)


def test_synthetic_explicit_start_and_no_future_1d():
    df = data.make_synthetic("4h", 10, seed=1, start="2020-01-01")
    assert df.index[0] == pd.Timestamp("2020-01-01", tz="UTC")
    big = data.make_synthetic("1d", 12000, seed=1)
    assert big.index[-1] < pd.Timestamp(data.SYN_END, tz="UTC")


def test_synthetic_differs_per_symbol_but_reproducible(tmp_path):
    cfg = make_cfg(tmp_path, source="synthetic")
    cfg.data.synthetic_bars = 500
    btc1 = data.load_bars("BTC", cfg)
    btc2 = data.load_bars("btc", cfg)
    eth = data.load_bars("ETH", cfg)
    assert np.array_equal(btc1.close, btc2.close)
    assert not np.array_equal(btc1.close, eth.close)
    assert data.synthetic_seed_for("BTC", 42) != data.synthetic_seed_for("ETH", 42)


def test_spot_uses_spot_symbol_not_1000():
    from strategy_desk import symbols
    assert symbols.default_binance_spot_symbol("kPEPE") == "PEPEUSDT"
    assert symbols.default_binance_spot_symbol("1000PEPEUSDT") == "PEPEUSDT"
    assert symbols.default_binance_spot_symbol("btc") == "BTCUSDT"


def test_incremental_overwrites_intermediate_last_candle(tmp_path, fake_registry):
    """Wurde die letzte Kerze als Zwischenstand gespeichert, korrigiert der naechste Lauf sie."""
    cfg = make_cfg(tmp_path)
    now = T0 + 100 * STEP + 10
    data.load_bars("BTC", cfg, session=FakeSession(get=BinanceServer(now)), now_ms=now)
    path = data.cache_path(cfg, "binance_perp", "BTC", "4h")
    raw = pd.read_csv(path, encoding="utf-8")
    good_close = float(raw["close"].iloc[-1])
    raw.loc[raw.index[-1], "close"] = good_close * 0.5  # simulierter Zwischenstand
    raw.to_csv(path, index=False)
    set_age(path, 13)
    b = data.load_bars("BTC", cfg, session=FakeSession(get=BinanceServer(now + STEP)), now_ms=now + STEP)
    assert b.meta["cache"] == "incremental"
    assert b.df["close"].iloc[99] == pytest.approx(good_close)
    assert not b.df.index.duplicated().any()


def test_incremental_gap_triggers_full_reload(tmp_path, fake_registry):
    """Luecke zwischen Cache und neuen Daten -> nie mit Luecke speichern, voll neu laden."""
    cfg = make_cfg(tmp_path)
    now = T0 + 50 * STEP + 10
    data.load_bars("BTC", cfg, session=FakeSession(get=BinanceServer(now)), now_ms=now)
    path = data.cache_path(cfg, "binance_perp", "BTC", "4h")
    set_age(path, 13)
    later = T0 + 200 * STEP + 10

    class GapServer:
        def __init__(self):
            self.full = BinanceServer(later)
            self.n = 0

        def __call__(self, url, params):
            self.n += 1
            if self.n == 1:  # erste (inkrementelle) Antwort beginnt erst bei Bar 120 -> Luecke
                p = dict(params)
                p["startTime"] = max(int(p["startTime"]), T0 + 120 * STEP)
                return self.full(url, p)
            return self.full(url, params)

    b = data.load_bars("BTC", cfg, session=FakeSession(get=GapServer()), now_ms=later)
    assert b.meta["cache"] == "full"
    assert "Luecke" in (b.meta["notice"] or "")
    steps = np.diff(data._index_ms(b.df))
    assert (steps == STEP).all() and len(b) == 200


def test_write_error_becomes_data_error(tmp_path):
    cfg = make_cfg(tmp_path, source="synthetic")
    cfg.data.synthetic_bars = 50
    target = data.cache_path(cfg, "synthetic", "BTC", "4h")
    target.mkdir(parents=True)  # Ziel ist ein Ordner -> nicht schreibbar
    with pytest.raises(data.DataError) as ei:
        data.load_bars("BTC", cfg)
    assert "nicht schreibbar" in str(ei.value)
    assert not target.with_name(target.name + ".tmp").exists()


def test_csv_roundtrip_bit_exact(tmp_path):
    df = data.make_synthetic("4h", 3000, seed=11, edge=0.5)
    path = tmp_path / "x.csv"
    data._write_csv(df, path)
    back = data.load_csv(path)
    for col in ("open", "high", "low", "close"):
        assert np.array_equal(back[col].to_numpy(), df[col].to_numpy())
