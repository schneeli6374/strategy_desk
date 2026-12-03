"""Kerzendaten laden, cachen und erzeugen (SPEC §2).

Quellen: binance_perp (Standard), binance_spot (Fallback), hyperliquid, csv, synthetic.
Regeln: paginieren, Rate-Limit-Pausen, Retries (net.request_json), CSV-Cache in data/
(12 h gueltig, inkrementell, --refresh), unfertige letzte Kerze immer entfernen,
Duplikate droppen, sortieren. Fehlen Daten -> DataError, nie Zahlen erfinden.
"""
from __future__ import annotations

import math
import os
import time
import warnings
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from . import config as _config
from .config import Config, tf_ms
from .net import DataError, HttpError, default_session, request_json
from .symbols import default_binance_spot_symbol, default_binance_symbol, normalize_user_symbol

__all__ = [
    "Bars",
    "DataError",
    "COLUMNS",
    "BINANCE_PERP_URL",
    "BINANCE_SPOT_URLS",
    "HYPERLIQUID_URL",
    "HYPERLIQUID_NOTICE",
    "clean",
    "drop_unfinished",
    "fetch_binance_perp",
    "fetch_binance_spot",
    "fetch_hyperliquid",
    "load_csv",
    "make_synthetic",
    "cache_path",
    "load_bars",
]

COLUMNS = ["open", "high", "low", "close", "volume"]
OHLC = ["open", "high", "low", "close"]

BINANCE_PERP_URL = "https://fapi.binance.com/fapi/v1/klines"
BINANCE_SPOT_URLS = (
    "https://api.binance.com/api/v3/klines",
    "https://data-api.binance.vision/api/v3/klines",
)
HYPERLIQUID_URL = "https://api.hyperliquid.xyz/info"
HYPERLIQUID_NOTICE = (
    "Hinweis: Hyperliquid liefert nur die letzten ca. 5000 Kerzen je Intervall -> "
    "4 Jahre Historie sind damit nicht moeglich (fuer lange Historie --source binance_perp)."
)

# Sicherheitsgrenze gegen Endlosschleifen bei fehlerhaften Antworten
_MAX_PAGES = 100000


# ---------------------------------------------------------------------------
# Bars-Container
# ---------------------------------------------------------------------------
class Bars:
    """OHLCV-Zeitreihe eines Symbols.

    df: Index = DatetimeIndex (UTC, Name "t", Bar-Oeffnungszeit), Spalten open, high,
    low, close, volume (float64). meta: z. B. cache-Status, Pfad, Hinweis.
    cache: Indikator-Cache (wird ab Phase 2 genutzt).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        symbol: str,
        tf: str,
        source: str,
        meta: Optional[Dict[str, Any]] = None,
    ):
        _config.tf_hours(tf)  # validiert den Timeframe
        self.cache: Dict[Any, Any] = {}
        self.df = df
        self.symbol = symbol
        self.tf = tf
        self.source = source
        self.meta: Dict[str, Any] = {"cache": None, "path": None, "notice": None}
        if meta:
            self.meta.update(meta)

    @property
    def df(self) -> pd.DataFrame:
        return self._df

    @df.setter
    def df(self, value: pd.DataFrame) -> None:
        """Neue Daten -> Indikator-Cache leeren (sonst lieferten Indikatoren alte Werte).

        Werte des DataFrames bitte nie in-place aendern; fuer veraenderte Daten
        (z. B. Permutationen in Phase 4) immer ein neues Bars-Objekt bauen.
        """
        self._df = value
        self.cache.clear()

    def _col(self, name: str) -> np.ndarray:
        return self.df[name].to_numpy(dtype=np.float64)

    @property
    def open(self) -> np.ndarray:
        return self._col("open")

    @property
    def high(self) -> np.ndarray:
        return self._col("high")

    @property
    def low(self) -> np.ndarray:
        return self._col("low")

    @property
    def close(self) -> np.ndarray:
        return self._col("close")

    @property
    def volume(self) -> np.ndarray:
        return self._col("volume")

    @property
    def times(self) -> pd.DatetimeIndex:
        return self.df.index

    @property
    def bars_per_year(self) -> float:
        return _config.bars_per_year(self.tf)

    def __len__(self) -> int:
        return len(self.df)

    def __repr__(self) -> str:
        if len(self.df):
            span = "%s .. %s" % (self.df.index[0], self.df.index[-1])
        else:
            span = "leer"
        return "Bars(%s, %s, %s, n=%d, %s)" % (self.symbol, self.source, self.tf, len(self.df), span)


# ---------------------------------------------------------------------------
# Hilfsfunktionen
# ---------------------------------------------------------------------------
def _empty_df() -> pd.DataFrame:
    idx = pd.DatetimeIndex([], tz="UTC", name="t")
    return pd.DataFrame({c: pd.Series([], dtype=np.float64) for c in COLUMNS}, index=idx)


def _frame(open_ms, o, h, l, c, v) -> pd.DataFrame:
    """Baut einen Standard-DataFrame aus Spalten (open_ms = Oeffnungszeit in ms)."""
    idx = pd.DatetimeIndex(pd.to_datetime(np.asarray(open_ms, dtype=np.int64), unit="ms", utc=True), name="t")
    data = {}
    for name, col in zip(COLUMNS, (o, h, l, c, v)):
        arr = np.asarray(col)
        if arr.dtype.kind in "fiu":
            data[name] = arr.astype(np.float64)
        else:  # Strings (Binance/Hyperliquid) oder gemischt -> nicht lesbar = NaN
            data[name] = pd.to_numeric(pd.Series(arr, dtype=object), errors="coerce").to_numpy(dtype=np.float64)
    return pd.DataFrame(data, index=idx)


def _index_ms(df: pd.DataFrame) -> np.ndarray:
    """Oeffnungszeiten des Index als int64-Millisekunden."""
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    return _dt_to_ms(idx.tz_convert("UTC"))


def _dt_to_ms(idx: pd.DatetimeIndex) -> np.ndarray:
    """tz-aware DatetimeIndex -> int64 ms (unabhaengig von der internen Aufloesung)."""
    delta = idx - pd.Timestamp(0, tz="UTC")
    return np.asarray(delta // pd.Timedelta(milliseconds=1), dtype=np.int64)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _to_ms(value) -> int:
    """Datum (String/Timestamp) -> UTC-Millisekunden; ohne Zeitzone gilt UTC."""
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return int(ts.tz_convert("UTC").value // 1_000_000)


# ---------------------------------------------------------------------------
# Bereinigung
# ---------------------------------------------------------------------------
def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Duplikate (Index, keep='last') droppen, sortieren, ungueltige OHLC-Zeilen entfernen.

    Zeilen mit NaN oder Werten <= 0 in open/high/low/close werden entfernt (nicht
    aufgefuellt: keine erfundenen Zahlen). volume darf NaN sein (z. B. CSV ohne v).
    """
    if df is None or len(df) == 0:
        return _empty_df()
    out = df.copy()
    idx = pd.DatetimeIndex(out.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    out.index = idx.rename("t")
    for c in COLUMNS:
        if c not in out.columns:
            out[c] = np.nan
    out = out[COLUMNS].astype(np.float64)
    out = out[~out.index.duplicated(keep="last")]
    out = out.sort_index()
    ohlc = out[OHLC].to_numpy()
    ok = np.isfinite(ohlc).all(axis=1) & (ohlc > 0).all(axis=1) & ~pd.isna(out.index)
    out = out[ok]
    return out


UNFINISHED_MARGIN_MS = 60_000  # Sicherheitsmarge gegen vorgehende lokale Uhr / spaete Boersen-Updates


def drop_unfinished(
    df: pd.DataFrame, tf: str, now_ms: Optional[int] = None, margin_ms: int = UNFINISHED_MARGIN_MS
) -> pd.DataFrame:
    """Entfernt Kerzen, die noch nicht sicher geschlossen sind.

    Geschlossen gilt eine Kerze erst, wenn open + tf_ms + margin_ms <= now_ms
    (Standard-Marge 60 s, damit ein Zwischenstand nie als fertige Kerze gespeichert wird).
    """
    if df is None or len(df) == 0:
        return df if df is not None else _empty_df()
    now = _now_ms() if now_ms is None else int(now_ms)
    closed = _index_ms(df) + tf_ms(tf) + int(margin_ms) <= now
    if closed.all():
        return df
    return df[closed]


# ---------------------------------------------------------------------------
# Binance
# ---------------------------------------------------------------------------
def _parse_binance(rows: List[list], url: str) -> pd.DataFrame:
    try:
        open_ms = [int(r[0]) for r in rows]
        cols = [[r[i] for r in rows] for i in range(1, 6)]
    except (TypeError, ValueError, IndexError) as exc:
        raise DataError("Unerwartetes Kline-Format von URL %s (%s)" % (url, exc))
    return _frame(open_ms, *cols)


def _fetch_binance(
    url: str,
    symbol: str,
    tf: str,
    start_ms: int,
    end_ms: int,
    limit: int,
    *,
    session,
    cfg: Config,
    sleep: Callable[[float], None],
) -> pd.DataFrame:
    step = tf_ms(tf)
    start = int(start_ms)
    end = int(end_ms)
    frames: List[pd.DataFrame] = []
    pages = 0
    while start <= end and pages < _MAX_PAGES:
        if pages > 0 and cfg.net.rate_pause > 0:
            sleep(cfg.net.rate_pause)
        params = {"symbol": symbol, "interval": tf, "startTime": start, "endTime": end, "limit": int(limit)}
        rows = request_json("GET", url, params=params, session=session, net=cfg.net, sleep=sleep)
        pages += 1
        if not isinstance(rows, list):
            raise DataError(
                "Unerwartete Antwort von URL %s fuer %s: %s" % (url, symbol, str(rows)[:200])
            )
        if not rows:
            break
        frames.append(_parse_binance(rows, url))
        last_open = int(rows[-1][0])
        nxt = last_open + step
        if len(rows) < int(limit) or nxt <= start:
            break
        start = nxt
    if not frames:
        return _empty_df()
    return pd.concat(frames)


def fetch_binance_perp(
    symbol_binance: str,
    tf: str,
    start_ms: int,
    end_ms: int,
    *,
    session=None,
    cfg: Optional[Config] = None,
    sleep: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Klines von Binance USDT-Perps (fapi), paginiert mit limit=cfg.data.binance_perp_limit."""
    cfg = cfg or Config()
    return _fetch_binance(
        BINANCE_PERP_URL,
        symbol_binance,
        tf,
        start_ms,
        end_ms,
        cfg.data.binance_perp_limit,
        session=session,
        cfg=cfg,
        sleep=sleep,
    )


def fetch_binance_spot(
    symbol_binance: str,
    tf: str,
    start_ms: int,
    end_ms: int,
    *,
    session=None,
    cfg: Optional[Config] = None,
    sleep: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Klines von Binance Spot; Hosts der Reihe nach (api.binance.com, data-api.binance.vision)."""
    cfg = cfg or Config()
    errors: List[str] = []
    for url in BINANCE_SPOT_URLS:
        try:
            return _fetch_binance(
                url,
                symbol_binance,
                tf,
                start_ms,
                end_ms,
                cfg.data.binance_spot_limit,
                session=session,
                cfg=cfg,
                sleep=sleep,
            )
        except HttpError as exc:
            errors.append(str(exc))
    raise DataError("Binance Spot: alle Hosts fehlgeschlagen fuer %s: %s" % (symbol_binance, " | ".join(errors)))


# ---------------------------------------------------------------------------
# Hyperliquid
# ---------------------------------------------------------------------------
def _parse_hyperliquid(rows: List[dict], coin: str) -> pd.DataFrame:
    try:
        open_ms = [int(r["t"]) for r in rows]
        o = [r["o"] for r in rows]
        h = [r["h"] for r in rows]
        l = [r["l"] for r in rows]  # noqa: E741
        c = [r["c"] for r in rows]
        v = [r.get("v") for r in rows]
    except (TypeError, ValueError, KeyError) as exc:
        raise DataError(
            "Unerwartetes candleSnapshot-Format fuer %s von URL %s (%s)" % (coin, HYPERLIQUID_URL, exc)
        )
    return _frame(open_ms, o, h, l, c, v)


def fetch_hyperliquid(
    coin: str,
    tf: str,
    start_ms: int,
    end_ms: int,
    *,
    session=None,
    cfg: Optional[Config] = None,
    sleep: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Kerzen per candleSnapshot (POST). Hinweistext steht in df.attrs['notice'].

    Hyperliquid haelt nur ca. cfg.data.hyperliquid_max_bars Kerzen je Intervall vor;
    beginnt die Antwort spaeter als start_ms, wird das im Hinweis vermerkt.
    """
    cfg = cfg or Config()
    step = tf_ms(tf)
    start = int(start_ms)
    end = int(end_ms)
    frames: List[pd.DataFrame] = []
    pages = 0
    while start <= end and pages < _MAX_PAGES:
        if pages > 0 and cfg.net.rate_pause > 0:
            sleep(cfg.net.rate_pause)
        body = {"type": "candleSnapshot", "req": {"coin": coin, "interval": tf, "startTime": start, "endTime": end}}
        rows = request_json("POST", HYPERLIQUID_URL, json=body, session=session, net=cfg.net, sleep=sleep)
        pages += 1
        if not isinstance(rows, list):
            raise DataError(
                "Unerwartete Antwort von URL %s fuer %s: %s" % (HYPERLIQUID_URL, coin, str(rows)[:200])
            )
        if not rows:
            break
        part = _parse_hyperliquid(rows, coin)
        frames.append(part)
        last_open = int(_index_ms(part).max())
        nxt = last_open + step
        if nxt <= start:
            break
        start = nxt
    df = pd.concat(frames) if frames else _empty_df()
    notice = HYPERLIQUID_NOTICE
    if len(df):
        first = int(_index_ms(df).min())
        if first > int(start_ms) + step:
            notice += " Erste verfuegbare Kerze: %s UTC." % pd.Timestamp(first, unit="ms", tz="UTC").strftime(
                "%Y-%m-%d %H:%M"
            )
    df.attrs["notice"] = notice
    return df


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------
_CSV_ALIASES = {
    "t": "t", "time": "t", "timestamp": "t", "date": "t", "datetime": "t", "open_time": "t", "opentime": "t",
    "o": "o", "open": "o",
    "h": "h", "high": "h",
    "l": "l", "low": "l",
    "c": "c", "close": "c",
    "v": "v", "volume": "v", "vol": "v",
}


def _parse_time_column(col: pd.Series, path: Path) -> np.ndarray:
    """t-Spalte -> int64 ms. Erlaubt ms-/s-Epoch (auch us/ns) oder ISO-Datum (ohne Zone = UTC)."""
    num = pd.to_numeric(col, errors="coerce")
    if num.notna().all() and len(num):
        vals = num.to_numpy(dtype=np.float64)
        mag = float(np.nanmedian(np.abs(vals)))
        if mag >= 1e17:
            factor = 1e-6  # ns
        elif mag >= 1e14:
            factor = 1e-3  # us
        elif mag >= 1e11:
            factor = 1.0  # ms
        else:
            factor = 1000.0  # s
        return np.round(vals * factor).astype(np.int64)
    text = col.astype(str).str.strip()
    try:
        try:
            ts = pd.to_datetime(text, utc=True, format="mixed")
        except (TypeError, ValueError):  # pandas < 2.0 kennt format="mixed" nicht
            ts = pd.to_datetime(text, utc=True)
    except (ValueError, TypeError) as exc:
        raise DataError("CSV %s: Spalte t nicht lesbar (ms-/s-Epoch oder ISO-Datum erwartet): %s" % (path, exc))
    if ts.isna().any():
        raise DataError("CSV %s: Spalte t enthaelt ungueltige Zeitangaben" % path)
    return _dt_to_ms(pd.DatetimeIndex(ts))


def _read_csv_exact(p: Path) -> pd.DataFrame:
    """read_csv mit bitgenauem Float-Rueckweg (Cache muss deterministisch sein).

    Der C-Parser ist nur mit float_precision="round_trip" exakt. Neuere pandas
    markieren diese Option als veraltet (Warnung wird unterdrueckt); kennt pandas
    sie nicht mehr, wird auf engine="python" ausgewichen (Python-float, ebenfalls exakt).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            return pd.read_csv(p, encoding="utf-8-sig", float_precision="round_trip")
        except (TypeError, ValueError) as exc:
            if "float_precision" not in str(exc):
                raise
    return pd.read_csv(p, encoding="utf-8-sig", engine="python")


def load_csv(path) -> pd.DataFrame:
    """Liest eine CSV mit Spalten t,o,h,l,c (+ optional v), UTF-8.

    t: ms-Epoch, s-Epoch oder ISO-Datum. Lange Namen (open, high, ...) werden akzeptiert.
    Fehlende Datei, fehlende Spalten oder keine gueltigen Zeilen -> DataError.
    """
    p = Path(path)
    if not p.is_file():
        raise DataError("CSV-Datei nicht gefunden: %s" % p)
    try:
        raw = _read_csv_exact(p)
    except Exception as exc:  # leer, kaputt, falsche Kodierung
        raise DataError("CSV-Datei %s nicht lesbar: %s" % (p, exc))
    rename = {}
    for col in raw.columns:
        key = str(col).strip().lower()
        if key in _CSV_ALIASES and _CSV_ALIASES[key] not in rename.values():
            rename[col] = _CSV_ALIASES[key]
    raw = raw.rename(columns=rename)
    missing = [c for c in ("t", "o", "h", "l", "c") if c not in raw.columns]
    if missing:
        raise DataError(
            "CSV-Datei %s: Spalten fehlen: %s (erwartet t,o,h,l,c und optional v)" % (p, ",".join(missing))
        )
    if len(raw) == 0:
        raise DataError("CSV-Datei %s enthaelt keine Zeilen" % p)
    open_ms = _parse_time_column(raw["t"], p)
    v = raw["v"] if "v" in raw.columns else [np.nan] * len(raw)
    df = clean(_frame(open_ms, raw["o"], raw["h"], raw["l"], raw["c"], v))
    if len(df) == 0:
        raise DataError("CSV-Datei %s enthaelt keine gueltigen OHLC-Zeilen" % p)
    return df


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    """Speichert Bars-DataFrame atomar als CSV (t in ms, UTF-8)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df[COLUMNS].copy()
    out.insert(0, "t", _index_ms(df))
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as fh:
            out.to_csv(fh, index=False)
        os.replace(tmp, path)
    except OSError as exc:  # z. B. Datei unter Windows in Excel geoeffnet
        raise DataError(
            "Cache-Datei %s nicht schreibbar (%s: %s) - ist sie in einem anderen Programm geoeffnet?"
            % (path, type(exc).__name__, exc)
        ) from exc
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Synthetic
# ---------------------------------------------------------------------------
SYN_ANNUAL_VOL = 0.60       # annualisierte Volatilitaet des Rauschens
SYN_START_PRICE = 20000.0
SYN_END = "2026-01-01"       # ohne start: Serie endet fest hier (deterministisch, nie in der Zukunft)
SYN_REGIME_MIN = 30         # Mindestlaenge eines Drift-Regimes in Bars
SYN_REGIME_MEAN_EXTRA = 90  # mittlere Zusatzlaenge (geometrisch) -> Mittel ca. 120 Bars
SYN_DRIFT_FRAC = 0.30       # |Drift| je Bar = edge * 0.30 * sigma_bar (mal U(0.5, 1.5))
SYN_T_DF = 4                # Freiheitsgrade der Student-t-Innovationen (fette Raender)


def make_synthetic(
    tf: str,
    n_bars: int,
    seed: int,
    edge: Optional[float] = None,
    start=None,
) -> pd.DataFrame:
    """Synthetischer Markt, deterministisch per numpy Generator(seed).

    Rauschen: log-Returns r_t = mu_t + sigma * z_t, z_t Student-t (df=4, auf Varianz 1
    skaliert), sigma = 0.60 / sqrt(bars_per_year(tf)) (60 % Jahresvola).

    Eingepflanzter Trend-Edge (edge > 0): die Zeitachse ist in Drift-Regime zerlegt,
    Laenge = 30 + Geometrisch(Mittel 90) Bars (im Mittel ca. 120 Bars). Das Vorzeichen
    der Drift wechselt von Regime zu Regime (Startvorzeichen zufaellig), der Betrag ist
    |mu| = edge * 0.30 * sigma * U(0.5, 1.5) je Bar. Innerhalb eines Regimes sind die
    Returns also positiv autokorreliert (persistente Drift): Trendfolger (ema_cross,
    tsmom, donchian), die nach einigen Bars auf das Drift-Vorzeichen umschwenken,
    verdienen im Mittel |mu| je Bar abzueglich Verzoegerung und Kosten. Eine Bar-
    Permutation der Returns zerstoert die Regime -> der Edge verschwindet (Gate 2/4).
    Kalibrierung (gemessen, 4h, 8760 Bars, Kosten 6.5 bp je Seite, Sharpe p. a. auf
    Per-Bar-Returns): edge=0.25 schwach (Sharpe ca. 0..1.5, PF ca. 1.0..1.1);
    edge=0.5 deutlich (tsmom n=20..60 / EMA 10/30: Sharpe ca. 2..3.5, PF ca. 1.15..1.25);
    edge=1.0 sehr stark (Sharpe > 4, "verdaechtig perfekt" fuer Gate 1).
    edge=0 oder None -> reiner Zufall (i.i.d.). Die Zufallszahlen werden unabhaengig
    vom edge immer gleich gezogen: gleicher seed = gleiches Rauschen, edge addiert nur
    die Drift.

    Zeitachse: start=None -> die letzte Kerze oeffnet vor SYN_END (2026-01-01 UTC),
    so entstehen auch bei 1d und vielen Bars keine Zeitstempel in der Zukunft.

    OHLC: open = vorheriger close, high/low = max/min(open, close) mal exp(+-|N|*sigma/2),
    also high >= max(open, close), low <= min(open, close), alle > 0. volume lognormal.
    """
    n = int(n_bars)
    if n < 2:
        raise ValueError("synthetic: n_bars muss >= 2 sein")
    e = 0.0 if edge is None else float(edge)
    if not math.isfinite(e) or e < 0:
        raise ValueError("synthetic: edge muss >= 0 sein (z. B. 0.5)")
    rng = np.random.default_rng(int(seed))
    sigma = SYN_ANNUAL_VOL / math.sqrt(_config.bars_per_year(tf))

    # 1) Rauschen
    z = rng.standard_t(SYN_T_DF, size=n) / math.sqrt(SYN_T_DF / (SYN_T_DF - 2.0))
    # 2) Regime (immer ziehen, damit das Rauschen nicht vom edge abhaengt)
    n_reg = n // SYN_REGIME_MIN + 2
    lengths = SYN_REGIME_MIN + rng.geometric(1.0 / SYN_REGIME_MEAN_EXTRA, size=n_reg) - 1
    mags = rng.uniform(0.5, 1.5, size=n_reg)
    first_sign = 1.0 if rng.random() < 0.5 else -1.0
    # 3) Kerzen-Dochte und Volumen
    wick_hi = np.abs(rng.standard_normal(n)) * sigma * 0.5
    wick_lo = np.abs(rng.standard_normal(n)) * sigma * 0.5
    volume = np.exp(rng.normal(math.log(1000.0), 0.5, size=n))

    signs = first_sign * np.where(np.arange(n_reg) % 2 == 0, 1.0, -1.0)
    reg_mu = signs * mags * (e * SYN_DRIFT_FRAC * sigma)
    mu = np.repeat(reg_mu, lengths)[:n]

    r = mu + sigma * z
    log_close = math.log(SYN_START_PRICE) + np.cumsum(r)
    close = np.exp(log_close)
    open_ = np.empty(n)
    open_[0] = SYN_START_PRICE
    open_[1:] = close[:-1]
    high = np.maximum(open_, close) * np.exp(wick_hi)
    low = np.minimum(open_, close) * np.exp(-wick_lo)

    if start is None:
        start_ms = _to_ms(SYN_END) - n * tf_ms(tf)
    else:
        start_ms = _to_ms(start)
    open_ms = start_ms + np.arange(n, dtype=np.int64) * tf_ms(tf)
    df = _frame(open_ms, open_, high, low, close, volume)
    df.attrs["synthetic"] = {"seed": int(seed), "edge": e, "tf": tf, "n_bars": n}
    return df


# ---------------------------------------------------------------------------
# Cache + Hauptfunktion
# ---------------------------------------------------------------------------
def synthetic_seed_for(symbol: str, base_seed: int) -> int:
    """Seed je Symbol: Basis-Seed + stabiler CRC32-Offset des Symbols.

    So bekommt jedes Symbol eigene (aber reproduzierbare) Zufallsdaten.
    """
    return int(base_seed) + zlib.crc32(normalize_user_symbol(symbol).encode("utf-8")) % 1_000_000


def cache_path(cfg: Config, source: str, symbol: str, tf: str) -> Path:
    """data/<source>_<SYMBOL>_<tf>.csv (SYMBOL im HL-Stil, z. B. BTC, kPEPE)."""
    return cfg.paths.data / ("%s_%s_%s.csv" % (source, normalize_user_symbol(symbol), tf))


def _binance_symbol(sym: str, cfg: Config) -> str:
    """Binance-Symbol ueber die Registry (lazy), sonst Heuristik aus symbols.py."""
    found = None
    try:
        from . import registry  # lazy: Registry ist optional

        found = registry.binance_symbol_for(sym, cfg)
    except Exception:  # ImportError oder kaputte Registry -> Heuristik
        found = None
    return found or default_binance_symbol(sym)


def _make_fetcher(source: str, sym: str, cfg: Config, session, sleep):
    """Liefert (fetch(start_ms, end_ms) -> df, Beschreibung mit URL)."""
    tf = cfg.data.tf
    if source == "binance_perp":
        bsym = _binance_symbol(sym, cfg)
        return (
            lambda a, b: fetch_binance_perp(bsym, tf, a, b, session=session, cfg=cfg, sleep=sleep),
            "%s, URL %s" % (bsym, BINANCE_PERP_URL),
        )
    if source == "binance_spot":
        # Registry kennt nur Perps; Spot heisst z. B. PEPEUSDT statt 1000PEPEUSDT
        bsym = default_binance_spot_symbol(sym)
        return (
            lambda a, b: fetch_binance_spot(bsym, tf, a, b, session=session, cfg=cfg, sleep=sleep),
            "%s, URL %s" % (bsym, " / ".join(BINANCE_SPOT_URLS)),
        )
    if source == "hyperliquid":
        return (
            lambda a, b: fetch_hyperliquid(sym, tf, a, b, session=session, cfg=cfg, sleep=sleep),
            "%s, URL %s" % (sym, HYPERLIQUID_URL),
        )
    raise ValueError("unbekannte Quelle '%s'" % source)


def load_bars(
    symbol: str,
    cfg: Optional[Config] = None,
    *,
    session=None,
    now_ms: Optional[int] = None,
    sleep: Callable[[float], None] = time.sleep,
) -> Bars:
    """Laedt Bars fuer ein Symbol gemaess cfg.data (Quelle, Timeframe, Cache).

    Netzquellen: Cache frisch (< cache_hours laut mtime) und kein refresh -> 'hit';
    abgelaufen -> ab letzter Kerze nachladen und mergen -> 'incremental';
    kein Cache oder refresh -> ab history_start -> 'full'. Cache enthaelt nur
    abgeschlossene Kerzen. synthetic -> 'generated' (auch als CSV in data/),
    csv -> 'file'. Leeres Ergebnis -> DataError mit Symbol und Quelle.
    """
    cfg = cfg or Config()
    cfg.paths.ensure_dirs()
    source = cfg.data.source
    tf = cfg.data.tf
    _config.tf_hours(tf)
    sym = normalize_user_symbol(symbol)
    now = _now_ms() if now_ms is None else int(now_ms)
    where = "%s (Quelle %s, tf %s)" % (sym, source, tf)

    if source == "synthetic":
        seed = synthetic_seed_for(sym, cfg.data.synthetic_seed)
        df = clean(make_synthetic(tf, cfg.data.synthetic_bars, seed, cfg.data.synthetic_edge))
        if len(df) == 0:
            raise DataError("Keine Daten fuer %s" % where)
        path = cache_path(cfg, source, sym, tf)
        _write_csv(df, path)
        edge = cfg.data.synthetic_edge
        notice = "Synthetische Daten (seed %d = Basis %d + Symbol-Offset, edge %s) - kein echter Markt." % (
            seed,
            cfg.data.synthetic_seed,
            "keiner" if not edge else "%g" % edge,
        )
        return Bars(df, sym, tf, source, {"cache": "generated", "path": path, "notice": notice})

    if source == "csv":
        if cfg.data.csv_path is None:
            raise DataError("Quelle csv ohne Datei: --csv PFAD angeben")
        path = Path(cfg.data.csv_path)
        df = drop_unfinished(load_csv(path), tf, now, margin_ms=int(cfg.data.unfinished_margin_s * 1000))
        if len(df) == 0:
            raise DataError("Keine Daten fuer %s aus Datei %s" % (where, path))
        return Bars(df, sym, tf, source, {"cache": "file", "path": path, "notice": None})

    if source not in ("binance_perp", "binance_spot", "hyperliquid"):
        raise DataError("unbekannte Quelle '%s' fuer %s" % (source, sym))

    session = session or default_session()  # eine Session je load_bars (Connection-Reuse)
    fetch, desc = _make_fetcher(source, sym, cfg, session, sleep)
    where_url = "%s [%s]" % (where, desc)
    path = cache_path(cfg, source, sym, tf)
    notices: List[str] = []
    cached: Optional[pd.DataFrame] = None
    if path.is_file() and not cfg.data.refresh:
        try:
            cached = load_csv(path)
        except DataError as exc:
            notices.append("Cache unlesbar, lade neu (%s)." % exc)
            cached = None

    status = "full"
    try:
        if cached is not None and len(cached):
            age_h = (time.time() - path.stat().st_mtime) / 3600.0
            if age_h < float(cfg.data.cache_hours):
                status = "hit"
                df = cached
            else:
                status = "incremental"
                # ab der LETZTEN Cache-Kerze nachladen: sie wird neu geholt und per
                # clean(keep="last") ueberschrieben (falls sie doch ein Zwischenstand war)
                last_open = int(_index_ms(cached).max())
                new = fetch(last_open, now)
                if new.attrs.get("notice"):
                    notices.append(new.attrs["notice"])
                if len(new) and int(_index_ms(new).min()) > last_open + tf_ms(tf):
                    # Luecke zwischen Cache und neuen Daten (z. B. Hyperliquid haelt nur
                    # ~5000 Kerzen vor) -> nie mit Luecke speichern, komplett neu laden
                    notices.append(
                        "Luecke zwischen Cache (letzte Kerze %s) und neuen Daten - Cache verworfen, voll neu geladen."
                        % pd.Timestamp(last_open, unit="ms", tz="UTC").strftime("%Y-%m-%d %H:%M")
                    )
                    status = "full"
                    new = fetch(_to_ms(cfg.data.history_start), now)
                    if new.attrs.get("notice"):
                        notices.append(new.attrs["notice"])
                    df = new
                else:
                    df = pd.concat([cached, new]) if len(new) else cached
        else:
            new = fetch(_to_ms(cfg.data.history_start), now)
            if new.attrs.get("notice"):
                notices.append(new.attrs["notice"])
            df = new
    except DataError as exc:
        raise DataError("%s: %s" % (where, exc)) from exc

    df = drop_unfinished(clean(df), tf, now, margin_ms=int(cfg.data.unfinished_margin_s * 1000))
    if len(df) == 0:
        raise DataError("Keine Daten fuer %s - leere Antwort, nichts gespeichert" % where_url)
    if status != "hit":
        _write_csv(df, path)
    if source == "hyperliquid" and not notices:
        notices.append(HYPERLIQUID_NOTICE)
    notice = " ".join(dict.fromkeys(notices)) or None
    return Bars(df, sym, tf, source, {"cache": status, "path": path, "notice": notice})
