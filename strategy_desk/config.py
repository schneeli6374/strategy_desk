"""Zentrale Einstellungen als Dataclasses (SPEC §0: alles per CLI ueberschreibbar).

Spaetere Phasen ergaenzen eigene Dataclasses (Engine, Gates, Paper, Risiko).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# SPEC §2: erlaubte Timeframes -> Stunden je Bar
TIMEFRAMES: Dict[str, float] = {
    "15m": 0.25,
    "30m": 0.5,
    "1h": 1.0,
    "2h": 2.0,
    "4h": 4.0,
    "8h": 8.0,
    "12h": 12.0,
    "1d": 24.0,
}
DEFAULT_TF = "4h"
SOURCES = ("binance_perp", "binance_spot", "hyperliquid", "csv", "synthetic")


def tf_hours(tf: str) -> float:
    """Stunden je Bar; unbekannter Timeframe -> ValueError."""
    if tf not in TIMEFRAMES:
        raise ValueError(
            "unbekannter Timeframe '%s' (erlaubt: %s)" % (tf, ", ".join(TIMEFRAMES))
        )
    return TIMEFRAMES[tf]


def tf_ms(tf: str) -> int:
    """Bar-Laenge in Millisekunden."""
    return int(round(tf_hours(tf) * 3600 * 1000))


def bars_per_year(tf: str) -> float:
    """SPEC §2: Bars pro Jahr = 365*24/Stunden (Krypto handelt 24/7)."""
    return 365.0 * 24.0 / tf_hours(tf)


def project_root() -> Path:
    """Projektordner = Ordner, der das Paket strategy_desk/ enthaelt."""
    return Path(__file__).resolve().parent.parent


@dataclass
class PathsConfig:
    root: Path = field(default_factory=project_root)

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def state(self) -> Path:
        return self.root / "state"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    def ensure_dirs(self) -> None:
        for p in (self.data, self.results, self.state, self.logs):
            p.mkdir(parents=True, exist_ok=True)


@dataclass
class NetConfig:
    timeout: float = 20.0          # Sekunden je Request
    retries: int = 4               # Wiederholungen bei 429/418/5xx/Verbindungsfehler
    retry_pause: float = 2.0       # Basis-Pause (exponentiell), Sekunden
    rate_pause: float = 0.25       # Pause zwischen paginierten Requests, Sekunden


@dataclass
class DataConfig:
    source: str = "binance_perp"
    tf: str = DEFAULT_TF
    symbols: List[str] = field(default_factory=lambda: ["BTC"])
    cache_hours: float = 12.0      # SPEC §2: Cache 12 h gueltig
    refresh: bool = False          # --refresh erzwingt Neuladen
    history_start: str = "2019-01-01"  # fruehester Abrufzeitpunkt (UTC)
    csv_path: Optional[Path] = None    # Quelle csv: Datei mit Spalten t,o,h,l,c
    synthetic_edge: Optional[float] = None  # --synthetic EDGE (None = reiner Zufall)
    synthetic_seed: int = 42
    synthetic_bars: int = 12000    # 12000 x 4h ~ 5,5 Jahre
    binance_perp_limit: int = 1500
    binance_spot_limit: int = 1000
    hyperliquid_max_bars: int = 5000


@dataclass
class RegistryConfig:
    filename: str = "registry.json"     # liegt in state/
    # manuelle Zuordnung HL-Name -> Binance-Symbol (hat Vorrang vor der Heuristik)
    overrides: Dict[str, str] = field(default_factory=dict)


@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    net: NetConfig = field(default_factory=NetConfig)
    data: DataConfig = field(default_factory=DataConfig)
    registry: RegistryConfig = field(default_factory=RegistryConfig)
    # Platzhalter fuer spaetere Phasen (Flags laut SPEC §10 schon vorhanden)
    workers: int = 1
    train_days: int = 1460
    perm2: int = 1000
    perm4: int = 200

    def validate(self) -> "Config":
        if self.data.source not in SOURCES:
            raise ValueError(
                "unbekannte Quelle '%s' (erlaubt: %s)" % (self.data.source, ", ".join(SOURCES))
            )
        tf_hours(self.data.tf)
        if self.workers < 1:
            raise ValueError("--workers muss >= 1 sein")
        return self


def config_from_args(args) -> Config:
    """Baut eine Config und ueberschreibt Felder mit gesetzten CLI-Flags (None = nicht gesetzt)."""
    cfg = Config()
    g = lambda name: getattr(args, name, None)  # noqa: E731
    if g("root") is not None:
        cfg.paths.root = Path(g("root")).resolve()
    if g("symbols"):
        cfg.data.symbols = list(g("symbols"))
    if g("tf") is not None:
        cfg.data.tf = g("tf")
    if g("source") is not None:
        cfg.data.source = g("source")
    if g("synthetic") is not None:
        cfg.data.synthetic_edge = float(g("synthetic"))
        if g("source") is None:
            cfg.data.source = "synthetic"
    if g("seed") is not None:
        cfg.data.synthetic_seed = int(g("seed"))
    if g("csv") is not None:
        cfg.data.csv_path = Path(g("csv"))
        if g("source") is None:
            cfg.data.source = "csv"
    if g("refresh"):
        cfg.data.refresh = True
    for name in ("workers", "train_days", "perm2", "perm4"):
        if g(name) is not None:
            setattr(cfg, name, int(g(name)))
    return cfg.validate()
