"""Zentrale Einstellungen als Dataclasses (SPEC §0: alles per CLI ueberschreibbar).

Spaetere Phasen ergaenzen eigene Dataclasses (Engine, Gates, Paper, Risiko).
"""
from __future__ import annotations

import math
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
    unfinished_margin_s: float = 60.0  # Kerze gilt erst open+tf+Marge als fertig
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
    # SPEC §2: vor jedem Backtest/Research auf Netzquellen pruefen, ob der Ticker in der
    # Registry steht (sonst Symbol ueberspringen). Nur fuer Experimente abschaltbar.
    check: bool = True


OBJECTIVES = ("pf", "sharpe")
MAX_LAB_MONTHS = 1200  # 100 Jahre - alles darueber ist ein Tippfehler


@dataclass
class EngineConfig:
    """SPEC §3: Kosten, Funding, Metriken (deterministische Engine)."""
    fee_bp: float = 4.5            # Fee je Seite in Basispunkten auf den Umsatz |delta position|
    slippage_bp: float = 2.0       # Slippage je Seite in Basispunkten
    funding_bp_8h: float = 1.0     # Funding je 8 h in bp; Long zahlt, Short erhaelt
    pf_cap: float = 20.0           # Profit Factor wird hier gedeckelt
    objective: str = "pf"          # Optimierungsziel: pf (Standard) oder sharpe

    @property
    def cost_per_side(self) -> float:
        """Fee + Slippage je Seite als Anteil (4.5 bp + 2 bp = 0.00065)."""
        return (self.fee_bp + self.slippage_bp) / 1e4

    def funding_per_bar(self, tf: str) -> float:
        """Funding-Drift je Bar als Anteil, skaliert mit der Bar-Laenge (tf_hours / 8)."""
        return self.funding_bp_8h / 1e4 * tf_hours(tf) / 8.0


@dataclass
class LabConfig:
    """SPEC §3 Lab-Backtest (Befehl backtest)."""
    strategy: str = "hold"         # hold (Platzhalter, immer long) oder ein Template aus strategies/
    capital: float = 1000.0
    leverage: float = 2.0
    size_frac: float = 0.95        # Positionsgroesse = Anteil des freien Kapitals (vor Hebel)
    months: int = 12               # Fenster: letzte N Monate


@dataclass
class SweepConfig:
    """SPEC §5: Parameter-Sweep, Plateau-Mitte statt Spitze."""
    min_frac_pf_gt_1: float = 0.5    # >= 50 % der Gitterzellen mit PF > 1
    min_plateau_ratio: float = 0.6   # (geglaettet - Basis) / (Spitze - Basis) >= 0.6


@dataclass
class GateConfig:
    """SPEC §6: Schwellen der 4 Gates."""
    wf_min_days: int = 365          # Walk-forward-Bereich mindestens 1 Jahr, sonst insufficient_data
    g1_min_pf: float = 1.15
    g1_min_sharpe: float = 0.8
    g1_min_trades: int = 30
    g1_max_pf: float = 3.0          # darueber: Verdacht auf Leak / auswendig gelerntes Rauschen
    g1_max_sharpe: float = 4.0
    g2_alpha: float = 0.01          # Gate 2 bestanden bei p < 1 %
    seed: int = 12345               # Basis-Seed der Permutationen (Seed_i = seed + i)
    chunk_size: int = 50            # feste Blockgroesse fuer Fortschritt/fruehen Abbruch (unabhaengig von --workers)
    # Gate 3 (Walk-forward)
    wf_step_days: int = 30          # OOS-Schritt je Fold (Tage)
    wf_last_fold_min_frac: float = 1.0 / 3.0  # letzte Fold nur, wenn >= 1/3 Schrittlaenge
    g3_min_pf: float = 1.10
    g3_min_sharpe: float = 0.5
    g3_min_profitable_folds: float = 0.5   # Anteil Folds mit Return > 0
    # Gate 4 (Walk-forward-Permutation)
    g4_alpha_short: float = 0.05    # OOS < g4_long_oos_days
    g4_alpha_long: float = 0.01     # OOS >= g4_long_oos_days
    g4_long_oos_days: int = 730     # 2 Jahre
    seed4: int = 54321              # Basis-Seed der Gate-4-Permutationen (Seed_i = seed4 + i)


@dataclass
class ResearchConfig:
    """Befehl research: welche Templates (leer = alle registrierten)."""
    templates: List[str] = field(default_factory=list)


@dataclass
class PaperConfig:
    """SPEC §9: Paper-Engine, Risiko-Regeln (vor Aktivierung festgelegt), Drift-Kill."""
    capital: float = 10000.0          # gemeinsames Paper-Kapital aller Strategien
    risk_frac_capital: float = 0.10   # Anteil Kapital je Trade (10 %)
    max_risk_per_trade: float = 0.01  # max. Risiko je Trade (1 % des Kapitals) ...
    worst_case_move: float = 0.05     # ... bei angenommener 5 %-Worst-Case-Bewegung -> min(beides)
    max_daily_loss: float = 0.03      # 3 %: Positionen schliessen, bis zum naechsten UTC-Tag flat
    max_open_positions: int = 5       # ueber alle Strategien
    reopt_days: int = 30              # Parameter alle 30 Tage neu optimieren
    reopt_lookback_days: int = 1460   # Plateau-Mitte auf den letzten 4 Jahren
    reopt_min_days: int = 365         # weniger Historie -> alte Parameter behalten (mit Hinweis)
    drift_z_kill: float = -3.0        # Drift-Kill bei z < -3
    drift_dd_factor: float = 1.5      # ... oder Paper-Drawdown > 1.5 x WF-Max-DD
    drift_min_bars: int = 20          # z erst ab so vielen Paper-Bars auswerten


@dataclass
class PromoConfig:
    """SPEC §9: Promotion-Pfad lab -> paper -> match -> live_small -> full (+ retired)."""
    paper_min_days: int = 14          # paper -> match fruehestens nach 14 Tagen Paper ...
    paper_min_trades: int = 1         # ... mit geloggten Trades
    match_min_drift_z: float = -2.0   # ... und Drift-z >= -2 (konsistent mit Walk-forward)
    live_small_min_days: int = 28     # live_small -> full erst nach Wochen sauberer Ergebnisse
    recheck_days: int = 7             # woechentlicher Re-Check (Gate 3 + 4)


@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    net: NetConfig = field(default_factory=NetConfig)
    data: DataConfig = field(default_factory=DataConfig)
    registry: RegistryConfig = field(default_factory=RegistryConfig)
    engine: EngineConfig = field(default_factory=EngineConfig)
    lab: LabConfig = field(default_factory=LabConfig)
    sweep: SweepConfig = field(default_factory=SweepConfig)
    gates: GateConfig = field(default_factory=GateConfig)
    research: ResearchConfig = field(default_factory=ResearchConfig)
    paper: PaperConfig = field(default_factory=PaperConfig)
    promo: PromoConfig = field(default_factory=PromoConfig)
    # Lauf-Einstellungen (Flags laut SPEC §10)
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
        if self.engine.objective not in OBJECTIVES:
            raise ValueError("Optimierungsziel muss pf oder sharpe sein, nicht '%s'" % self.engine.objective)
        # nie mit erfundenen Zahlen rechnen: NaN/inf werden sofort abgelehnt (SPEC §0)
        for sect, names in (("engine", ("fee_bp", "slippage_bp", "funding_bp_8h", "pf_cap")),
                            ("lab", ("capital", "leverage", "size_frac"))):
            for name in names:
                val = getattr(getattr(self, sect), name)
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                    raise ValueError("%s.%s muss eine endliche Zahl sein, nicht %r" % (sect, name, val))
        for name in ("fee_bp", "slippage_bp", "funding_bp_8h"):
            if getattr(self.engine, name) < 0:
                raise ValueError("engine.%s darf nicht negativ sein" % name)
        if self.engine.pf_cap <= 0:
            raise ValueError("engine.pf_cap muss > 0 sein")
        if self.lab.capital <= 0:
            raise ValueError("--capital muss > 0 sein")
        if self.lab.leverage <= 0:
            raise ValueError("--leverage muss > 0 sein")
        if not 0 < self.lab.size_frac <= 1:
            raise ValueError("--size muss in (0, 1] liegen")
        for name in ("min_frac_pf_gt_1", "min_plateau_ratio"):
            val = getattr(self.sweep, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not 0.0 <= val <= 1.0:
                raise ValueError("sweep.%s muss in [0, 1] liegen, nicht %r" % (name, val))
        g = self.gates
        for name in ("g1_min_pf", "g1_min_sharpe", "g1_max_pf", "g1_max_sharpe", "g2_alpha"):
            val = getattr(g, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError("gates.%s muss eine endliche Zahl sein, nicht %r" % (name, val))
        if not 0.0 < g.g2_alpha < 1.0:
            raise ValueError("gates.g2_alpha muss in (0, 1) liegen")
        if g.g1_max_pf < g.g1_min_pf or g.g1_max_sharpe < g.g1_min_sharpe:
            raise ValueError("gates: Obergrenzen muessen >= Untergrenzen sein")
        for name in ("seed", "seed4"):
            val = getattr(g, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError("gates.%s muss eine ganze Zahl >= 0 sein, nicht %r" % (name, val))
        for name in ("g3_min_pf", "g3_min_sharpe", "g3_min_profitable_folds", "wf_last_fold_min_frac",
                     "g4_alpha_short", "g4_alpha_long"):
            val = getattr(g, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError("gates.%s muss eine endliche Zahl sein, nicht %r" % (name, val))
        for name in ("g4_alpha_short", "g4_alpha_long"):
            if not 0.0 < getattr(g, name) < 1.0:
                raise ValueError("gates.%s muss in (0, 1) liegen" % name)
        if not 0.0 <= g.g3_min_profitable_folds <= 1.0 or not 0.0 < g.wf_last_fold_min_frac <= 1.0:
            raise ValueError("gates.g3_min_profitable_folds in [0,1], gates.wf_last_fold_min_frac in (0,1]")
        for name in ("wf_step_days", "g4_long_oos_days"):
            if int(getattr(g, name)) < 1:
                raise ValueError("gates.%s muss >= 1 sein" % name)
        for name in ("wf_min_days", "g1_min_trades", "chunk_size"):
            if int(getattr(g, name)) < 1:
                raise ValueError("gates.%s muss >= 1 sein" % name)
        if self.train_days < 1:
            raise ValueError("--train-days muss >= 1 sein")
        if self.perm2 < 1 or self.perm4 < 1:
            raise ValueError("--perm2/--perm4 muessen >= 1 sein")
        pc = self.paper
        for name in ("capital", "risk_frac_capital", "max_risk_per_trade", "worst_case_move",
                     "max_daily_loss", "drift_z_kill", "drift_dd_factor"):
            val = getattr(pc, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError("paper.%s muss eine endliche Zahl sein, nicht %r" % (name, val))
        if pc.capital <= 0:
            raise ValueError("paper.capital muss > 0 sein")
        for name in ("risk_frac_capital", "max_risk_per_trade", "worst_case_move", "max_daily_loss"):
            if not 0.0 < getattr(pc, name) <= 1.0:
                raise ValueError("paper.%s muss in (0, 1] liegen" % name)
        if pc.drift_z_kill >= 0 or pc.drift_dd_factor < 1.0:
            raise ValueError("paper.drift_z_kill muss < 0 und paper.drift_dd_factor >= 1 sein")
        for name in ("max_open_positions", "reopt_days", "reopt_lookback_days", "reopt_min_days", "drift_min_bars"):
            val = getattr(pc, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError("paper.%s muss eine ganze Zahl >= 1 sein" % name)
        pr = self.promo
        for name in ("paper_min_days", "paper_min_trades", "live_small_min_days", "recheck_days"):
            val = getattr(pr, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError("promo.%s muss eine ganze Zahl >= 0 sein" % name)
        if isinstance(pr.match_min_drift_z, bool) or not isinstance(pr.match_min_drift_z, (int, float)) \
                or not math.isfinite(pr.match_min_drift_z):
            raise ValueError("promo.match_min_drift_z muss eine endliche Zahl sein")
        if not 1 <= self.lab.months <= MAX_LAB_MONTHS:
            raise ValueError("--months muss zwischen 1 und %d liegen" % MAX_LAB_MONTHS)
        return self


def _coerce(old, raw: str, key: str):
    """Wandelt den Text aus --set in den Typ des bisherigen Werts um."""
    if isinstance(old, bool):
        low = raw.strip().lower()
        if low in ("1", "true", "ja", "yes", "on"):
            return True
        if low in ("0", "false", "nein", "no", "off"):
            return False
        raise ValueError("--set %s: Wahrheitswert erwartet (true/false), nicht '%s'" % (key, raw))
    if isinstance(old, int):
        return int(raw)
    if isinstance(old, float):
        return float(raw)
    if isinstance(old, Path):
        return Path(raw)
    if isinstance(old, list):
        return [x.strip() for x in raw.split(",") if x.strip()]
    if isinstance(old, dict):
        out = {}
        for part in raw.split(","):
            if part.strip():
                if ":" not in part:
                    raise ValueError("--set %s: Format NAME:WERT,NAME:WERT erwartet" % key)
                k, v = part.split(":", 1)
                out[k.strip()] = v.strip()
        return out
    if old is None and key.endswith("synthetic_edge"):
        return float(raw)
    if old is None and key.endswith("csv_path"):
        return Path(raw)
    return raw


def apply_overrides(cfg: "Config", items) -> "Config":
    """--set FELD=WERT (z. B. data.cache_hours=6, net.retries=2, workers=3)."""
    for item in items or []:
        if "=" not in item:
            raise ValueError("--set erwartet FELD=WERT, nicht '%s'" % item)
        key, raw = item.split("=", 1)
        key = key.strip()
        parts = key.split(".")
        obj = cfg
        for name in parts[:-1]:
            if not hasattr(obj, name) or not hasattr(getattr(obj, name), "__dataclass_fields__"):
                raise ValueError("--set: unbekannter Bereich '%s' in '%s'" % (name, key))
            obj = getattr(obj, name)
        last = parts[-1]
        if last not in getattr(obj, "__dataclass_fields__", {}):
            raise ValueError("--set: unbekanntes Feld '%s'" % key)
        try:
            setattr(obj, last, _coerce(getattr(obj, last), raw, key))
        except (TypeError, ValueError) as exc:
            raise ValueError("--set %s: ungueltiger Wert '%s' (%s)" % (key, raw, exc))
    return cfg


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
    # Phase 2: Lab-Backtest und Optimierungsziel
    if g("strategy") is not None:
        # research/nightly/recheck: Template-Auswahl (Komma-Liste erlaubt); backtest: Lab-Strategie
        if g("command") in ("research", "nightly", "recheck"):
            cfg.research.templates = [x.strip() for x in str(g("strategy")).split(",") if x.strip()]
        else:
            cfg.lab.strategy = str(g("strategy"))
    if g("capital") is not None:
        cfg.lab.capital = float(g("capital"))
    if g("leverage") is not None:
        cfg.lab.leverage = float(g("leverage"))
    if g("size") is not None:
        cfg.lab.size_frac = float(g("size"))
    if g("months") is not None:
        cfg.lab.months = int(g("months"))
    if g("objective") is not None:
        cfg.engine.objective = str(g("objective"))
    apply_overrides(cfg, g("set"))
    return cfg.validate()


SPEC_ALPHA_G2 = 0.01
SPEC_PERM2 = 1000
SPEC_PERM4 = 200
SPEC_ALPHA_G4 = (0.05, 0.01)  # OOS < 2 Jahre / >= 2 Jahre


def spec_warnings(cfg: "Config") -> List[str]:
    """Hinweise, wenn Gate 2 lockerer als SPEC §6 eingestellt ist (§13: Permutationstest nicht aushebeln)."""
    out: List[str] = []
    alpha = float(cfg.gates.g2_alpha)
    if alpha > SPEC_ALPHA_G2:
        out.append("g2_alpha %g > %g (SPEC verlangt p < 1 %%)" % (alpha, SPEC_ALPHA_G2))
    if int(cfg.perm2) < SPEC_PERM2:
        out.append("nur %d Permutationen (SPEC: %d)" % (int(cfg.perm2), SPEC_PERM2))
    return out


def spec_warnings_g4(cfg: "Config") -> List[str]:
    """Wie spec_warnings, fuer Gate 4 (>= 200 Permutationen, alpha 5 % / 1 %)."""
    out: List[str] = []
    g = cfg.gates
    if float(g.g4_alpha_short) > SPEC_ALPHA_G4[0] or float(g.g4_alpha_long) > SPEC_ALPHA_G4[1]:
        out.append("Gate-4-alpha %g / %g lockerer als SPEC (%g / %g)" % (
            g.g4_alpha_short, g.g4_alpha_long, SPEC_ALPHA_G4[0], SPEC_ALPHA_G4[1]))
    if int(cfg.perm4) < SPEC_PERM4:
        out.append("nur %d Gate-4-Permutationen (SPEC: >= %d)" % (int(cfg.perm4), SPEC_PERM4))
    d = GateConfig()
    if int(g.g4_long_oos_days) > d.g4_long_oos_days:
        out.append("g4_long_oos_days %d > %d (alpha 1 %% greift spaeter als in der SPEC)"
                   % (int(g.g4_long_oos_days), d.g4_long_oos_days))
    for name, label in (("g3_min_pf", "WF-PF"), ("g3_min_sharpe", "WF-Sharpe"),
                        ("g3_min_profitable_folds", "Anteil profitabler Folds")):
        if float(getattr(g, name)) < float(getattr(d, name)):
            out.append("Gate-3-Schwelle %s %g < SPEC %g" % (label, float(getattr(g, name)), float(getattr(d, name))))
    if int(cfg.train_days) != 1460:
        out.append("train_days %d statt 1460 (SPEC: 4 Jahre)" % int(cfg.train_days))
    if int(g.wf_step_days) != d.wf_step_days:
        out.append("wf_step_days %d statt %d" % (int(g.wf_step_days), d.wf_step_days))
    return out
