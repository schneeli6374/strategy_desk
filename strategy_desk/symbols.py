"""Ticker-Namen zwischen Hyperliquid (HL) und Binance (SPEC §2, Mapping z. B. kPEPE -> 1000PEPEUSDT)."""
from __future__ import annotations

from typing import List


def normalize_user_symbol(sym: str) -> str:
    """Nutzereingabe ('btc', 'BTCUSDT', 'kPEPE') -> HL-Stil-Basisname ('BTC', 'kPEPE').

    Ein fuehrendes kleines 'k' (HL-Kilo-Ticker) bleibt erhalten, sonst Grossbuchstaben.
    """
    s = sym.strip()
    if s.upper().endswith("USDT") and len(s) > 4:
        s = s[:-4]
    if len(s) > 1 and s[0] == "k" and s[1:].isupper():
        return s
    s = s.upper()
    if s.startswith("1000") and len(s) > 4 and not s[4:].isdigit():
        # 1000PEPE (Binance) -> kPEPE (HL)
        return "k" + s[4:]
    return s


def binance_candidates(hl_name: str) -> List[str]:
    """Moegliche Binance-USDT-Perp-Symbole fuer einen HL-Namen, wahrscheinlichste zuerst."""
    name = normalize_user_symbol(hl_name)
    if len(name) > 1 and name[0] == "k" and name[1:].isupper():
        base = name[1:]
        return ["1000" + base + "USDT", base + "USDT", "1000000" + base + "USDT"]
    return [name + "USDT", "1000" + name + "USDT", "1000000" + name + "USDT"]


def default_binance_symbol(sym: str) -> str:
    """Bestes Binance-Symbol ohne Registry (erste Kandidatin)."""
    return binance_candidates(sym)[0]


def default_binance_spot_symbol(sym: str) -> str:
    """Binance-Spot-Symbol: Spot hat keine 1000er-Kontrakte (kPEPE -> PEPEUSDT)."""
    name = normalize_user_symbol(sym)
    if len(name) > 1 and name[0] == "k" and name[1:].isupper():
        name = name[1:]
    return name + "USDT"
