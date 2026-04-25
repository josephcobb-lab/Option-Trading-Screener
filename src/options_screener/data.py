from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, List

import pandas as pd
import yfinance as yf


@dataclass
class OptionChainBundle:
    symbol: str
    spot: float
    expiration: datetime
    calls: pd.DataFrame
    puts: pd.DataFrame


def get_spot_price(symbol: str) -> float:
    ticker = yf.Ticker(symbol)
    hist = ticker.history(period="5d", interval="1d")
    if hist.empty:
        raise ValueError(f"No price history for {symbol}")
    return float(hist["Close"].dropna().iloc[-1])


def list_expirations(symbol: str) -> List[datetime]:
    ticker = yf.Ticker(symbol)
    exps = ticker.options
    out: List[datetime] = []
    for exp in exps:
        dt = datetime.strptime(exp, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        out.append(dt)
    return out


def fetch_option_chains(symbol: str, expirations: Iterable[datetime]) -> list[OptionChainBundle]:
    ticker = yf.Ticker(symbol)
    spot = get_spot_price(symbol)
    bundles: list[OptionChainBundle] = []

    for exp in expirations:
        exp_str = exp.strftime("%Y-%m-%d")
        chain = ticker.option_chain(exp_str)

        calls = chain.calls.copy()
        puts = chain.puts.copy()
        calls["expiration"] = exp
        puts["expiration"] = exp

        bundles.append(
            OptionChainBundle(
                symbol=symbol,
                spot=spot,
                expiration=exp,
                calls=calls,
                puts=puts,
            )
        )

    return bundles
