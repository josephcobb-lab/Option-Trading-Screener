from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import yfinance as yf


@dataclass
class TechnicalSignals:
    symbol: str
    rsi: float = 50.0
    macd_hist: float = 0.0
    macd_bullish: bool = False
    ema_13: float = 0.0
    ema_50: float = 0.0
    sma_20: float = 0.0
    bb_upper: float = 0.0
    bb_lower: float = 0.0
    bb_width_pct: float = 10.0
    adx: float = 25.0
    volume_ratio: float = 1.0
    realized_vol_30: float = 20.0
    above_50ema: bool = True
    rsi_zone: Literal["overbought", "oversold", "neutral"] = "neutral"
    trend: Literal["bullish", "bearish", "neutral"] = "neutral"
    chop: bool = False
    error: str = ""


def _rsi(close: pd.Series, n: int = 14) -> float:
    delta = close.diff().dropna()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_g = gain.ewm(com=n - 1, min_periods=n).mean().iloc[-1]
    avg_l = loss.ewm(com=n - 1, min_periods=n).mean().iloc[-1]
    if avg_l == 0.0:
        return 100.0
    return float(100.0 - 100.0 / (1.0 + avg_g / avg_l))


def _macd(close: pd.Series) -> tuple[float, float, float]:
    e12 = close.ewm(span=12, adjust=False).mean()
    e26 = close.ewm(span=26, adjust=False).mean()
    line = e12 - e26
    signal = line.ewm(span=9, adjust=False).mean()
    hist = line - signal
    return float(line.iloc[-1]), float(signal.iloc[-1]), float(hist.iloc[-1])


def _adx(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> float:
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)

    up = high.diff()
    dn = -low.diff()
    dm_p = up.where((up > dn) & (up > 0), 0.0)
    dm_m = dn.where((dn > up) & (dn > 0), 0.0)

    atr = tr.ewm(com=n - 1, min_periods=n).mean()
    safe_atr = atr.replace(0.0, np.nan)
    di_p = 100.0 * dm_p.ewm(com=n - 1, min_periods=n).mean() / safe_atr
    di_m = 100.0 * dm_m.ewm(com=n - 1, min_periods=n).mean() / safe_atr
    denom = (di_p + di_m).replace(0.0, np.nan)
    dx = 100.0 * (di_p - di_m).abs() / denom
    adx_s = dx.ewm(com=n - 1, min_periods=n).mean()
    val = float(adx_s.iloc[-1])
    return val if math.isfinite(val) else 25.0


def get_technical_signals(symbol: str) -> TechnicalSignals:
    sig = TechnicalSignals(symbol=symbol)
    try:
        hist = yf.Ticker(symbol).history(period="4mo", interval="1d")
        if len(hist) < 50:
            sig.error = "insufficient history"
            return sig

        close = hist["Close"]
        high = hist["High"]
        low = hist["Low"]
        vol = hist["Volume"]
        spot = float(close.iloc[-1])

        sig.ema_13 = float(close.ewm(span=13, adjust=False).mean().iloc[-1])
        sig.ema_50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
        sig.sma_20 = float(close.rolling(20).mean().iloc[-1])

        std20 = float(close.rolling(20).std().iloc[-1])
        sig.bb_upper = sig.sma_20 + 2.0 * std20
        sig.bb_lower = sig.sma_20 - 2.0 * std20
        sig.bb_width_pct = (sig.bb_upper - sig.bb_lower) / sig.sma_20 * 100.0 if sig.sma_20 > 0 else 0.0

        sig.rsi = _rsi(close)
        _, _, sig.macd_hist = _macd(close)
        sig.macd_bullish = sig.macd_hist > 0.0
        sig.adx = _adx(high, low, close)

        vol_ma20 = vol.rolling(20).mean().iloc[-1]
        sig.volume_ratio = float(vol.iloc[-1] / vol_ma20) if vol_ma20 > 0 else 1.0

        returns = close.pct_change().dropna()
        sig.realized_vol_30 = float(returns.rolling(30).std().iloc[-1]) * math.sqrt(252) * 100.0

        sig.above_50ema = spot > sig.ema_50
        sig.rsi_zone = (
            "overbought" if sig.rsi > 70
            else "oversold" if sig.rsi < 30
            else "neutral"
        )
        sig.chop = sig.bb_width_pct < 5.0 or sig.adx < 20.0
        bullish = sig.above_50ema and sig.macd_bullish and sig.rsi_zone == "neutral"
        bearish = not sig.above_50ema and not sig.macd_bullish and sig.rsi_zone == "neutral"
        sig.trend = "bullish" if bullish else ("bearish" if bearish else "neutral")

    except Exception as exc:
        sig.error = str(exc)[:200]

    return sig
