from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from math import erf, log, sqrt
from typing import Literal

import numpy as np
import pandas as pd

from options_screener.data import fetch_option_chains, list_expirations
from options_screener.technical import TechnicalSignals, get_technical_signals

StrategyType = Literal["cash_secured_put", "covered_call"]


@dataclass
class ScreeningConfig:
    strategy: StrategyType = "cash_secured_put"
    dte_min: int = 14
    dte_max: int = 45
    min_open_interest: int = 100
    min_volume: int = 50
    max_spread_pct: float = 20.0
    risk_free_rate: float = 0.045
    max_results: int = 20
    min_buffer_pct: float = 1.0   # minimum % OTM (avoids ATM / near-ITM)
    max_buffer_pct: float = 15.0  # maximum % OTM (avoids useless far-OTM strikes)


@dataclass
class ScreeningDiagnostics:
    requested_symbols: int
    processed_symbols: int
    symbols_with_errors: dict[str, str]
    symbols_without_expirations: list[str]


def _dte(expiration: datetime, now: datetime | None = None) -> int:
    now = now or datetime.now(tz=timezone.utc)
    return max((expiration.date() - now.date()).days, 0)


def _safe_mid(row: pd.Series) -> float:
    bid = float(row.get("bid", np.nan))
    ask = float(row.get("ask", np.nan))
    last = float(row.get("lastPrice", np.nan))
    if np.isfinite(bid) and np.isfinite(ask) and bid > 0 and ask > 0:
        return (bid + ask) / 2.0
    if np.isfinite(last) and last > 0:
        return last
    return 0.0


def _spread_pct(row: pd.Series) -> float:
    bid = float(row.get("bid", np.nan))
    ask = float(row.get("ask", np.nan))
    if not (np.isfinite(bid) and np.isfinite(ask) and ask > 0):
        return np.inf
    return max((ask - bid) / ask * 100.0, 0.0)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def _probability_otm(
    spot: float,
    strike: float,
    t_years: float,
    iv: float,
    option_type: Literal["call", "put"],
    r: float,
) -> float:
    if spot <= 0 or strike <= 0 or t_years <= 0 or iv <= 0:
        return np.nan
    sigma_sqrt_t = iv * sqrt(t_years)
    d2 = (log(spot / strike) + (r - 0.5 * iv**2) * t_years) / sigma_sqrt_t
    return _norm_cdf(-d2) if option_type == "call" else _norm_cdf(d2)


def _grade_confidence(
    row: pd.Series, tech: TechnicalSignals | None, strategy: StrategyType
) -> tuple[str, float]:
    pts = 0.0

    yld = float(row.get("annualized_yield_pct", 0) or 0)
    pts += min(yld / 20.0, 1.0) * 15.0

    buf = float(row.get("assignment_buffer_pct", 0) or 0)
    pts += min(buf / 15.0, 1.0) * 10.0

    prob = float(row.get("probability_otm", 0.5) or 0.5)
    pts += max(prob, 0.0) * 15.0

    oi = float(row.get("openInterest", 0) or 0)
    vol = float(row.get("volume", 0) or 0)
    pts += min(oi / 2000.0, 1.0) * 8.0
    pts += min(vol / 500.0, 1.0) * 7.0

    spread = float(row.get("spread_pct", 100) or 100)
    pts += max(0.0, 1.0 - spread / 20.0) * 10.0

    if tech and not tech.error:
        # 50 EMA position (0-10)
        if strategy == "cash_secured_put":
            pts += 10.0 if tech.above_50ema else 4.0
        else:
            pts += 8.0 if tech.above_50ema else 6.0

        # RSI zone (0-10)
        if tech.rsi_zone == "neutral":
            pts += 10.0
        elif tech.rsi_zone == "overbought" and strategy == "covered_call":
            pts += 8.0
        elif tech.rsi_zone == "oversold" and strategy == "cash_secured_put":
            pts += 4.0
        else:
            pts += 3.0

        # MACD alignment (0-5)
        aligned = (strategy == "cash_secured_put" and tech.macd_bullish) or (
            strategy == "covered_call" and not tech.macd_bullish
        )
        pts += 5.0 if aligned else 2.0

        # ADX strength (0-5)
        pts += min(tech.adx / 40.0, 1.0) * 5.0

        # Volume momentum (0-5)
        pts += min(tech.volume_ratio / 2.0, 1.0) * 5.0

        # IV/RV premium bonus (0-5): IV > RV = overpriced options = good for selling
        iv_rv = float(row.get("iv_rv_ratio", 1.0) or 1.0)
        if np.isfinite(iv_rv) and iv_rv > 0:
            pts += min(max((iv_rv - 1.0) / 0.5, 0.0), 1.0) * 5.0

        # Chop penalty
        if tech.chop:
            pts *= 0.65

    confidence = float(np.clip(pts, 0.0, 100.0))
    grade = (
        "A" if confidence >= 75
        else "B" if confidence >= 60
        else "C" if confidence >= 40
        else "F"
    )
    return grade, round(confidence, 1)


def _score_row(row: pd.Series, strategy: StrategyType) -> float:
    yld = float(row["annualized_yield_pct"])
    liq = min(float(row.get("openInterest", 0)) / 1000.0, 1.0)
    vol = min(float(row.get("volume", 0)) / 500.0, 1.0)
    spread_penalty = min(float(row["spread_pct"]) / 25.0, 1.0)
    buffer = float(row["assignment_buffer_pct"])
    iv = float(row.get("impliedVolatility", 0.0))
    prob_otm = float(row.get("probability_otm", 0.5))

    base = (
        0.30 * min(yld / 25.0, 1.2)
        + 0.20 * liq
        + 0.15 * vol
        + 0.10 * min(max(buffer / 15.0, 0.0), 1.0)
        + 0.10 * min(iv / 0.80, 1.0)
        + 0.15 * min(max(prob_otm, 0.0), 1.0)
    )
    if strategy == "cash_secured_put":
        base += 0.05 * min(max(buffer / 20.0, 0.0), 1.0)
    else:
        base += 0.05 * min(max((20.0 - buffer) / 20.0, 0.0), 1.0)

    return float(np.clip((base - 0.20 * spread_penalty) * 100.0, 0.0, 100.0))


def _normalize_frame(
    df: pd.DataFrame,
    symbol: str,
    spot: float,
    strategy: StrategyType,
    risk_free_rate: float,
    tech: TechnicalSignals | None = None,
) -> pd.DataFrame:
    if df.empty:
        return df

    out = df.copy()
    out["symbol"] = symbol
    out["spot"] = spot
    out["mid_price"] = out.apply(_safe_mid, axis=1)
    out["spread_pct"] = out.apply(_spread_pct, axis=1)
    out["premium_per_contract"] = out["mid_price"] * 100.0

    out["capital_required"] = np.where(
        strategy == "cash_secured_put",
        out["strike"] * 100.0,
        spot * 100.0,
    )
    out["raw_yield_pct"] = np.where(
        out["capital_required"] > 0,
        out["premium_per_contract"] / out["capital_required"] * 100.0,
        0.0,
    )

    out["dte"] = out["expiration"].apply(_dte)
    out["t_years"] = out["dte"] / 365.0
    out["annualized_yield_pct"] = np.where(
        out["dte"] > 0, out["raw_yield_pct"] * (365.0 / out["dte"]), 0.0
    )

    if strategy == "cash_secured_put":
        out["assignment_buffer_pct"] = (spot - out["strike"]) / spot * 100.0
        out["breakeven"] = out["strike"] - out["mid_price"]
        out["max_profit"] = out["premium_per_contract"]
        out["max_loss"] = out["strike"] * 100.0 - out["premium_per_contract"]
        out["probability_otm"] = out.apply(
            lambda r: _probability_otm(
                spot, float(r["strike"]), float(r["t_years"]),
                float(r.get("impliedVolatility", np.nan)), "put", risk_free_rate,
            ), axis=1,
        )
    else:
        out["assignment_buffer_pct"] = (out["strike"] - spot) / spot * 100.0
        out["breakeven"] = spot - out["mid_price"]
        out["max_profit"] = (out["strike"] - spot) * 100.0 + out["premium_per_contract"]
        out["max_loss"] = spot * 100.0 - out["premium_per_contract"]
        out["probability_otm"] = out.apply(
            lambda r: _probability_otm(
                spot, float(r["strike"]), float(r["t_years"]),
                float(r.get("impliedVolatility", np.nan)), "call", risk_free_rate,
            ), axis=1,
        )

    out["expected_value_proxy"] = out["probability_otm"].fillna(0.5) * out["premium_per_contract"]

    if tech and not tech.error:
        rv = tech.realized_vol_30
        out["iv_rv_ratio"] = (out["impliedVolatility"] * 100.0 / rv) if rv > 0 else np.nan
        out["rsi"] = round(tech.rsi, 1)
        out["macd_signal"] = "▲ Bull" if tech.macd_bullish else "▼ Bear"
        out["above_50ema"] = tech.above_50ema
        out["adx"] = round(tech.adx, 1)
        out["trend"] = tech.trend
        out["chop_warning"] = tech.chop
        out["rsi_zone"] = tech.rsi_zone
        out["realized_vol_30"] = round(tech.realized_vol_30, 1)
    else:
        out["iv_rv_ratio"] = np.nan
        out["rsi"] = np.nan
        out["macd_signal"] = "N/A"
        out["above_50ema"] = np.nan
        out["adx"] = np.nan
        out["trend"] = "unknown"
        out["chop_warning"] = False
        out["rsi_zone"] = "unknown"
        out["realized_vol_30"] = np.nan

    grade_conf = out.apply(lambda r: _grade_confidence(r, tech, strategy), axis=1)
    out["grade"] = grade_conf.apply(lambda x: x[0])
    out["confidence"] = grade_conf.apply(lambda x: x[1])
    out["score"] = out.apply(lambda r: _score_row(r, strategy), axis=1)

    return out


def screen_symbols(
    symbols: list[str], config: ScreeningConfig
) -> tuple[pd.DataFrame, ScreeningDiagnostics, dict[str, TechnicalSignals]]:
    now = datetime.now(tz=timezone.utc)
    all_rows: list[pd.DataFrame] = []
    symbol_errors: dict[str, str] = {}
    no_eligible: list[str] = []
    processed = 0
    tech_map: dict[str, TechnicalSignals] = {}

    for symbol in symbols:
        tech = get_technical_signals(symbol)
        tech_map[symbol] = tech

        try:
            expirations = list_expirations(symbol)
            eligible = [
                exp for exp in expirations
                if config.dte_min <= _dte(exp, now=now) <= config.dte_max
            ]
            if not eligible:
                no_eligible.append(symbol)
                continue

            chains = fetch_option_chains(symbol, eligible)
            for bundle in chains:
                frame = bundle.puts if config.strategy == "cash_secured_put" else bundle.calls
                enriched = _normalize_frame(
                    frame, bundle.symbol, bundle.spot,
                    config.strategy, config.risk_free_rate, tech,
                )
                if not enriched.empty:
                    all_rows.append(enriched)
            processed += 1

        except Exception as exc:
            symbol_errors[symbol] = str(exc)

    diagnostics = ScreeningDiagnostics(
        requested_symbols=len(symbols),
        processed_symbols=processed,
        symbols_with_errors=symbol_errors,
        symbols_without_expirations=no_eligible,
    )

    if not all_rows:
        return pd.DataFrame(), diagnostics, tech_map

    df = pd.concat(all_rows, ignore_index=True)
    df = df[
        (df["openInterest"].fillna(0) >= config.min_open_interest)
        & (df["volume"].fillna(0) >= config.min_volume)
        & (df["spread_pct"] <= config.max_spread_pct)
        & (df["mid_price"] > 0)
        & (df["assignment_buffer_pct"] >= config.min_buffer_pct)
        & (df["assignment_buffer_pct"] <= config.max_buffer_pct)
    ]

    grade_order = {"A": 0, "B": 1, "C": 2, "F": 3}
    df["_go"] = df["grade"].map(grade_order).fillna(4)
    df = (
        df.sort_values(["_go", "confidence"], ascending=[True, False])
        .drop(columns=["_go"])
        .reset_index(drop=True)
    )
    return df.head(config.max_results), diagnostics, tech_map
