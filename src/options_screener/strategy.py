from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from math import erf, log, sqrt
from typing import Literal

import numpy as np
import pandas as pd

from .data import fetch_option_chains, list_expirations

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


def _norm_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def _probability_otm(spot: float, strike: float, t_years: float, iv: float, option_type: Literal["call", "put"], r: float) -> float:
    # Uses Black-Scholes d2 as a lightweight proxy for expiration probability.
    if spot <= 0 or strike <= 0 or t_years <= 0 or iv <= 0:
        return np.nan

    sigma_sqrt_t = iv * sqrt(t_years)
    d2 = (log(spot / strike) + (r - 0.5 * (iv**2)) * t_years) / sigma_sqrt_t

    if option_type == "call":
        return _norm_cdf(-d2)
    return _norm_cdf(d2)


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

    raw = (base - 0.20 * spread_penalty) * 100.0
    return float(np.clip(raw, 0.0, 100.0))


def _normalize_frame(df: pd.DataFrame, symbol: str, spot: float, strategy: StrategyType, risk_free_rate: float) -> pd.DataFrame:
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
    out["annualized_yield_pct"] = np.where(out["dte"] > 0, out["raw_yield_pct"] * (365.0 / out["dte"]), 0.0)

    if strategy == "cash_secured_put":
        out["assignment_buffer_pct"] = (spot - out["strike"]) / spot * 100.0
        out["breakeven"] = out["strike"] - out["mid_price"]
        out["max_profit"] = out["premium_per_contract"]
        out["max_loss"] = (out["strike"] * 100.0) - out["premium_per_contract"]
        out["probability_otm"] = out.apply(
            lambda row: _probability_otm(
                spot=spot,
                strike=float(row["strike"]),
                t_years=float(row["t_years"]),
                iv=float(row.get("impliedVolatility", np.nan)),
                option_type="put",
                r=risk_free_rate,
            ),
            axis=1,
        )
    else:
        out["assignment_buffer_pct"] = (out["strike"] - spot) / spot * 100.0
        out["breakeven"] = spot - out["mid_price"]
        out["max_profit"] = ((out["strike"] - spot) * 100.0) + out["premium_per_contract"]
        out["max_loss"] = (spot * 100.0) - out["premium_per_contract"]
        out["probability_otm"] = out.apply(
            lambda row: _probability_otm(
                spot=spot,
                strike=float(row["strike"]),
                t_years=float(row["t_years"]),
                iv=float(row.get("impliedVolatility", np.nan)),
                option_type="call",
                r=risk_free_rate,
            ),
            axis=1,
        )

    out["expected_value_proxy"] = out["probability_otm"].fillna(0.5) * out["premium_per_contract"]
    out["score"] = out.apply(lambda row: _score_row(row, strategy), axis=1)
    return out


def screen_symbols(symbols: list[str], config: ScreeningConfig) -> tuple[pd.DataFrame, ScreeningDiagnostics]:
    now = datetime.now(tz=timezone.utc)
    all_rows: list[pd.DataFrame] = []

    symbol_errors: dict[str, str] = {}
    no_eligible_expirations: list[str] = []
    processed_symbols = 0

    for symbol in symbols:
        try:
            expirations = list_expirations(symbol)
            eligible_expirations = [
                exp
                for exp in expirations
                if config.dte_min <= _dte(exp, now=now) <= config.dte_max
            ]

            if not eligible_expirations:
                no_eligible_expirations.append(symbol)
                continue

            chains = fetch_option_chains(symbol, eligible_expirations)
            for bundle in chains:
                frame = bundle.puts if config.strategy == "cash_secured_put" else bundle.calls
                enriched = _normalize_frame(frame, bundle.symbol, bundle.spot, config.strategy, config.risk_free_rate)
                if not enriched.empty:
                    all_rows.append(enriched)
            processed_symbols += 1
        except Exception as exc:  # pragma: no cover - external API failures are expected in production.
            symbol_errors[symbol] = str(exc)

    diagnostics = ScreeningDiagnostics(
        requested_symbols=len(symbols),
        processed_symbols=processed_symbols,
        symbols_with_errors=symbol_errors,
        symbols_without_expirations=no_eligible_expirations,
    )

    if not all_rows:
        return pd.DataFrame(), diagnostics

    df = pd.concat(all_rows, ignore_index=True)

    df = df[
        (df["openInterest"].fillna(0) >= config.min_open_interest)
        & (df["volume"].fillna(0) >= config.min_volume)
        & (df["spread_pct"] <= config.max_spread_pct)
        & (df["mid_price"] > 0)
        & (df["assignment_buffer_pct"] >= 0)
    ]

    df = df.sort_values(["score", "annualized_yield_pct"], ascending=[False, False]).reset_index(drop=True)
    return df.head(config.max_results), diagnostics
