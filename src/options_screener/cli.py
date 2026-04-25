from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

import pandas as pd
from tabulate import tabulate

from .strategy import ScreeningConfig, screen_symbols


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Options strategy screener")
    parser.add_argument("--symbols", required=True, help="Comma-separated tickers, e.g. AAPL,MSFT,NVDA")
    parser.add_argument(
        "--strategy",
        default="cash_secured_put",
        choices=["cash_secured_put", "covered_call"],
        help="Strategy type",
    )
    parser.add_argument("--dte-min", type=int, default=14)
    parser.add_argument("--dte-max", type=int, default=45)
    parser.add_argument("--min-oi", type=int, default=100)
    parser.add_argument("--min-volume", type=int, default=50)
    parser.add_argument("--max-spread-pct", type=float, default=20.0)
    parser.add_argument("--risk-free-rate", type=float, default=0.045, help="Decimal, e.g. 0.045 for 4.5%")
    parser.add_argument("--max-results", type=int, default=20)
    parser.add_argument("--export", default="", help="Optional path to write CSV results")
    parser.add_argument("--diagnostics-json", default="", help="Optional path to write diagnostics JSON")
    return parser


def _format_results(df: pd.DataFrame) -> pd.DataFrame:
    display_cols = [
        "symbol",
        "contractSymbol",
        "expiration",
        "strike",
        "spot",
        "mid_price",
        "openInterest",
        "volume",
        "impliedVolatility",
        "dte",
        "annualized_yield_pct",
        "assignment_buffer_pct",
        "probability_otm",
        "expected_value_proxy",
        "spread_pct",
        "score",
    ]

    cols = [c for c in display_cols if c in df.columns]
    out = df[cols].copy()
    if "expiration" in out:
        out["expiration"] = pd.to_datetime(out["expiration"]).dt.date

    for col in [
        "strike",
        "spot",
        "mid_price",
        "impliedVolatility",
        "annualized_yield_pct",
        "assignment_buffer_pct",
        "probability_otm",
        "expected_value_proxy",
        "spread_pct",
        "score",
    ]:
        if col in out:
            out[col] = out[col].map(lambda x: round(float(x), 4))
    return out


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    if not symbols:
        print("No symbols provided.", file=sys.stderr)
        return 2

    cfg = ScreeningConfig(
        strategy=args.strategy,
        dte_min=args.dte_min,
        dte_max=args.dte_max,
        min_open_interest=args.min_oi,
        min_volume=args.min_volume,
        max_spread_pct=args.max_spread_pct,
        risk_free_rate=args.risk_free_rate,
        max_results=args.max_results,
    )

    df, diagnostics = screen_symbols(symbols, cfg)

    if df.empty:
        print("No contracts matched your filters.")
    else:
        formatted = _format_results(df)
        print(tabulate(formatted, headers="keys", tablefmt="github", showindex=False))

        if args.export:
            df.to_csv(args.export, index=False)
            print(f"\nSaved {len(df)} rows to {args.export}")

        summary = {
            "count": len(df),
            "avg_score": round(float(df["score"].mean()), 2),
            "avg_annualized_yield_pct": round(float(df["annualized_yield_pct"].mean()), 2),
            "avg_assignment_buffer_pct": round(float(df["assignment_buffer_pct"].mean()), 2),
            "avg_probability_otm": round(float(df["probability_otm"].fillna(0.5).mean()), 4),
            "avg_expected_value_proxy": round(float(df["expected_value_proxy"].fillna(0.0).mean()), 2),
        }
        print("\nSummary outcomes:")
        for k, v in summary.items():
            print(f"- {k}: {v}")

    print("\nDiagnostics:")
    print(f"- requested_symbols: {diagnostics.requested_symbols}")
    print(f"- processed_symbols: {diagnostics.processed_symbols}")
    print(f"- symbols_without_expirations: {','.join(diagnostics.symbols_without_expirations) or 'none'}")
    if diagnostics.symbols_with_errors:
        for symbol, err in diagnostics.symbols_with_errors.items():
            print(f"- error[{symbol}]: {err}")
    else:
        print("- errors: none")

    if args.diagnostics_json:
        with open(args.diagnostics_json, "w", encoding="utf-8") as fh:
            json.dump(asdict(diagnostics), fh, indent=2)
        print(f"Saved diagnostics to {args.diagnostics_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
