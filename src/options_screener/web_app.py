from __future__ import annotations

import pandas as pd
import streamlit as st

from .strategy import ScreeningConfig, screen_symbols


st.set_page_config(page_title="Options Screener", page_icon="📈", layout="wide")

st.title("📈 Options Trading Screener")
st.caption("A simple page to scan cash-secured puts or covered calls.")

with st.sidebar:
    st.header("Settings")
    symbols_text = st.text_input("Symbols (comma separated)", value="AAPL,MSFT,NVDA")
    strategy = st.selectbox("Strategy", ["cash_secured_put", "covered_call"])

    dte_min = st.number_input("Min days to expiration", min_value=1, max_value=365, value=14)
    dte_max = st.number_input("Max days to expiration", min_value=1, max_value=365, value=45)
    min_oi = st.number_input("Min open interest", min_value=0, value=100)
    min_volume = st.number_input("Min volume", min_value=0, value=50)
    max_spread_pct = st.number_input("Max spread %", min_value=0.0, value=20.0)
    risk_free_rate = st.number_input("Risk-free rate (decimal)", min_value=0.0, max_value=0.2, value=0.045, step=0.001)
    max_results = st.number_input("Max results", min_value=1, max_value=200, value=20)

    run = st.button("Run screener", type="primary")

if run:
    symbols = [s.strip().upper() for s in symbols_text.split(",") if s.strip()]
    if not symbols:
        st.error("Please type at least one symbol.")
        st.stop()

    cfg = ScreeningConfig(
        strategy=strategy,
        dte_min=int(dte_min),
        dte_max=int(dte_max),
        min_open_interest=int(min_oi),
        min_volume=int(min_volume),
        max_spread_pct=float(max_spread_pct),
        risk_free_rate=float(risk_free_rate),
        max_results=int(max_results),
    )

    with st.spinner("Loading options data..."):
        df, diagnostics = screen_symbols(symbols, cfg)

    st.subheader("Diagnostics")
    st.write(
        {
            "requested_symbols": diagnostics.requested_symbols,
            "processed_symbols": diagnostics.processed_symbols,
            "symbols_without_expirations": diagnostics.symbols_without_expirations,
            "symbols_with_errors": diagnostics.symbols_with_errors,
        }
    )

    if df.empty:
        st.warning("No contracts matched your filters.")
        st.stop()

    st.subheader("Top matches")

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
    existing = [c for c in display_cols if c in df.columns]
    show_df = df[existing].copy()
    show_df["expiration"] = pd.to_datetime(show_df["expiration"]).dt.date

    st.dataframe(show_df, use_container_width=True)

    summary = {
        "count": len(df),
        "avg_score": round(float(df["score"].mean()), 2),
        "avg_annualized_yield_pct": round(float(df["annualized_yield_pct"].mean()), 2),
        "avg_assignment_buffer_pct": round(float(df["assignment_buffer_pct"].mean()), 2),
        "avg_probability_otm": round(float(df["probability_otm"].fillna(0.5).mean()), 4),
        "avg_expected_value_proxy": round(float(df["expected_value_proxy"].fillna(0.0).mean()), 2),
    }

    st.subheader("Summary outcomes")
    st.json(summary)

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download CSV",
        data=csv_bytes,
        file_name="options_screener_results.csv",
        mime="text/csv",
    )
else:
    st.info("Choose your settings in the left panel, then click **Run screener**.")
