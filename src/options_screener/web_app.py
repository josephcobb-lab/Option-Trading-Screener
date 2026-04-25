from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf

from options_screener.strategy import ScreeningConfig, screen_symbols


@st.cache_data(ttl=300, show_spinner=False)
def _fetch_hist(symbol: str) -> pd.DataFrame:
    try:
        hist = yf.Ticker(symbol).history(period="6mo", interval="1d")
        hist.index = pd.to_datetime(hist.index)
        return hist
    except Exception:
        return pd.DataFrame()


def _build_chart(symbol: str, hist: pd.DataFrame) -> go.Figure:
    close = hist["Close"]
    high  = hist["High"]
    low   = hist["Low"]
    vol   = hist["Volume"]

    ema13 = close.ewm(span=13, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    bb_up = sma20 + 2 * std20
    bb_dn = sma20 - 2 * std20

    # RSI
    delta  = close.diff().dropna()
    gain   = delta.clip(lower=0)
    loss   = (-delta).clip(lower=0)
    avg_g  = gain.ewm(com=13, min_periods=14).mean()
    avg_l  = loss.ewm(com=13, min_periods=14).mean()
    rsi    = 100 - 100 / (1 + avg_g / avg_l.replace(0, np.nan))

    # MACD
    e12    = close.ewm(span=12, adjust=False).mean()
    e26    = close.ewm(span=26, adjust=False).mean()
    macd_l = e12 - e26
    macd_s = macd_l.ewm(span=9, adjust=False).mean()
    macd_h = macd_l - macd_s

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        row_heights=[0.55, 0.22, 0.23],
        vertical_spacing=0.03,
        subplot_titles=[f"{symbol} — Price & Indicators", "RSI (14)", "MACD (12/26/9)"],
    )

    # ─── Panel 1: candlestick + EMAs + BBands ────────────────────
    fig.add_trace(go.Candlestick(
        x=hist.index, open=hist["Open"], high=high, low=low, close=close,
        name="Price", increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
        showlegend=False,
    ), row=1, col=1)

    fig.add_trace(go.Scatter(x=hist.index, y=bb_up, name="BB Upper",
        line=dict(color="rgba(100,160,255,0.35)", width=1, dash="dot"), showlegend=True), row=1, col=1)
    fig.add_trace(go.Scatter(x=hist.index, y=bb_dn, name="BB Lower",
        line=dict(color="rgba(100,160,255,0.35)", width=1, dash="dot"),
        fill="tonexty", fillcolor="rgba(100,160,255,0.06)", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=hist.index, y=sma20, name="SMA 20",
        line=dict(color="#b0bec5", width=1, dash="dash"), showlegend=True), row=1, col=1)
    fig.add_trace(go.Scatter(x=hist.index, y=ema13, name="EMA 13",
        line=dict(color="#ffca28", width=1.2), showlegend=True), row=1, col=1)
    fig.add_trace(go.Scatter(x=hist.index, y=ema50, name="EMA 50",
        line=dict(color="#ef9a9a", width=1.8), showlegend=True), row=1, col=1)

    # ─── Panel 2: RSI ────────────────────────────────────────────
    fig.add_trace(go.Scatter(x=hist.index, y=rsi, name="RSI",
        line=dict(color="#ce93d8", width=1.5), showlegend=False), row=2, col=1)
    for level, color in [(70, "rgba(239,83,80,0.5)"), (50, "rgba(255,255,255,0.15)"), (30, "rgba(38,166,154,0.5)")]:
        fig.add_hline(y=level, line_dash="dot", line_color=color, row=2, col=1)

    # ─── Panel 3: MACD ───────────────────────────────────────────
    bar_colors = ["#26a69a" if v >= 0 else "#ef5350" for v in macd_h]
    fig.add_trace(go.Bar(x=hist.index, y=macd_h, name="MACD Hist",
        marker_color=bar_colors, showlegend=False), row=3, col=1)
    fig.add_trace(go.Scatter(x=hist.index, y=macd_l, name="MACD Line",
        line=dict(color="#29b6f6", width=1.3), showlegend=False), row=3, col=1)
    fig.add_trace(go.Scatter(x=hist.index, y=macd_s, name="Signal",
        line=dict(color="#ff7043", width=1.3), showlegend=False), row=3, col=1)

    fig.update_layout(
        template="plotly_dark",
        height=700,
        margin=dict(l=40, r=20, t=50, b=20),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
    )
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.07)")
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.07)", showspikes=True, spikecolor="#888")
    return fig

st.set_page_config(
    page_title="Options Screener Pro",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
/* Cleaner metric cards */
[data-testid="stMetricValue"] { font-size: 1.25rem !important; font-weight: 700; }
[data-testid="stMetricLabel"] { font-size: 0.72rem !important; text-transform: uppercase; letter-spacing: .06em; opacity: .75; }
[data-testid="stMetricDelta"] { font-size: 0.75rem !important; }
/* Tab styling */
[data-testid="stTab"] { font-size: 0.95rem; font-weight: 600; }
/* Tighter containers */
[data-testid="stVerticalBlock"] > [data-testid="stVerticalBlock"] { gap: 0.4rem; }
/* Grade pill helper (used in markdown) */
.pill { display:inline-block; padding:2px 10px; border-radius:20px; font-weight:800; font-size:.85em; }
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────
_DEFAULTS = {"df": None, "tech_map": {}, "diagnostics": None, "capital": 10000}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

GRADE_BG   = {"A": "#052e16", "B": "#0c1a3d", "C": "#341a00", "F": "#1c0505"}
GRADE_FG   = {"A": "#4ade80", "B": "#60a5fa", "C": "#fbbf24", "F": "#f87171"}
GRADE_ICON = {"A": "🟢", "B": "🔵", "C": "🟡", "F": "🔴"}

def _pill(grade: str) -> str:
    bg = GRADE_BG.get(grade, "#1e293b")
    fg = GRADE_FG.get(grade, "#e2e8f0")
    return (
        f'<span style="background:{bg};color:{fg};padding:3px 11px;'
        f'border-radius:14px;font-weight:900;font-size:.9em">{grade}</span>'
    )

def _sf(v, default: float = float("nan")) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except Exception:
        return default

# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    st.markdown("**📌 Symbols**")
    symbols_text = st.text_input("Comma-separated tickers", value="AAPL,MSFT,NVDA",
                                  label_visibility="collapsed")

    st.markdown("**🎯 Strategy**")
    strategy = st.selectbox(
        "Strategy", ["cash_secured_put", "covered_call"],
        format_func=lambda x: "📉 Cash-Secured Put" if x == "cash_secured_put" else "📈 Covered Call",
        label_visibility="collapsed",
    )

    st.markdown("**📅 DTE Window**")
    c1, c2 = st.columns(2)
    dte_min = c1.number_input("Min", 1, 365, 14)
    dte_max = c2.number_input("Max", 1, 365, 45)

    st.markdown("**🎯 Moneyness (% OTM range)**")
    buf_col1, buf_col2 = st.columns(2)
    min_buffer = buf_col1.number_input("Min OTM %", 0.0, 50.0, 1.0, 0.5,
                                        help="Avoids near-ATM / ITM strikes")
    max_buffer = buf_col2.number_input("Max OTM %", 0.0, 50.0, 15.0, 1.0,
                                        help="Avoids far-OTM strikes with negligible premium")

    st.markdown("**💧 Liquidity Minimums**")
    min_oi     = st.number_input("Open Interest ≥", 0, value=100)
    min_vol    = st.number_input("Volume ≥",         0, value=50)
    max_spread = st.number_input("Spread % ≤",       0.0, value=20.0)

    st.markdown("**⚙️ Advanced**")
    risk_free = st.number_input("Risk-Free Rate", 0.0, 0.20, 0.045, 0.001, format="%.3f")
    max_res   = st.number_input("Max Results",    1, 200, 20)
    min_grade = st.selectbox("Minimum Grade", ["All", "A only", "A & B", "A, B & C"])

    st.divider()
    run = st.button("🚀 Run Screener", type="primary", use_container_width=True)

    st.divider()
    st.markdown("**💰 Capital (Risk Manager)**")
    st.session_state.capital = st.number_input(
        "Account ($)", 1000, value=st.session_state.capital, step=1000,
        label_visibility="collapsed",
    )

# ── Run logic ─────────────────────────────────────────────────────
if run:
    syms = [s.strip().upper() for s in symbols_text.split(",") if s.strip()]
    if not syms:
        st.sidebar.error("Enter at least one symbol.")
    else:
        cfg = ScreeningConfig(
            strategy=strategy,
            dte_min=int(dte_min), dte_max=int(dte_max),
            min_open_interest=int(min_oi), min_volume=int(min_vol),
            max_spread_pct=float(max_spread), risk_free_rate=float(risk_free),
            max_results=int(max_res),
            min_buffer_pct=float(min_buffer),
            max_buffer_pct=float(max_buffer),
        )
        with st.spinner("🔍 Fetching live data & computing signals…"):
            df, diag, tech_map = screen_symbols(syms, cfg)

        grade_allow = {
            "A only":    ["A"],
            "A & B":     ["A", "B"],
            "A, B & C":  ["A", "B", "C"],
            "All":       ["A", "B", "C", "F"],
        }
        if not df.empty:
            df = df[df["grade"].isin(grade_allow.get(min_grade, ["A","B","C","F"]))].reset_index(drop=True)

        st.session_state.df         = df
        st.session_state.tech_map   = tech_map
        st.session_state.diagnostics = diag

# ── Page header ───────────────────────────────────────────────────
st.markdown("# 📈 Options Trading Screener Pro")
st.caption(
    "Live options data · RSI · MACD · 50 EMA · Bollinger Bands · ADX · IV/RV ratio · "
    "A/B/C/F confidence grading · Flight Station discipline rules"
)

tab_screen, tab_tech, tab_charts, tab_risk, tab_about = st.tabs([
    "📊 Options Screener",
    "📈 Technical Analysis",
    "🕯️ Charts",
    "⚖️ Risk Manager",
    "📚 About & Methodology",
])

# ══════════════════════════════════════════════════════════════════
# TAB 1 — OPTIONS SCREENER
# ══════════════════════════════════════════════════════════════════
with tab_screen:
    df   = st.session_state.df
    diag = st.session_state.diagnostics

    if df is None:
        st.info("👈 Configure settings in the sidebar and click **🚀 Run Screener** to begin.")
        st.stop()

    # Diagnostics expander
    if diag:
        with st.expander("📋 Scan Diagnostics", expanded=False):
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Requested",       diag.requested_symbols)
            d2.metric("Processed",       diag.processed_symbols)
            d3.metric("No Expirations",  len(diag.symbols_without_expirations))
            d4.metric("API Errors",      len(diag.symbols_with_errors))
            if diag.symbols_with_errors:
                st.error(" | ".join(f"{k}: {v[:80]}" for k, v in diag.symbols_with_errors.items()))
            if diag.symbols_without_expirations:
                st.warning(f"No eligible expirations: {', '.join(diag.symbols_without_expirations)}")

    if df.empty:
        st.warning("⚠️ No contracts matched your filters. Relax liquidity or DTE settings.")
        st.stop()

    # ── KPI summary row ───────────────────────────────────────────
    st.markdown("### 📊 Summary")
    gc = df["grade"].value_counts()
    m1, m2, m3, m4, m5, m6, m7 = st.columns(7)
    m1.metric("Contracts",     len(df))
    m2.metric("🟢 Grade A",    gc.get("A", 0))
    m3.metric("🔵 Grade B",    gc.get("B", 0))
    m4.metric("🟡 Grade C",    gc.get("C", 0))
    m5.metric("🔴 Grade F",    gc.get("F", 0))
    m6.metric("Avg Confidence", f"{df['confidence'].mean():.0f}%")
    m7.metric("Avg Ann. Yield", f"{df['annualized_yield_pct'].mean():.1f}%")

    st.divider()

    # ── Top picks cards ───────────────────────────────────────────
    st.markdown("### 🏆 Top Picks")
    for _, row in df.head(5).iterrows():
        grade  = str(row.get("grade", "?"))
        conf   = _sf(row.get("confidence", 0))
        chop   = bool(row.get("chop_warning", False))
        symbol = str(row.get("symbol", ""))
        strike = _sf(row.get("strike", 0))
        dte    = int(row.get("dte", 0))
        exp    = str(row.get("expiration", ""))[:10]
        yld    = _sf(row.get("annualized_yield_pct", 0))
        buf    = _sf(row.get("assignment_buffer_pct", 0))
        prob   = _sf(row.get("probability_otm"))
        prem   = _sf(row.get("premium_per_contract", 0))
        rsi_v  = _sf(row.get("rsi"))
        macd_s = str(row.get("macd_signal", "N/A"))
        trend  = str(row.get("trend", "neutral"))
        iv_rv  = _sf(row.get("iv_rv_ratio"))
        ev     = _sf(row.get("expected_value_proxy", 0))

        trend_icon = "📈" if trend == "bullish" else ("📉" if trend == "bearish" else "↔️")
        chop_html  = (
            ' &nbsp;<span style="background:#431407;color:#fb923c;padding:2px 8px;'
            'border-radius:6px;font-size:.78em;font-weight:700">⚠️ CHOP — USE CAUTION</span>'
            if chop else ""
        )

        with st.container(border=True):
            hdr, prog = st.columns([5, 3])
            with hdr:
                st.markdown(
                    f'{_pill(grade)} &nbsp;'
                    f'<strong style="font-size:1.05em">{symbol}</strong> &nbsp;'
                    f'Strike <strong>${strike:.0f}</strong> &nbsp;'
                    f'Exp {exp} &nbsp; DTE {dte} &nbsp;'
                    f'{trend_icon} {trend.title()}{chop_html}',
                    unsafe_allow_html=True,
                )
            with prog:
                st.progress(
                    max(0, min(int(conf), 100)),
                    text=f"Confidence: **{conf:.0f}%**",
                )

            c1, c2, c3, c4, c5, c6, c7, c8 = st.columns(8)
            c1.metric("Ann. Yield",  f"{yld:.1f}%")
            c2.metric("Buffer",      f"{buf:.1f}%")
            c3.metric("P(OTM)",      f"{prob:.1%}" if math.isfinite(prob) else "N/A")
            c4.metric("Premium",     f"${prem:.0f}")
            c5.metric("Exp. Value",  f"${ev:.0f}")
            c6.metric("RSI",         f"{rsi_v:.1f}" if math.isfinite(rsi_v) else "N/A")
            c7.metric("MACD",        macd_s)
            c8.metric("IV/RV",       f"{iv_rv:.2f}×" if math.isfinite(iv_rv) else "N/A",
                      help="IV÷Realized Vol. >1.0 = overpriced options = good for premium selling")

    st.divider()

    # ── Full results table ────────────────────────────────────────
    st.markdown("### 📋 All Results")

    col_map = {
        "symbol":                "Symbol",
        "grade":                 "Grade",
        "confidence":            "Conf %",
        "expiration":            "Expiry",
        "strike":                "Strike",
        "dte":                   "DTE",
        "mid_price":             "Mid $",
        "annualized_yield_pct":  "Ann Yield %",
        "assignment_buffer_pct": "Buffer %",
        "probability_otm":       "P(OTM)",
        "iv_rv_ratio":           "IV/RV",
        "expected_value_proxy":  "Exp Val $",
        "rsi":                   "RSI",
        "macd_signal":           "MACD",
        "adx":                   "ADX",
        "trend":                 "Trend",
        "chop_warning":          "Chop",
        "openInterest":          "OI",
        "volume":                "Volume",
        "spread_pct":            "Spread %",
        "breakeven":             "Breakeven",
        "max_profit":            "Max Profit",
        "max_loss":              "Max Loss",
        "score":                 "Raw Score",
    }
    avail = [c for c in col_map if c in df.columns]
    show  = df[avail].copy().rename(columns=col_map)

    if "Expiry" in show.columns:
        show["Expiry"] = pd.to_datetime(show["Expiry"]).dt.date

    # Emoji-encode categorical columns (enables column_config on the rest)
    if "Grade" in show.columns:
        show["Grade"] = show["Grade"].map(
            lambda g: f"{GRADE_ICON.get(g,'❓')} {g}"
        )
    if "Chop" in show.columns:
        show["Chop"] = show["Chop"].map(
            lambda v: "⚠️ Yes" if (v is True or str(v).lower() == "true") else "✅ No"
        )

    st.dataframe(
        show,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Conf %":      st.column_config.ProgressColumn("Conf %",      min_value=0, max_value=100, format="%.0f%%"),
            "Ann Yield %": st.column_config.NumberColumn("Ann Yield %",   format="%.1f%%"),
            "Buffer %":    st.column_config.NumberColumn("Buffer %",       format="%.1f%%"),
            "P(OTM)":      st.column_config.NumberColumn("P(OTM)",         format="%.1%%"),
            "IV/RV":       st.column_config.NumberColumn("IV/RV",          format="%.2f×"),
            "RSI":         st.column_config.NumberColumn("RSI",            format="%.1f"),
            "ADX":         st.column_config.NumberColumn("ADX",            format="%.1f"),
            "Spread %":    st.column_config.NumberColumn("Spread %",       format="%.1f%%"),
            "Mid $":       st.column_config.NumberColumn("Mid $",          format="$%.2f"),
            "Strike":      st.column_config.NumberColumn("Strike",         format="$%.0f"),
            "Exp Val $":   st.column_config.NumberColumn("Exp Val $",      format="$%.0f"),
            "Breakeven":   st.column_config.NumberColumn("Breakeven",      format="$%.2f"),
            "Max Profit":  st.column_config.NumberColumn("Max Profit",     format="$%.0f"),
            "Max Loss":    st.column_config.NumberColumn("Max Loss",       format="$%.0f"),
            "Raw Score":   st.column_config.NumberColumn("Raw Score",      format="%.1f"),
        },
    )

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Full CSV", csv_bytes,
        file_name="options_screener_results.csv", mime="text/csv",
    )

# ══════════════════════════════════════════════════════════════════
# TAB 2 — TECHNICAL ANALYSIS
# ══════════════════════════════════════════════════════════════════
with tab_tech:
    tech_map = st.session_state.tech_map
    if not tech_map:
        st.info("Run the screener to see per-symbol technical analysis.")
    else:
        st.markdown("### 📈 Technical Signals by Symbol")
        st.caption(
            "4 months of daily OHLCV data · RSI(14) · MACD(12/26/9) · "
            "50 EMA · 13 EMA · Bollinger Bands · ADX · Realized Volatility"
        )

        for sym, tech in tech_map.items():
            trend_icon = "📈" if tech.trend == "bullish" else ("📉" if tech.trend == "bearish" else "↔️")
            status_icon = "⚠️ CHOP — Stay Out" if tech.chop else "✅ Tradeable Trend"

            with st.container(border=True):
                st.markdown(
                    f"#### {sym} &nbsp; {trend_icon} **{tech.trend.title()}** "
                    f"&nbsp;|&nbsp; {status_icon}"
                )

                if tech.error:
                    st.error(f"Data unavailable: {tech.error}")
                    continue

                # Row 1: Primary indicators
                c1, c2, c3, c4, c5, c6 = st.columns(6)
                rsi_delta = (
                    "🔴 Overbought — caution" if tech.rsi_zone == "overbought"
                    else "🟡 Oversold — potential bounce" if tech.rsi_zone == "oversold"
                    else "🟢 Neutral zone"
                )
                c1.metric("RSI (14)", f"{tech.rsi:.1f}", rsi_delta)
                c2.metric(
                    "MACD Histogram", f"{tech.macd_hist:+.3f}",
                    "▲ Bullish momentum" if tech.macd_bullish else "▼ Bearish momentum",
                )
                c3.metric(
                    "50 EMA", f"${tech.ema_50:.2f}",
                    "✅ Price above — bullish" if tech.above_50ema else "❌ Price below — bearish",
                    delta_color="normal" if tech.above_50ema else "inverse",
                )
                c4.metric(
                    "ADX (Trend Strength)", f"{tech.adx:.1f}",
                    "💪 Strong trend" if tech.adx > 25 else "😴 Weak / choppy",
                    delta_color="normal" if tech.adx > 25 else "inverse",
                )
                c5.metric(
                    "BB Width %", f"{tech.bb_width_pct:.1f}%",
                    "⚠️ Narrow — breakout imminent" if tech.bb_width_pct < 5 else "Normal range",
                    delta_color="inverse" if tech.bb_width_pct < 5 else "normal",
                )
                c6.metric(
                    "Volume Ratio (20d)", f"{tech.volume_ratio:.2f}×",
                    "🔥 High volume" if tech.volume_ratio > 1.5 else "Normal",
                    delta_color="normal" if tech.volume_ratio > 1.0 else "off",
                )

                # Row 2: Secondary indicators
                i1, i2, i3, i4, i5 = st.columns(5)
                i1.metric("13 EMA",               f"${tech.ema_13:.2f}")
                i2.metric("20 SMA",               f"${tech.sma_20:.2f}")
                i3.metric("BB Upper",             f"${tech.bb_upper:.2f}")
                i4.metric("BB Lower",             f"${tech.bb_lower:.2f}")
                i5.metric("Realized Vol (30d ann)", f"{tech.realized_vol_30:.1f}%",
                          help="IV/RV > 1.0 means options are overpriced — good for premium selling")

                # Interpretation note
                if tech.chop:
                    st.warning(
                        "🛑 **Chop Alert:** ADX below 20 or Bollinger Band width < 5%. "
                        "Per Flight Station rules: **DO NOT TRADE** in this condition. "
                        "Wait for a clean breakout with Chop Index dropping below 60."
                    )
                elif tech.rsi_zone == "overbought" and strategy == "cash_secured_put":
                    st.warning("⚠️ RSI overbought on a CSP — stock may pull back to your strike sooner.")
                elif tech.rsi_zone == "oversold" and strategy == "covered_call":
                    st.info("ℹ️ RSI oversold — stock may bounce, which benefits covered call holders.")

# ══════════════════════════════════════════════════════════════════
# TAB 3 — CHARTS
# ══════════════════════════════════════════════════════════════════
with tab_charts:
    tech_map_c = st.session_state.tech_map
    if not tech_map_c:
        st.info("Run the screener first — charts will appear for each scanned symbol.")
    else:
        st.markdown("### 🕯️ Interactive Price Charts")
        st.caption(
            "6 months of daily OHLCV · Candlestick · 13 EMA · 50 EMA · 20 SMA · "
            "Bollinger Bands · RSI (14) · MACD (12/26/9)"
        )

        chart_sym = st.selectbox(
            "Select symbol",
            options=sorted(tech_map_c.keys()),
            key="chart_sym_select",
        )

        with st.spinner(f"Loading chart data for {chart_sym}…"):
            hist_df = _fetch_hist(chart_sym)

        if hist_df.empty:
            st.error(f"Could not fetch price history for {chart_sym}.")
        else:
            tech_c = tech_map_c.get(chart_sym)
            fig = _build_chart(chart_sym, hist_df)
            st.plotly_chart(fig, use_container_width=True)

            # Quick signal summary below chart
            if tech_c and not tech_c.error:
                st.markdown("##### Current Signals")
                sc1, sc2, sc3, sc4, sc5 = st.columns(5)
                rsi_color = "🔴" if tech_c.rsi_zone == "overbought" else ("🟡" if tech_c.rsi_zone == "oversold" else "🟢")
                sc1.metric("RSI", f"{tech_c.rsi:.1f}", f"{rsi_color} {tech_c.rsi_zone}")
                sc2.metric("EMA 50", f"${tech_c.ema_50:.2f}",
                           "✅ Above" if tech_c.above_50ema else "❌ Below",
                           delta_color="normal" if tech_c.above_50ema else "inverse")
                sc3.metric("MACD", f"{tech_c.macd_hist:+.3f}",
                           "▲ Bullish" if tech_c.macd_bullish else "▼ Bearish",
                           delta_color="normal" if tech_c.macd_bullish else "inverse")
                sc4.metric("ADX", f"{tech_c.adx:.1f}",
                           "💪 Trending" if tech_c.adx > 25 else "😴 Choppy",
                           delta_color="normal" if tech_c.adx > 25 else "inverse")
                sc5.metric("BB Width", f"{tech_c.bb_width_pct:.1f}%",
                           "⚠️ Squeeze" if tech_c.bb_width_pct < 5 else "Normal",
                           delta_color="inverse" if tech_c.bb_width_pct < 5 else "off")

                if tech_c.chop:
                    st.warning(
                        "🛑 **Chop detected** — ADX < 20 or Bollinger Band width < 5%. "
                        "Per Flight Station: wait for a clean breakout before trading this symbol."
                    )


# ══════════════════════════════════════════════════════════════════
# TAB 4 — RISK MANAGER
# ══════════════════════════════════════════════════════════════════
with tab_risk:
    cap = st.session_state.capital
    max_trade     = cap * 0.10
    max_daily_loss = max_trade * 0.60
    max_loss_trade = max_trade * 0.30

    st.markdown("### ⚖️ Risk Manager")
    st.caption("Flight Station rules: 10% max position · Rule of 2 · Max 4 trades/day · 80% win-rate target")

    st.markdown("#### 💰 Position Limits")
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Account Capital",     f"${cap:,.0f}")
    r2.metric("Max Trade Size (10%)", f"${max_trade:,.0f}")
    r3.metric("Max Daily Loss",       f"${max_daily_loss:,.0f}",
              help="60% of max trade size — stops a runaway day")
    r4.metric("Max Loss per Trade",   f"${max_loss_trade:,.0f}",
              help="30% of max trade size — hard stop per position")

    st.divider()

    st.markdown("#### 📏 Position Sizing Calculator")
    ps1, ps2 = st.columns(2)
    with ps1:
        strike_inp  = st.number_input("Strike Price ($)",      min_value=1.0,  value=150.0, step=5.0)
        premium_inp = st.number_input("Premium / Mid ($)",     min_value=0.01, value=2.00,  step=0.25)
        target_buf  = st.number_input("Target Buffer % (OTM)", min_value=0.0,  value=5.0,   step=0.5)
    with ps2:
        max_contracts = max(int(max_trade / (strike_inp * 100)), 0)
        total_income  = max_contracts * premium_inp * 100
        cap_at_risk   = max_contracts * strike_inp  * 100
        break_even    = strike_inp - premium_inp

        st.metric("Max Contracts",          max_contracts)
        st.metric("Total Premium Income",   f"${total_income:,.0f}")
        st.metric("Capital Required (CSP)", f"${cap_at_risk:,.0f}")
        st.metric("Breakeven Price",        f"${break_even:.2f}")
        st.metric("Annualised Yield Est.",
                  f"{(premium_inp / strike_inp * 100 * (365/30)):.1f}%",
                  help="Rough 30-DTE annualisation")

    st.divider()

    st.markdown("#### 🛑 Rule of 2 — Daily Trade Tracker")
    t1, t2 = st.columns(2)
    with t1:
        trades_today  = st.number_input("Trades Taken Today",    0, 10, 0)
        consec_losses = st.number_input("Consecutive Losses",    0,  5, 0)
        wins_today    = st.number_input("Wins Today",            0, 10, 0)
    with t2:
        if consec_losses >= 2:
            st.error(
                "🛑 **STOP TRADING.**\n\n"
                "2 consecutive losses triggered the Rule of 2. "
                "Close your platform, step away, and review your trade log. "
                "Capital preservation is the #1 priority."
            )
        elif trades_today >= 4:
            st.error("🛑 **MAX TRADES REACHED.** 4 trades is the daily limit. Done for today.")
        elif wins_today >= 2 and trades_today >= 2:
            st.success(
                "💡 Consider shutting down.\n\n"
                "Flight Station teaches: *2 solid wins = consider protecting your gains.* "
                "The market will be here tomorrow."
            )
        elif trades_today == 3:
            st.warning(f"⚠️ 1 trade remaining today. Make it count — only A-grade setups.")
        else:
            remaining = 4 - trades_today
            st.success(f"✅ {remaining} trade(s) remaining. Stay disciplined. Slow is fast.")

        win_rate = wins_today / trades_today * 100 if trades_today > 0 else 0.0
        st.metric("Today's Win Rate", f"{win_rate:.0f}%",
                  delta="Target: 80%+", delta_color="normal" if win_rate >= 80 else "inverse")

    st.divider()

    st.markdown("#### ✅ Flight Station Entry Checklist")
    st.caption(
        "All 6 rules must be met for a trade to be 'legal' per the Flight Station system. "
        "Never enter without confirming each rule."
    )

    rules = [
        ("🔵 Signal Direction",    "Bull or Bear signal in the intended trade direction"),
        ("📍 Key Level",           "Price at/near POC, ORB, or Target Level"),
        ("📊 50 EMA Rule",         "Above 50 EMA for longs · Below 50 EMA for shorts"),
        ("🕯️ Wick / 13 EMA",      "Wick of signal candle OR 13 EMA has been cleared"),
        ("⏱️ Candle Close",        "Waited for the current candle to close before entry"),
        ("🚀 Momentum Confirm",    "Confirmed continued momentum on the new candle"),
        ("📉 Chop Index",          "Chop Index below 60 and dropping (not hooking upward)"),
    ]

    all_checks = []
    for icon_label, description in rules:
        col_cb, col_desc = st.columns([1, 9])
        checked = col_cb.checkbox("", key=f"rule_{icon_label[:8]}")
        col_desc.markdown(f"{'**' if checked else '~~'}{icon_label} — {description}{'**' if checked else '~~'}")
        all_checks.append(checked)

    st.divider()
    if all(all_checks):
        st.success(
            "🟢 **ALL RULES MET — Trade is LEGAL.**\n\n"
            "Proceed with discipline. Set your stop loss BEFORE you click. "
            "Know your exit before your entry."
        )
    else:
        unmet = sum(1 for c in all_checks if not c)
        st.error(
            f"🔴 **{unmet} rule(s) unconfirmed.**\n\n"
            "Do NOT enter this trade. Wait for all conditions. "
            "*If it's not a clear A+ setup, it's a no-trade.*"
        )

    st.info(
        "📚 **Core Philosophy (Dan Rawitch / Flight Station):** "
        "Focus on quality — 3 high-confluence trades per day max. "
        "The casino only plays when the odds are entirely in its favour. "
        "Avoiding Disaster Days is more important than catching every move. "
        "*Slow is Fast. Fast will kill you.*"
    )

# ══════════════════════════════════════════════════════════════════
# TAB 5 — ABOUT & METHODOLOGY
# ══════════════════════════════════════════════════════════════════
with tab_about:
    st.markdown("### 📚 Methodology & Research Basis")

    with st.expander("📐 A/B/C/F Grading & Confidence Score", expanded=True):
        st.markdown("""
**Confidence score is a 100-point weighted multi-factor system:**

| Factor | Weight | Notes |
|--------|--------|-------|
| Annualised yield quality | 15 pts | Scaled to 20% target yield |
| Assignment buffer (OTM cushion) | 10 pts | Scaled to 15% target buffer |
| Probability OTM (Black-Scholes d2) | 15 pts | Higher P(OTM) = safer |
| Open Interest depth | 8 pts | Deep OI = liquid market |
| Volume depth | 7 pts | Daily volume confirms activity |
| Bid-ask spread quality | 10 pts | Tighter spread = better execution |
| 50 EMA position | 10 pts | Flight Station: above EMA for CSP |
| RSI zone | 10 pts | Neutral 30–70 = optimal |
| MACD alignment | 5 pts | Bullish MACD favours CSP |
| ADX trend strength | 5 pts | >25 = clean trend |
| Volume momentum | 5 pts | Current vs 20-day avg |
| IV/RV premium ratio | 5 pts | IV>RV = overpriced options = sell premium |
| **Chop penalty** | **×0.65** | **Applied if ADX<20 or BB Width<5%** |

**Grades:** 🟢 A ≥ 75% · 🔵 B ≥ 60% · 🟡 C ≥ 40% · 🔴 F < 40%
        """)

    with st.expander("📖 Research Sources Integrated"):
        st.markdown("""
- **Driessen, Lin & Lu (2013)** — IV Skew and IV Spread predict stock returns; informed traders
  use options markets especially around analyst/earnings events. *Implication: IV spread is an
  alpha signal; avoid selling when IV is unusually low.*

- **Brunhuemer, Larcher & Larcher (2021)** — Put-write strategies systematically outperform when
  IV overestimates realised volatility. *Implication: IV/RV ratio > 1.0 is the core edge for
  cash-secured puts.*

- **Fidelity Technical Analysis Series** — Chart patterns, indicator confluence, and support/
  resistance as option trade timing tools. EMA positioning, Bollinger Band breakouts, RSI zones.

- **Flight Station / Dan Rawitch** — Six-rule entry system, Rule of 2 risk management, Chop Index
  avoidance, Force Table multi-timeframe alignment. *Integrated into grading penalties and Risk Manager.*

- **Price Action (Galen Woods)** — Reversal bars, pin bars, inside bars, candlestick patterns
  as confirmation signals for options entry timing.

- **LLM in Equity Markets (Jadhav & Mirza, 2025)** — Sentiment and multi-agent frameworks as
  future enhancement direction.
        """)

    with st.expander("⚠️ Disclaimer"):
        st.markdown("""
This tool is for **educational and research purposes only**. It is not financial advice.
Options trading involves substantial risk of loss. Yahoo Finance data may be delayed or
incomplete. Probability and expected value metrics are proxies, not guarantees.
Always apply your own judgement, use proper position sizing, and consult a licensed
financial advisor before trading.
        """)
