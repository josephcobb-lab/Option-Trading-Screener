# Option Trading Screener (Codex-built)

A practical, functioning **options screener + outcomes evaluator** you can run locally.

## What this gives you

- Pulls option chains from Yahoo Finance (`yfinance`)
- Scores contracts by:
  - annualized premium yield
  - strike distance / assignment buffer
  - liquidity (open interest / volume)
  - implied volatility and spread quality
  - estimated probability OTM at expiration (Black-Scholes `d2` proxy)
- Supports two starter strategies:
  - `cash_secured_put`
  - `covered_call`
- Works as:
  - a command-line tool
  - a simple web app page (Streamlit)

> This is for education/research, not financial advice.

---

## Super simple web app mode (recommended)

## Fastest way (one command launcher)

```bash
./run_web.sh
```

This script auto-creates `.venv`, installs dependencies, and launches the web app at `http://localhost:8501`.

---

If you want a page with boxes/buttons:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src streamlit run src/options_screener/web_app.py
```

Then open your browser to:
- `http://localhost:8501`

On the page:
1. Type symbols like `AAPL,MSFT,NVDA`
2. Pick strategy
3. Click **Run screener**
4. See top results + summary
5. Click **Download CSV** if you want the file

---

## CLI mode (if you prefer terminal)

```bash
PYTHONPATH=src python -m options_screener.cli \
  --symbols AAPL,MSFT,NVDA \
  --strategy cash_secured_put \
  --dte-min 14 --dte-max 45 \
  --min-oi 100 --min-volume 50 \
  --max-results 20 \
  --export results.csv \
  --diagnostics-json diagnostics.json
```

---

## Metrics now included in outcomes

Each ranked row includes:
- `annualized_yield_pct`
- `assignment_buffer_pct`
- `probability_otm`
- `expected_value_proxy`
- `breakeven`, `max_profit`, `max_loss`
- `score` (0–100 weighted quality score)

Summary output includes portfolio-level means for yield, score, buffer, OTM probability, and expected value proxy.

---

## Notes

- Yahoo data can be delayed or incomplete.
- Probability and expected value are proxy analytics; they are not trade guarantees.
- For production trading, add position sizing, stop logic, capital allocation rules, and broker-native order handling.
