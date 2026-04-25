from datetime import datetime, timedelta, timezone

import pandas as pd

from options_screener.strategy import ScreeningConfig, _probability_otm, screen_symbols


class DummyBundle:
    def __init__(self, symbol, spot, expiration, calls, puts):
        self.symbol = symbol
        self.spot = spot
        self.expiration = expiration
        self.calls = calls
        self.puts = puts


def test_probability_otm_bounds():
    prob = _probability_otm(spot=100, strike=95, t_years=30 / 365, iv=0.2, option_type="put", r=0.04)
    assert 0.0 <= prob <= 1.0


def test_screen_symbols_filters_and_sorts(monkeypatch):
    now = datetime.now(timezone.utc)
    exp = now + timedelta(days=30)

    def fake_list_expirations(symbol):
        return [exp]

    puts = pd.DataFrame(
        [
            {
                "contractSymbol": "AAPL2601P00180000",
                "strike": 180.0,
                "bid": 2.0,
                "ask": 2.2,
                "lastPrice": 2.1,
                "openInterest": 500,
                "volume": 200,
                "impliedVolatility": 0.35,
                "expiration": exp,
            },
            {
                "contractSymbol": "AAPL2601P00170000",
                "strike": 170.0,
                "bid": 0.5,
                "ask": 1.5,
                "lastPrice": 1.0,
                "openInterest": 10,
                "volume": 5,
                "impliedVolatility": 0.40,
                "expiration": exp,
            },
        ]
    )
    calls = puts.copy()

    def fake_fetch_option_chains(symbol, expirations):
        return [DummyBundle(symbol, 190.0, exp, calls, puts)]

    monkeypatch.setattr("options_screener.strategy.list_expirations", fake_list_expirations)
    monkeypatch.setattr("options_screener.strategy.fetch_option_chains", fake_fetch_option_chains)

    cfg = ScreeningConfig(min_open_interest=100, min_volume=50, max_results=5)
    out, diagnostics = screen_symbols(["AAPL"], cfg)

    assert diagnostics.requested_symbols == 1
    assert diagnostics.processed_symbols == 1
    assert not diagnostics.symbols_with_errors

    assert len(out) == 1
    assert out.iloc[0]["contractSymbol"] == "AAPL2601P00180000"
    assert out.iloc[0]["score"] > 0
    assert 0.0 <= float(out.iloc[0]["probability_otm"]) <= 1.0
