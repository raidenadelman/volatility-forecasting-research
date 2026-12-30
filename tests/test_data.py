"""Tests for the default download end date (yfinance leaves the end date out)."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src import backtest
from src.data import MARKET_TZ, default_end


@pytest.mark.parametrize("now, expected", [
    (datetime(2026, 12, 29, 9, 45), "2026-12-29"),    # market open: partial bar left out
    (datetime(2026, 12, 29, 16, 29), "2026-12-29"),   # closed, bar not final yet
    (datetime(2026, 12, 29, 16, 30), "2026-12-30"),   # final: today included
    (datetime(2026, 12, 31, 19, 0), "2027-01-01"),    # year boundary
])
def test_default_end_includes_today_only_when_final(now, expected):
    assert default_end(now.replace(tzinfo=MARKET_TZ)) == expected


def test_default_end_uses_new_york_date():
    # 08:00 on the 30th in Tokyo is 18:00 on the 29th in New York.
    now = datetime(2026, 12, 30, 8, 0, tzinfo=ZoneInfo("Asia/Tokyo"))
    assert default_end(now) == "2026-12-30"
    # 10:00 on the 30th in London is 05:00 on the 30th in New York: 30th not started.
    now = datetime(2026, 12, 30, 10, 0, tzinfo=ZoneInfo("Europe/London"))
    assert default_end(now) == "2026-12-30"


def test_etf_closes_use_the_same_end_date(monkeypatch, tmp_path):
    import yfinance as yf
    seen = {}

    def fake_download(ticker, **kwargs):
        seen.update(kwargs)
        return pd.DataFrame([[1.0]], index=pd.to_datetime(["2026-12-28"]),
                            columns=pd.MultiIndex.from_tuples([("Close", ticker)]))

    monkeypatch.setattr(yf, "download", fake_download)
    monkeypatch.setattr(backtest, "RAW_DIR", tmp_path)
    monkeypatch.setattr(backtest, "default_end", lambda: "2026-12-29")
    backtest.load_yahoo_close("SPY", refresh=True)
    assert seen["end"] == "2026-12-29"
