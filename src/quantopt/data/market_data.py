# Market data connector: Yahoo Finance
# Fetches historical prices, option chains, and implied volatilities

import numpy as np
import pandas as pd
from typing import Optional


def get_spot_history(
    ticker: str,
    period: str = "1y",
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Fetch historical spot prices from Yahoo Finance.

    Parameters
    ----------
    ticker : str - Ticker symbol (e.g., 'AAPL', 'SPY')
    period : str - Data period ('1mo', '3mo', '6mo', '1y', '2y', '5y', 'max')
    interval : str - Bar interval ('1d', '1h', '5m', etc.)

    Returns
    -------
    pd.DataFrame - OHLCV data with DatetimeIndex
    """
    import yfinance as yf

    stock = yf.Ticker(ticker)
    df = stock.history(period=period, interval=interval)

    if df.empty:
        raise ValueError(f"No data returned for {ticker}")

    df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))
    df["simple_return"] = df["Close"].pct_change()

    return df


def get_option_chain(ticker: str, expiration: Optional[str] = None) -> dict:
    """
    Fetch option chain from Yahoo Finance.

    Parameters
    ----------
    ticker : str - Ticker symbol
    expiration : str - Expiration date ('YYYY-MM-DD'). If None, uses nearest.

    Returns
    -------
    dict - {'calls': DataFrame, 'puts': DataFrame, 'expirations': list, 'spot': float}
    """
    import yfinance as yf

    stock = yf.Ticker(ticker)
    expirations = stock.options

    if not expirations:
        raise ValueError(f"No options available for {ticker}")

    if expiration is None:
        expiration = expirations[0]

    chain = stock.option_chain(expiration)

    result = {
        "calls": chain.calls,
        "puts": chain.puts,
        "expirations": list(expirations),
        "spot": stock.fast_info.last_price,
        "expiration": expiration,
    }

    return result


def get_multiple_chains(ticker: str, n_expirations: int = 4) -> list:
    """
    Fetch option chains for multiple expirations.

    Returns list of dicts from get_option_chain.
    """
    import yfinance as yf

    stock = yf.Ticker(ticker)
    expirations = list(stock.options)[:n_expirations]

    import logging
    _log = logging.getLogger(__name__)

    chains = []
    for exp in expirations:
        try:
            chain = get_option_chain(ticker, exp)
            chains.append(chain)
        except Exception as exc:
            _log.warning("Failed to fetch %s chain for %s: %s", ticker, exp, exc)

    return chains


def get_risk_free_rate() -> float:
    """
    Fetch current US Treasury 3-month yield as risk-free rate proxy.
    Falls back to 0.05 if unavailable.
    """
    try:
        import yfinance as yf
        tbill = yf.Ticker("^IRX")
        hist = tbill.history(period="5d")
        if not hist.empty:
            return float(hist["Close"].iloc[-1]) / 100.0
    except Exception:
        pass
    return 0.05
