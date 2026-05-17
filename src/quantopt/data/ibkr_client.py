# Interactive Brokers TWS API client
# Uses ib_insync for async API access
# Requires TWS or IB Gateway running with API enabled

import numpy as np
import pandas as pd
from typing import Optional


class IBKRClient:
    """
    Interactive Brokers TWS API client for real-time option data.

    Prerequisites:
    - TWS or IB Gateway installed and running
    - API enabled: Edit → Global Configuration → API → Settings
    - Socket port: 7497 (paper) or 7496 (live)

    Usage:
        client = IBKRClient()
        client.connect("127.0.0.1", 7497, clientId=1)
        chain = client.get_option_chain("AAPL")
        client.disconnect()
    """

    def __init__(self):
        self.ib = None
        self.connected = False

    def connect(self, host: str = "127.0.0.1", port: int = 7497, clientId: int = 1):
        """Connect to TWS/IB Gateway."""
        try:
            from ib_insync import IB, Stock, util
            self.ib = IB()
            self.ib.connect(host, port, clientId=clientId)
            self.connected = True
            print(f"Connected to TWS at {host}:{port}")
        except ImportError:
            raise ImportError("ib_insync not installed. Run: pip install ib_insync")
        except Exception as e:
            raise ConnectionError(f"Failed to connect to TWS: {e}")

    def disconnect(self):
        """Disconnect from TWS."""
        if self.ib and self.connected:
            self.ib.disconnect()
            self.connected = False

    def get_spot(self, ticker: str, currency: str = "USD") -> float:
        """Get real-time spot price."""
        from ib_insync import Stock

        contract = Stock(ticker, "SMART", currency)
        self.ib.qualifyContracts(contract)
        ticker_data = self.ib.reqMktData(contract, "", False, False)
        self.ib.sleep(2)
        return ticker_data.marketPrice()

    def get_option_chain(
        self,
        ticker: str,
        currency: str = "USD",
        exchange: str = "SMART",
    ) -> pd.DataFrame:
        """
        Fetch option chain with real-time Greeks.

        Returns DataFrame with columns:
        strike, expiration, right (C/P), bid, ask, last, volume,
        openInterest, impliedVol, delta, gamma, theta, vega
        """
        from ib_insync import Stock

        contract = Stock(ticker, exchange, currency)
        self.ib.qualifyContracts(contract)

        # Request option chain
        chains = self.ib.reqSecDefOptParams(
            contract.symbol, "", contract.secType, contract.conId
        )

        if not chains:
            raise ValueError(f"No option chain found for {ticker}")

        # Use SMART exchange chain
        chain = next((c for c in chains if c.exchange == exchange), chains[0])

        rows = []
        for expiry in chain.expirations[:6]:  # First 6 expirations
            for strike in chain.strikes:
                for right in ["C", "P"]:
                    from ib_insync import Option
                    opt = Option(ticker, expiry, strike, right, exchange, currency=currency)
                    self.ib.qualifyContracts(opt)
                    self.ib.sleep(0.1)

                    try:
                        ticker_data = self.ib.reqMktData(opt, "100,101,104,106,107", False, False)
                        self.ib.sleep(1)

                        rows.append({
                            "strike": strike,
                            "expiration": expiry,
                            "right": right,
                            "bid": ticker_data.bid,
                            "ask": ticker_data.ask,
                            "last": ticker_data.last,
                            "volume": ticker_data.volume,
                            "openInterest": ticker_data.callOpenInterest if right == "C" else ticker_data.putOpenInterest,
                            "impliedVol": ticker_data.impliedVolatility,
                            "delta": ticker_data.modelGreeks.delta if ticker_data.modelGreeks else None,
                            "gamma": ticker_data.modelGreeks.gamma if ticker_data.modelGreeks else None,
                            "theta": ticker_data.modelGreeks.theta if ticker_data.modelGreeks else None,
                            "vega": ticker_data.modelGreeks.vega if ticker_data.modelGreeks else None,
                        })
                    except Exception:
                        continue

        return pd.DataFrame(rows)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.disconnect()
