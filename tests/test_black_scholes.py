# Tests for Black-Scholes-Merton model

import numpy as np
import pytest
from quantopt.models.black_scholes import bsm_price, black_price, implied_vol, bsm_vega


class TestBSMPrice:
    """Test BSM pricing against known values and put-call parity."""

    def test_call_at_expiration_itm(self):
        """Call at expiry, ITM."""
        price = bsm_price(S=110, K=100, T=0, r=0.05, sigma=0.2, option_type="call")
        assert price == pytest.approx(10.0)

    def test_call_at_expiration_otm(self):
        """Call at expiry, OTM."""
        price = bsm_price(S=90, K=100, T=0, r=0.05, sigma=0.2, option_type="call")
        assert price == pytest.approx(0.0)

    def test_put_at_expiration_itm(self):
        """Put at expiry, ITM."""
        price = bsm_price(S=90, K=100, T=0, r=0.05, sigma=0.2, option_type="put")
        assert price == pytest.approx(10.0)

    def test_put_at_expiration_otm(self):
        """Put at expiry, OTM."""
        price = bsm_price(S=110, K=100, T=0, r=0.05, sigma=0.2, option_type="put")
        assert price == pytest.approx(0.0)

    def test_put_call_parity(self):
        """C - P = S*exp(-qT) - K*exp(-rT)."""
        S, K, T, r, sigma, q = 100, 100, 1.0, 0.05, 0.2, 0.02
        call = bsm_price(S, K, T, r, sigma, q, "call")
        put = bsm_price(S, K, T, r, sigma, q, "put")
        lhs = call - put
        rhs = S * np.exp(-q * T) - K * np.exp(-r * T)
        assert lhs == pytest.approx(rhs, abs=1e-10)

    def test_deep_itm_call(self):
        """Deep ITM call ≈ S*exp(-qT) - K*exp(-rT)."""
        S, K, T, r, sigma, q = 200, 50, 1.0, 0.05, 0.2, 0.0
        price = bsm_price(S, K, T, r, sigma, q, "call")
        intrinsic = S - K * np.exp(-r * T)
        assert price == pytest.approx(intrinsic, abs=0.5)

    def test_zero_vol_call(self):
        """Zero vol: call = max(S*exp(-qT) - K*exp(-rT), 0)."""
        S, K, T, r, q = 100, 90, 1.0, 0.05, 0.0
        price = bsm_price(S, K, T, r, 0.0001, q, "call")
        expected = max(S * np.exp(-q * T) - K * np.exp(-r * T), 0)
        assert price == pytest.approx(expected, abs=0.1)

    def test_known_value(self):
        """Test against Hull textbook example (approximate)."""
        # Hull 10th ed., p.375: S=42, K=40, T=0.5, r=0.1, sigma=0.2, q=0
        # Call ≈ 4.76
        price = bsm_price(S=42, K=40, T=0.5, r=0.1, sigma=0.2, option_type="call")
        assert price == pytest.approx(4.76, abs=0.05)


class TestImpliedVol:
    """Test implied volatility extraction."""

    def test_round_trip(self):
        """Price → implied vol → price should be consistent."""
        S, K, T, r, sigma_true = 100, 100, 1.0, 0.05, 0.25
        price = bsm_price(S, K, T, r, sigma_true, option_type="call")
        sigma_impl = implied_vol(price, S, K, T, r, option_type="call")
        assert sigma_impl is not None
        assert sigma_impl == pytest.approx(sigma_true, abs=1e-6)

    def test_round_trip_put(self):
        """Same for puts."""
        S, K, T, r, sigma_true = 100, 95, 0.5, 0.03, 0.3
        price = bsm_price(S, K, T, r, sigma_true, option_type="put")
        sigma_impl = implied_vol(price, S, K, T, r, option_type="put")
        assert sigma_impl is not None
        assert sigma_impl == pytest.approx(sigma_true, abs=1e-6)


class TestBlackModel:
    """Test Black (1976) model for futures options."""

    def test_known_value(self):
        """Basic sanity check."""
        price = black_price(F=100, K=100, T=1.0, r=0.05, sigma=0.2, option_type="call")
        assert price > 0
        assert price < 100

    def test_put_call_parity(self):
        """C - P = exp(-rT)(F - K)."""
        F, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
        call = black_price(F, K, T, r, sigma, "call")
        put = black_price(F, K, T, r, sigma, "put")
        assert call - put == pytest.approx(np.exp(-r * T) * (F - K), abs=1e-10)
