# Tests for Greeks

import numpy as np
import pytest
from quantopt.greeks.analytical import delta, gamma, theta, vega, rho, all_greeks
from quantopt.greeks.numerical import numerical_delta, numerical_gamma, numerical_vega


class TestGreeks:
    """Test analytical Greeks against numerical approximations."""

    S, K, T, r, sigma, q = 100, 100, 1.0, 0.05, 0.2, 0.0

    def test_delta_call_range(self):
        """Call delta should be between 0 and 1."""
        d = delta(self.S, self.K, self.T, self.r, self.sigma, self.q, "call")
        assert 0 < d < 1

    def test_delta_put_range(self):
        """Put delta should be between -1 and 0."""
        d = delta(self.S, self.K, self.T, self.r, self.sigma, self.q, "put")
        assert -1 < d < 0

    def test_delta_put_call_relation(self):
        """Call delta - Put delta = exp(-qT)."""
        d_call = delta(self.S, self.K, self.T, self.r, self.sigma, self.q, "call")
        d_put = delta(self.S, self.K, self.T, self.r, self.sigma, self.q, "put")
        assert d_call - d_put == pytest.approx(np.exp(-self.q * self.T), abs=1e-10)

    def test_gamma_positive(self):
        """Gamma should be positive."""
        g = gamma(self.S, self.K, self.T, self.r, self.sigma, self.q)
        assert g > 0

    def test_vega_positive(self):
        """Vega should be positive."""
        v = vega(self.S, self.K, self.T, self.r, self.sigma, self.q)
        assert v > 0

    def test_theta_call_negative(self):
        """Call theta should typically be negative (time decay)."""
        t = theta(self.S, self.K, self.T, self.r, self.sigma, self.q, "call")
        assert t < 0

    def test_analytical_vs_numerical_delta(self):
        """Analytical delta should match numerical delta."""
        from quantopt.models.black_scholes import bsm_price

        def price_func(S, **kw):
            return bsm_price(S, self.K, self.T, self.r, self.sigma, self.q, "call")

        analytical = delta(self.S, self.K, self.T, self.r, self.sigma, self.q, "call")
        numerical = numerical_delta(price_func, self.S)
        assert analytical == pytest.approx(numerical, abs=1e-4)

    def test_analytical_vs_numerical_gamma(self):
        """Analytical gamma should match numerical gamma."""
        from quantopt.models.black_scholes import bsm_price

        def price_func(S, **kw):
            return bsm_price(S, self.K, self.T, self.r, self.sigma, self.q, "call")

        analytical = gamma(self.S, self.K, self.T, self.r, self.sigma, self.q)
        numerical = numerical_gamma(price_func, self.S)
        assert analytical == pytest.approx(numerical, abs=1e-4)

    def test_all_greeks_returns_dict(self):
        """all_greeks should return a dict with all 5 Greeks."""
        result = all_greeks(self.S, self.K, self.T, self.r, self.sigma, self.q, "call")
        assert set(result.keys()) == {"delta", "gamma", "theta", "vega", "rho"}
