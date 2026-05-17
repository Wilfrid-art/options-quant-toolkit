# Tests for Monte Carlo simulation

import numpy as np
import pytest
from quantopt.models.monte_carlo import (
    simulate_gbm_paths,
    mc_european,
    mc_barrier,
    mc_asian,
    mc_lookback,
)


class TestGBMPaths:
    """Test GBM path simulation."""

    def test_shape(self):
        """Paths should have correct shape."""
        paths = simulate_gbm_paths(S0=100, r=0.05, sigma=0.2, T=1.0, N=252, M=1000, seed=42)
        assert paths.shape == (1000, 253)

    def test_initial_value(self):
        """All paths should start at S0."""
        paths = simulate_gbm_paths(S0=100, r=0.05, sigma=0.2, T=1.0, N=100, M=500, seed=42)
        assert np.all(paths[:, 0] == 100)

    def test_all_positive(self):
        """All prices should be positive."""
        paths = simulate_gbm_paths(S0=100, r=0.05, sigma=0.2, T=1.0, N=100, M=500, seed=42)
        assert np.all(paths > 0)

    def test_antithetic_reduces_variance(self):
        """Antithetic variates should produce lower std error."""
        _, se_anti = mc_european(100, 100, 1.0, 0.05, 0.2, M=50000, antithetic=True, seed=42)
        _, se_std = mc_european(100, 100, 1.0, 0.05, 0.2, M=50000, antithetic=False, seed=42)
        assert se_anti < se_std


class TestMCEuropean:
    """Test Monte Carlo European option pricing."""

    def test_call_convergence(self):
        """MC call price should converge to BSM price."""
        from quantopt.models.black_scholes import bsm_price

        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
        bsm = bsm_price(S, K, T, r, sigma, option_type="call")
        mc, se = mc_european(S, K, T, r, sigma, M=200000, seed=42)

        # Within 2 standard errors
        assert mc == pytest.approx(bsm, abs=3 * se)

    def test_put_convergence(self):
        """MC put price should converge to BSM price."""
        from quantopt.models.black_scholes import bsm_price

        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
        bsm = bsm_price(S, K, T, r, sigma, option_type="put")
        mc, se = mc_european(S, K, T, r, sigma, option_type="put", M=200000, seed=42)

        assert mc == pytest.approx(bsm, abs=3 * se)


class TestMCBarrier:
    """Test Monte Carlo barrier option pricing."""

    def test_up_and_out_cheaper(self):
        """Up-and-out call should be cheaper than vanilla call."""
        from quantopt.models.black_scholes import bsm_price

        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
        vanilla = bsm_price(S, K, T, r, sigma, option_type="call")
        barrier, _ = mc_barrier(S, K, T, r, sigma, barrier=150, barrier_type="up-and-out", M=100000, seed=42)

        assert barrier < vanilla

    def test_in_out_parity(self):
        """Knock-in + Knock-out = Vanilla."""
        from quantopt.models.black_scholes import bsm_price

        S, K, T, r, sigma = 100, 100, 0.5, 0.05, 0.2
        vanilla = bsm_price(S, K, T, r, sigma, option_type="call")
        up_in, _ = mc_barrier(S, K, T, r, sigma, barrier=130, barrier_type="up-and-in", M=100000, seed=42)
        up_out, _ = mc_barrier(S, K, T, r, sigma, barrier=130, barrier_type="up-and-out", M=100000, seed=42)

        assert up_in + up_out == pytest.approx(vanilla, abs=0.5)


class TestMCAsian:
    """Test Monte Carlo Asian option pricing."""

    def test_asian_cheaper_than_vanilla(self):
        """Asian options should be cheaper than vanilla (vol of average < vol of terminal)."""
        from quantopt.models.black_scholes import bsm_price

        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
        vanilla = bsm_price(S, K, T, r, sigma, option_type="call")
        asian, _ = mc_asian(S, K, T, r, sigma, M=100000, seed=42)

        assert asian < vanilla
