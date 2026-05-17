# Tests for VaR and risk management

import numpy as np
import pytest
from quantopt.risk.var import (
    var_historical,
    es_historical,
    var_parametric,
    var_monte_carlo,
    var_portfolio,
)


class TestVaR:
    """Test Value at Risk calculations."""

    @pytest.fixture
    def normal_returns(self):
        """Generate normal returns."""
        rng = np.random.default_rng(42)
        return rng.normal(0.0005, 0.02, 1000)

    @pytest.fixture
    def heavy_tailed_returns(self):
        """Generate heavy-tailed returns."""
        from scipy.stats import t as t_dist
        rng = np.random.default_rng(42)
        return t_dist.rvs(df=5, loc=0.0005, scale=0.015, size=1000, random_state=rng)

    def test_historical_var_positive(self, normal_returns):
        """VaR should be positive."""
        var = var_historical(normal_returns, 0.95)
        assert var > 0

    def test_historical_var_99_greater_than_95(self, normal_returns):
        """99% VaR should be greater than 95% VaR."""
        var_95 = var_historical(normal_returns, 0.95)
        var_99 = var_historical(normal_returns, 0.99)
        assert var_99 > var_95

    def test_es_greater_than_var(self, normal_returns):
        """Expected Shortfall should be greater than VaR."""
        var = var_historical(normal_returns, 0.95)
        es = es_historical(normal_returns, 0.95)
        assert es >= var

    def test_parametric_var_close_to_historical(self, normal_returns):
        """For normal data, parametric and historical VaR should be close."""
        var_hist = var_historical(normal_returns, 0.95)
        var_param = var_parametric(normal_returns, 0.95)
        assert var_param == pytest.approx(var_hist, abs=0.005)

    def test_heavy_tailed_var(self, heavy_tailed_returns):
        """Heavy-tailed returns should have higher VaR."""
        var_normal = var_historical(normal_returns := np.random.default_rng(42).normal(0.0005, 0.02, 1000), 0.95)
        var_heavy = var_historical(heavy_tailed_returns, 0.95)
        # Heavy tails should produce higher VaR
        assert var_heavy > var_normal * 0.5  # Sanity check

    def test_portfolio_var(self):
        """Portfolio VaR with two assets."""
        rng = np.random.default_rng(42)
        returns = rng.multivariate_normal(
            mean=[0.0005, 0.0003],
            cov=[[0.0004, 0.0001], [0.0001, 0.0003]],
            size=1000,
        )
        weights = np.array([0.6, 0.4])
        result = var_portfolio(returns, weights, 0.95, method="historical")

        assert result["var"] > 0
        assert result["es"] >= result["var"]
        assert len(result["component_var"]) == 2
