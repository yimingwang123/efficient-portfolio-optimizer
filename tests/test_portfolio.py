import pytest
import numpy as np
import pandas as pd
from portfolio import PortfolioOptimizer

def test_get_portfolio_performance():
    weights = np.array([0.5, 0.5])
    mean_returns = np.array([0.1, 0.2])
    cov_matrix = np.array([[0.04, 0.0], [0.0, 0.09]])
    risk_free_rate = 0.0
    
    # Expected Return: 0.5*0.1 + 0.5*0.2 = 0.15
    # Expected Volatility: sqrt(0.5^2 * 0.04 + 0.5^2 * 0.09) = sqrt(0.01 + 0.0225) = sqrt(0.0325) approx 0.180277
    
    ret, vol, sharpe = PortfolioOptimizer.get_portfolio_performance(weights, mean_returns, cov_matrix, risk_free_rate)
    
    assert np.isclose(ret, 0.15)
    assert np.isclose(vol, np.sqrt(0.0325))
    assert np.isclose(sharpe, 0.15 / np.sqrt(0.0325))

def test_optimize_portfolio():
    # Simple case where one asset clearly dominates
    mean_returns = np.array([0.1, 0.05])
    cov_matrix = np.array([[0.01, 0.0], [0.0, 0.01]])
    risk_free_rate = 0.0
    
    result = PortfolioOptimizer.optimize_portfolio(mean_returns, cov_matrix, risk_free_rate)
    
    assert result.success
    # We expect higher weight on the first asset because it has higher return for same risk
    assert result.x[0] > result.x[1]
    assert np.isclose(np.sum(result.x), 1.0)

def test_optimize_portfolio_equal():
    # Case where assets are identical
    mean_returns = np.array([0.1, 0.1])
    cov_matrix = np.array([[0.01, 0.0], [0.0, 0.01]])
    risk_free_rate = 0.0
    
    result = PortfolioOptimizer.optimize_portfolio(mean_returns, cov_matrix, risk_free_rate)
    
    assert result.success
    assert np.isclose(result.x[0], 0.5, atol=0.01)
    assert np.isclose(result.x[1], 0.5, atol=0.01)
