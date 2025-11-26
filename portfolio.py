import numpy as np
import scipy.optimize as sco
from typing import Tuple, Dict

class PortfolioOptimizer:
    """
    Handles portfolio optimization calculations.
    """
    
    @staticmethod
    def get_portfolio_performance(weights: np.ndarray, mean_returns: np.ndarray, cov_matrix: np.ndarray, risk_free_rate: float) -> Tuple[float, float, float]:
        """
        Calculates portfolio return, volatility, and Sharpe ratio.
        """
        weights = np.array(weights)
        port_return = np.sum(mean_returns * weights)
        port_volatility = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        sharpe_ratio = (port_return - risk_free_rate) / port_volatility
        return port_return, port_volatility, sharpe_ratio

    @staticmethod
    def neg_sharpe_ratio(weights: np.ndarray, mean_returns: np.ndarray, cov_matrix: np.ndarray, risk_free_rate: float) -> float:
        """
        Objective function to minimize (negative Sharpe Ratio).
        """
        p_ret, p_vol, p_sr = PortfolioOptimizer.get_portfolio_performance(weights, mean_returns, cov_matrix, risk_free_rate)
        return -p_sr

    @staticmethod
    def optimize_portfolio(mean_returns: np.ndarray, cov_matrix: np.ndarray, risk_free_rate: float) -> sco.OptimizeResult:
        """
        Performs Mean-Variance Optimization.
        """
        num_assets = len(mean_returns)
        args = (mean_returns, cov_matrix, risk_free_rate)
        
        # Constraints: Sum of weights = 1
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        
        # Bounds: 0 <= weight <= 1
        bounds = tuple((0.0, 1.0) for asset in range(num_assets))
        
        # Initial Guess: Equal distribution
        init_guess = num_assets * [1. / num_assets,]
        
        result = sco.minimize(PortfolioOptimizer.neg_sharpe_ratio, init_guess, args=args,
                              method='SLSQP', bounds=bounds, constraints=constraints)
        
        return result
