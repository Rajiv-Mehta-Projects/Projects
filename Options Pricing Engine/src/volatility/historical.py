"""Historical Volatility Estimation"""

from typing import Union, List
import numpy as np


class HistoricalVolatility:
    """
    Calculate historical volatility from price data.
    
    Parameters:
    -----------
    prices : array-like
        Historical price data
    periods : int, optional
        Number of trading days per year (default: 252)
    """
    
    def __init__(self, prices: Union[List[float], np.ndarray], periods: int = 252):
        """Initialize historical volatility calculator."""
        self.prices = np.asarray(prices)
        self.periods = periods
        
        if len(self.prices) < 2:
            raise ValueError("At least 2 prices required to calculate volatility")
    
    def log_returns(self) -> np.ndarray:
        """Calculate log returns from prices."""
        return np.log(self.prices[1:] / self.prices[:-1])
    
    def calculate(self) -> float:
        """Calculate historical volatility (annualized)."""
        returns = self.log_returns()
        daily_std = np.std(returns, ddof=1)
        annual_vol = daily_std * np.sqrt(self.periods)
        return annual_vol
    
    def rolling_volatility(self, window: int) -> np.ndarray:
        """
        Calculate rolling volatility.
        
        Parameters:
        -----------
        window : int
            Rolling window size (in trading days)
        
        Returns:
        --------
        rolling_vol : np.ndarray
            Rolling volatility values (annualized)
        """
        returns = self.log_returns()
        rolling_vol = np.zeros(len(returns) - window + 1)
        
        for i in range(len(rolling_vol)):
            daily_std = np.std(returns[i:i + window], ddof=1)
            rolling_vol[i] = daily_std * np.sqrt(self.periods)
        
        return rolling_vol
    
    def ewma_volatility(self, alpha: float = 0.06) -> np.ndarray:
        """
        Calculate exponentially weighted moving average (EWMA) volatility.
        
        Parameters:
        -----------
        alpha : float
            Decay factor (default: 0.06, standard for daily data)
        
        Returns:
        --------
        ewma_vol : np.ndarray
            EWMA volatility values (annualized)
        """
        returns = self.log_returns()
        squared_returns = returns ** 2
        
        variance = np.zeros(len(squared_returns))
        variance[0] = np.mean(squared_returns)
        
        for i in range(1, len(variance)):
            variance[i] = alpha * squared_returns[i - 1] + (1 - alpha) * variance[i - 1]
        
        daily_vol = np.sqrt(variance)
        annual_vol = daily_vol * np.sqrt(self.periods)
        
        return annual_vol
