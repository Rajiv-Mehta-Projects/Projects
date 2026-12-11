"""Greeks Calculation Module

Calculates option Greeks (Delta, Gamma, Vega, Theta, Rho) using various methods.
"""

from typing import Dict
from src.models.black_scholes import BlackScholes


class GreeksCalculator:
    """
    Calculate option Greeks using Black-Scholes model.
    
    The Greeks measure the sensitivity of option prices to changes in underlying parameters:
    - Delta: sensitivity to stock price changes
    - Gamma: sensitivity of delta to stock price changes
    - Vega: sensitivity to volatility changes
    - Theta: sensitivity to time decay
    - Rho: sensitivity to interest rate changes
    """
    
    def __init__(self, S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0):
        """Initialize Greeks calculator with option parameters."""
        self.bs = BlackScholes(S=S, K=K, T=T, r=r, sigma=sigma, q=q)
    
    def call_delta(self) -> float:
        """Calculate call option delta."""
        return self.bs.call_delta()
    
    def put_delta(self) -> float:
        """Calculate put option delta."""
        return self.bs.put_delta()
    
    def gamma(self) -> float:
        """Calculate option gamma (same for calls and puts)."""
        return self.bs.gamma()
    
    def vega(self) -> float:
        """Calculate option vega (same for calls and puts)."""
        return self.bs.vega()
    
    def call_theta(self) -> float:
        """Calculate call option theta (daily)."""
        return self.bs.call_theta()
    
    def put_theta(self) -> float:
        """Calculate put option theta (daily)."""
        return self.bs.put_theta()
    
    def call_rho(self) -> float:
        """Calculate call option rho."""
        return self.bs.call_rho()
    
    def put_rho(self) -> float:
        """Calculate put option rho."""
        return self.bs.put_rho()
    
    def call_greeks(self) -> Dict[str, float]:
        """Calculate all Greeks for a call option."""
        return {
            'delta': self.call_delta(),
            'gamma': self.gamma(),
            'vega': self.vega(),
            'theta': self.call_theta(),
            'rho': self.call_rho()
        }
    
    def put_greeks(self) -> Dict[str, float]:
        """Calculate all Greeks for a put option."""
        return {
            'delta': self.put_delta(),
            'gamma': self.gamma(),
            'vega': self.vega(),
            'theta': self.put_theta(),
            'rho': self.put_rho()
        }
