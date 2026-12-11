"""Implied Volatility Estimation"""

from typing import Tuple
import numpy as np
from scipy.optimize import brentq
from src.models.black_scholes import BlackScholes


class ImpliedVolatility:
    """
    Calculate implied volatility from option market prices.
    
    Parameters:
    -----------
    S : float
        Current stock price
    K : float
        Strike price
    T : float
        Time to expiration (in years)
    r : float
        Risk-free interest rate (annualized)
    market_price : float
        Observed option market price
    q : float, optional
        Continuous dividend yield (default: 0)
    option_type : str, optional
        'call' or 'put' (default: 'call')
    """
    
    def __init__(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        market_price: float,
        q: float = 0.0,
        option_type: str = 'call'
    ):
        """Initialize implied volatility calculator."""
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.market_price = market_price
        self.q = q
        self.option_type = option_type.lower()
        
        if self.option_type not in ['call', 'put']:
            raise ValueError("option_type must be 'call' or 'put'")
        
        self._validate_inputs()
    
    def _validate_inputs(self) -> None:
        """Validate input parameters."""
        if self.S <= 0:
            raise ValueError("Stock price must be positive")
        if self.K <= 0:
            raise ValueError("Strike price must be positive")
        if self.T <= 0:
            raise ValueError("Time to expiration must be positive")
        if self.market_price <= 0:
            raise ValueError("Market price must be positive")
    
    def _price_difference(self, sigma: float) -> float:
        """Calculate difference between model and market price."""
        bs = BlackScholes(S=self.S, K=self.K, T=self.T, r=self.r, sigma=sigma, q=self.q)
        
        if self.option_type == 'call':
            model_price = bs.call_price()
        else:
            model_price = bs.put_price()
        
        return model_price - self.market_price
    
    def calculate(
        self,
        initial_guess: float = 0.2,
        bounds: Tuple[float, float] = (0.001, 2.0)
    ) -> float:
        """
        Calculate implied volatility using Brent's method.
        
        Parameters:
        -----------
        initial_guess : float
            Initial volatility guess (default: 0.2)
        bounds : tuple
            (lower, upper) bounds for volatility search
        
        Returns:
        --------
        implied_vol : float
            Implied volatility (annualized)
        """
        try:
            # Use Brent's method to find the root
            implied_vol = brentq(
                self._price_difference,
                bounds[0],
                bounds[1],
                xtol=1e-6
            )
            return implied_vol
        except ValueError:
            # If bounds don't bracket the root, use initial guess
            # This can happen if the market price is inconsistent with inputs
            raise ValueError(
                f"Cannot find implied volatility. Market price may be inconsistent. "
                f"Try different bounds or check inputs."
            )
    
    def vega(self, sigma: float = None) -> float:
        """
        Calculate vega at a given volatility.
        Useful for Newton-Raphson method optimization.
        
        Parameters:
        -----------
        sigma : float, optional
            Volatility level (default: use initial guess of 0.2)
        
        Returns:
        --------
        vega : float
            Vega value (price change per 1% volatility change)
        """
        if sigma is None:
            sigma = 0.2
        
        bs = BlackScholes(S=self.S, K=self.K, T=self.T, r=self.r, sigma=sigma, q=self.q)
        return bs.vega()
