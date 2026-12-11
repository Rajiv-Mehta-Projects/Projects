"""Black-Scholes Option Pricing Model

The Black-Scholes model is a closed-form solution for European-style options.
It provides analytical formulas for call and put option prices.
"""

from typing import Tuple
import numpy as np
from scipy.stats import norm


class BlackScholes:
    """
    Black-Scholes option pricing model for European options.
    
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
    sigma : float
        Volatility (annualized standard deviation)
    q : float, optional
        Continuous dividend yield (default: 0)
    """
    
    def __init__(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        q: float = 0.0
    ):
        """Initialize Black-Scholes model parameters."""
        self.S = S  # Current stock price
        self.K = K  # Strike price
        self.T = T  # Time to expiration
        self.r = r  # Risk-free rate
        self.sigma = sigma  # Volatility
        self.q = q  # Dividend yield
        
        self._validate_inputs()
    
    def _validate_inputs(self) -> None:
        """Validate input parameters."""
        if self.S <= 0:
            raise ValueError("Stock price must be positive")
        if self.K <= 0:
            raise ValueError("Strike price must be positive")
        if self.T <= 0:
            raise ValueError("Time to expiration must be positive")
        if self.sigma <= 0:
            raise ValueError("Volatility must be positive")
        if self.r < 0:
            raise ValueError("Risk-free rate cannot be negative")
        if self.q < 0:
            raise ValueError("Dividend yield cannot be negative")
    
    def _d1(self) -> float:
        """Calculate d1 from Black-Scholes formula."""
        numerator = np.log(self.S / self.K) + (self.r - self.q + 0.5 * self.sigma ** 2) * self.T
        denominator = self.sigma * np.sqrt(self.T)
        return numerator / denominator
    
    def _d2(self) -> float:
        """Calculate d2 from Black-Scholes formula."""
        return self._d1() - self.sigma * np.sqrt(self.T)
    
    def call_price(self) -> float:
        """Calculate European call option price."""
        d1 = self._d1()
        d2 = self._d2()
        
        call = (
            self.S * np.exp(-self.q * self.T) * norm.cdf(d1) -
            self.K * np.exp(-self.r * self.T) * norm.cdf(d2)
        )
        return call
    
    def put_price(self) -> float:
        """Calculate European put option price."""
        d1 = self._d1()
        d2 = self._d2()
        
        put = (
            self.K * np.exp(-self.r * self.T) * norm.cdf(-d2) -
            self.S * np.exp(-self.q * self.T) * norm.cdf(-d1)
        )
        return put
    
    def call_put_prices(self) -> Tuple[float, float]:
        """Calculate both call and put prices simultaneously."""
        return self.call_price(), self.put_price()
    
    def call_delta(self) -> float:
        """Calculate call option delta."""
        d1 = self._d1()
        return np.exp(-self.q * self.T) * norm.cdf(d1)
    
    def put_delta(self) -> float:
        """Calculate put option delta."""
        d1 = self._d1()
        return -np.exp(-self.q * self.T) * norm.cdf(-d1)
    
    def gamma(self) -> float:
        """Calculate option gamma (same for calls and puts)."""
        d1 = self._d1()
        return (
            np.exp(-self.q * self.T) * norm.pdf(d1) /
            (self.S * self.sigma * np.sqrt(self.T))
        )
    
    def vega(self) -> float:
        """Calculate option vega (same for calls and puts)."""
        d1 = self._d1()
        return self.S * np.exp(-self.q * self.T) * norm.pdf(d1) * np.sqrt(self.T)
    
    def call_theta(self) -> float:
        """Calculate call option theta (daily)."""
        d1 = self._d1()
        d2 = self._d2()
        
        term1 = -self.S * np.exp(-self.q * self.T) * norm.pdf(d1) * self.sigma / (2 * np.sqrt(self.T))
        term2 = self.q * self.S * np.exp(-self.q * self.T) * norm.cdf(d1)
        term3 = -self.r * self.K * np.exp(-self.r * self.T) * norm.cdf(d2)
        
        return (term1 + term2 + term3) / 365
    
    def put_theta(self) -> float:
        """Calculate put option theta (daily)."""
        d1 = self._d1()
        d2 = self._d2()
        
        term1 = -self.S * np.exp(-self.q * self.T) * norm.pdf(d1) * self.sigma / (2 * np.sqrt(self.T))
        term2 = -self.q * self.S * np.exp(-self.q * self.T) * norm.cdf(-d1)
        term3 = self.r * self.K * np.exp(-self.r * self.T) * norm.cdf(-d2)
        
        return (term1 + term2 + term3) / 365
    
    def call_rho(self) -> float:
        """Calculate call option rho."""
        d2 = self._d2()
        return self.K * self.T * np.exp(-self.r * self.T) * norm.cdf(d2)
    
    def put_rho(self) -> float:
        """Calculate put option rho."""
        d2 = self._d2()
        return -self.K * self.T * np.exp(-self.r * self.T) * norm.cdf(-d2)
