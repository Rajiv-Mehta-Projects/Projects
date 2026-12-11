"""Binomial Tree Option Pricing Model

Uses a binomial tree to model stock price movements and 
calculate option prices through backward induction.
"""

from typing import Tuple
import numpy as np


class BinomialTree:
    """
    Binomial tree option pricing model for European and American options.
    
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
    num_steps : int, optional
        Number of steps in the binomial tree (default: 100)
    """
    
    def __init__(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        q: float = 0.0,
        num_steps: int = 100
    ):
        """Initialize binomial tree model parameters."""
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.q = q
        self.num_steps = num_steps
        
        self._validate_inputs()
        self._setup_tree()
    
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
        if self.num_steps <= 0:
            raise ValueError("Number of steps must be positive")
    
    def _setup_tree(self) -> None:
        """Setup binomial tree parameters."""
        self.dt = self.T / self.num_steps
        
        # Up and down movement factors
        self.u = np.exp(self.sigma * np.sqrt(self.dt))
        self.d = 1.0 / self.u
        
        # Risk-neutral probability
        self.p = (np.exp((self.r - self.q) * self.dt) - self.d) / (self.u - self.d)
        
        # Discount factor
        self.df = np.exp(-self.r * self.dt)
    
    def _build_stock_tree(self) -> np.ndarray:
        """Build stock price tree."""
        stock_tree = np.zeros((self.num_steps + 1, self.num_steps + 1))
        
        for j in range(self.num_steps + 1):
            stock_tree[j, j] = self.S * (self.u ** (self.num_steps - j)) * (self.d ** j)
        
        return stock_tree
    
    def call_price(self) -> float:
        """Calculate European call option price using binomial tree."""
        stock_tree = self._build_stock_tree()
        
        # Initialize option values at maturity
        option_values = np.maximum(stock_tree[self.num_steps, :] - self.K, 0)
        
        # Backward induction
        for t in range(self.num_steps - 1, -1, -1):
            for j in range(t + 1):
                option_values[j] = self.df * (
                    self.p * option_values[j] + (1 - self.p) * option_values[j + 1]
                )
        
        return option_values[0]
    
    def put_price(self) -> float:
        """Calculate European put option price using binomial tree."""
        stock_tree = self._build_stock_tree()
        
        # Initialize option values at maturity
        option_values = np.maximum(self.K - stock_tree[self.num_steps, :], 0)
        
        # Backward induction
        for t in range(self.num_steps - 1, -1, -1):
            for j in range(t + 1):
                option_values[j] = self.df * (
                    self.p * option_values[j] + (1 - self.p) * option_values[j + 1]
                )
        
        return option_values[0]
    
    def call_put_prices(self) -> Tuple[float, float]:
        """Calculate both call and put prices."""
        return self.call_price(), self.put_price()
    
    def american_call_price(self) -> float:
        """Calculate American call option price."""
        stock_tree = self._build_stock_tree()
        
        # Initialize option values at maturity
        option_values = np.maximum(stock_tree[self.num_steps, :] - self.K, 0)
        
        # Backward induction with early exercise
        for t in range(self.num_steps - 1, -1, -1):
            for j in range(t + 1):
                # Option value from continuation
                continuation_value = self.df * (
                    self.p * option_values[j] + (1 - self.p) * option_values[j + 1]
                )
                # Intrinsic value at this node
                intrinsic_value = stock_tree[t, j] - self.K
                # American call: take maximum
                option_values[j] = max(continuation_value, intrinsic_value)
        
        return option_values[0]
    
    def american_put_price(self) -> float:
        """Calculate American put option price."""
        stock_tree = self._build_stock_tree()
        
        # Initialize option values at maturity
        option_values = np.maximum(self.K - stock_tree[self.num_steps, :], 0)
        
        # Backward induction with early exercise
        for t in range(self.num_steps - 1, -1, -1):
            for j in range(t + 1):
                # Option value from continuation
                continuation_value = self.df * (
                    self.p * option_values[j] + (1 - self.p) * option_values[j + 1]
                )
                # Intrinsic value at this node
                intrinsic_value = self.K - stock_tree[t, j]
                # American put: take maximum
                option_values[j] = max(continuation_value, intrinsic_value)
        
        return option_values[0]
