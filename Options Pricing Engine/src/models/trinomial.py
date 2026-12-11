"""Trinomial Tree Option Pricing Model

Uses a trinomial tree with up, middle, and down movements
for more accurate option pricing convergence.
"""

from typing import Tuple
import numpy as np


class TrinomialTree:
    """
    Trinomial tree option pricing model for European and American options.
    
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
        Number of steps in the trinomial tree (default: 100)
    lambda_param : float, optional
        Lambda parameter controlling tree shape (default: 1.0)
    """
    
    def __init__(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        q: float = 0.0,
        num_steps: int = 100,
        lambda_param: float = 1.0
    ):
        """Initialize trinomial tree model parameters."""
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.q = q
        self.num_steps = num_steps
        self.lambda_param = lambda_param
        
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
        """Setup trinomial tree parameters."""
        self.dt = self.T / self.num_steps
        
        # Up and down movement factors
        self.u = np.exp(self.lambda_param * self.sigma * np.sqrt(self.dt))
        self.d = 1.0 / self.u
        
        # Middle movement (no change)
        self.m = 1.0
        
        # Risk-neutral probabilities
        a = np.exp((self.r - self.q) * self.dt)
        self.p_u = ((a - self.d) ** 2 - (self.u - a) * (a - self.m)) / ((self.u - self.d) * (self.m - self.d))
        self.p_d = ((self.u - a) ** 2 - (a - self.d) * (self.u - self.m)) / ((self.u - self.d) * (self.u - self.m))
        self.p_m = 1.0 - self.p_u - self.p_d
        
        # Discount factor
        self.df = np.exp(-self.r * self.dt)
    
    def _build_stock_tree(self) -> np.ndarray:
        """Build stock price tree."""
        # Tree size: (2 * num_steps + 1) rows for all possible states
        stock_tree = np.zeros((2 * self.num_steps + 1, self.num_steps + 1))
        
        for t in range(self.num_steps + 1):
            for j in range(-t, t + 1):
                ups = (t + j) // 2
                downs = (t - j) // 2
                stock_tree[t + self.num_steps, t] = self.S * (self.u ** ups) * (self.d ** downs)
        
        return stock_tree
    
    def call_price(self) -> float:
        """Calculate European call option price using trinomial tree."""
        stock_tree = self._build_stock_tree()
        option_values = np.zeros((2 * self.num_steps + 1, self.num_steps + 1))
        
        # Initialize at maturity
        for j in range(-self.num_steps, self.num_steps + 1):
            option_values[j + self.num_steps, self.num_steps] = max(
                stock_tree[j + self.num_steps, self.num_steps] - self.K, 0
            )
        
        # Backward induction
        for t in range(self.num_steps - 1, -1, -1):
            for j in range(-t, t + 1):
                option_values[j + self.num_steps, t] = self.df * (
                    self.p_u * option_values[j + 1 + self.num_steps, t + 1] +
                    self.p_m * option_values[j + self.num_steps, t + 1] +
                    self.p_d * option_values[j - 1 + self.num_steps, t + 1]
                )
        
        return option_values[self.num_steps, 0]
    
    def put_price(self) -> float:
        """Calculate European put option price using trinomial tree."""
        stock_tree = self._build_stock_tree()
        option_values = np.zeros((2 * self.num_steps + 1, self.num_steps + 1))
        
        # Initialize at maturity
        for j in range(-self.num_steps, self.num_steps + 1):
            option_values[j + self.num_steps, self.num_steps] = max(
                self.K - stock_tree[j + self.num_steps, self.num_steps], 0
            )
        
        # Backward induction
        for t in range(self.num_steps - 1, -1, -1):
            for j in range(-t, t + 1):
                option_values[j + self.num_steps, t] = self.df * (
                    self.p_u * option_values[j + 1 + self.num_steps, t + 1] +
                    self.p_m * option_values[j + self.num_steps, t + 1] +
                    self.p_d * option_values[j - 1 + self.num_steps, t + 1]
                )
        
        return option_values[self.num_steps, 0]
    
    def call_put_prices(self) -> Tuple[float, float]:
        """Calculate both call and put prices."""
        return self.call_price(), self.put_price()
    
    def american_call_price(self) -> float:
        """Calculate American call option price."""
        stock_tree = self._build_stock_tree()
        option_values = np.zeros((2 * self.num_steps + 1, self.num_steps + 1))
        
        # Initialize at maturity
        for j in range(-self.num_steps, self.num_steps + 1):
            option_values[j + self.num_steps, self.num_steps] = max(
                stock_tree[j + self.num_steps, self.num_steps] - self.K, 0
            )
        
        # Backward induction with early exercise
        for t in range(self.num_steps - 1, -1, -1):
            for j in range(-t, t + 1):
                continuation_value = self.df * (
                    self.p_u * option_values[j + 1 + self.num_steps, t + 1] +
                    self.p_m * option_values[j + self.num_steps, t + 1] +
                    self.p_d * option_values[j - 1 + self.num_steps, t + 1]
                )
                intrinsic_value = stock_tree[j + self.num_steps, t] - self.K
                option_values[j + self.num_steps, t] = max(continuation_value, intrinsic_value)
        
        return option_values[self.num_steps, 0]
    
    def american_put_price(self) -> float:
        """Calculate American put option price."""
        stock_tree = self._build_stock_tree()
        option_values = np.zeros((2 * self.num_steps + 1, self.num_steps + 1))
        
        # Initialize at maturity
        for j in range(-self.num_steps, self.num_steps + 1):
            option_values[j + self.num_steps, self.num_steps] = max(
                self.K - stock_tree[j + self.num_steps, self.num_steps], 0
            )
        
        # Backward induction with early exercise
        for t in range(self.num_steps - 1, -1, -1):
            for j in range(-t, t + 1):
                continuation_value = self.df * (
                    self.p_u * option_values[j + 1 + self.num_steps, t + 1] +
                    self.p_m * option_values[j + self.num_steps, t + 1] +
                    self.p_d * option_values[j - 1 + self.num_steps, t + 1]
                )
                intrinsic_value = self.K - stock_tree[j + self.num_steps, t]
                option_values[j + self.num_steps, t] = max(continuation_value, intrinsic_value)
        
        return option_values[self.num_steps, 0]
