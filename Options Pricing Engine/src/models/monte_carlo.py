"""Monte Carlo Option Pricing Model

Simulates stock price paths using geometric Brownian motion
and calculates option prices through simulation averaging.
"""

from typing import Tuple
import numpy as np


class MonteCarlo:
    """
    Monte Carlo option pricing model for European options.
    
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
    num_simulations : int, optional
        Number of Monte Carlo simulations (default: 100000)
    num_steps : int, optional
        Number of time steps per simulation (default: 100)
    seed : int, optional
        Random seed for reproducibility (default: None)
    """
    
    def __init__(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        q: float = 0.0,
        num_simulations: int = 100000,
        num_steps: int = 100,
        seed: int = None
    ):
        """Initialize Monte Carlo model parameters."""
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.q = q
        self.num_simulations = num_simulations
        self.num_steps = num_steps
        
        if seed is not None:
            np.random.seed(seed)
        
        self._validate_inputs()
        self._simulate_paths()
    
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
        if self.num_simulations <= 0:
            raise ValueError("Number of simulations must be positive")
        if self.num_steps <= 0:
            raise ValueError("Number of steps must be positive")
    
    def _simulate_paths(self) -> None:
        """Simulate stock price paths using geometric Brownian motion."""
        dt = self.T / self.num_steps
        
        # Initialize paths array
        self.paths = np.zeros((self.num_simulations, self.num_steps + 1))
        self.paths[:, 0] = self.S
        
        # Generate random numbers
        random_numbers = np.random.standard_normal((self.num_simulations, self.num_steps))
        
        # Simulate paths
        for t in range(1, self.num_steps + 1):
            drift = (self.r - self.q - 0.5 * self.sigma ** 2) * dt
            diffusion = self.sigma * np.sqrt(dt) * random_numbers[:, t - 1]
            self.paths[:, t] = self.paths[:, t - 1] * np.exp(drift + diffusion)
    
    def final_prices(self) -> np.ndarray:
        """Get final stock prices from all simulations."""
        return self.paths[:, -1]
    
    def call_price(self) -> Tuple[float, float]:
        """
        Calculate European call option price using Monte Carlo.
        
        Returns:
        --------
        price : float
            Estimated call option price
        std_error : float
            Standard error of the estimate
        """
        final_prices = self.final_prices()
        payoffs = np.maximum(final_prices - self.K, 0)
        discounted_payoffs = payoffs * np.exp(-self.r * self.T)
        
        price = np.mean(discounted_payoffs)
        std_error = np.std(discounted_payoffs) / np.sqrt(self.num_simulations)
        
        return price, std_error
    
    def put_price(self) -> Tuple[float, float]:
        """
        Calculate European put option price using Monte Carlo.
        
        Returns:
        --------
        price : float
            Estimated put option price
        std_error : float
            Standard error of the estimate
        """
        final_prices = self.final_prices()
        payoffs = np.maximum(self.K - final_prices, 0)
        discounted_payoffs = payoffs * np.exp(-self.r * self.T)
        
        price = np.mean(discounted_payoffs)
        std_error = np.std(discounted_payoffs) / np.sqrt(self.num_simulations)
        
        return price, std_error
    
    def call_put_prices(self) -> Tuple[float, float, float, float]:
        """
        Calculate both call and put prices with standard errors.
        
        Returns:
        --------
        call_price : float
        call_std_error : float
        put_price : float
        put_std_error : float
        """
        call_p, call_se = self.call_price()
        put_p, put_se = self.put_price()
        return call_p, call_se, put_p, put_se
