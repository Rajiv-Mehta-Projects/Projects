"""Stochastic Volatility Models"""

import numpy as np


class StochasticVolatility:
    """
    Heston stochastic volatility model for more realistic option pricing.
    
    The Heston model allows volatility to follow its own stochastic process,
    capturing volatility smile/skew observed in market option prices.
    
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
    v0 : float
        Initial volatility (variance)
    kappa : float
        Mean reversion speed
    theta : float
        Long-term mean variance
    sigma_v : float
        Volatility of volatility
    rho : float
        Correlation between stock and volatility
    q : float, optional
        Continuous dividend yield (default: 0)
    """
    
    def __init__(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        v0: float,
        kappa: float,
        theta: float,
        sigma_v: float,
        rho: float,
        q: float = 0.0
    ):
        """Initialize Heston stochastic volatility model."""
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.v0 = v0
        self.kappa = kappa
        self.theta = theta
        self.sigma_v = sigma_v
        self.rho = rho
        self.q = q
        
        self._validate_inputs()
    
    def _validate_inputs(self) -> None:
        """Validate input parameters."""
        if self.S <= 0:
            raise ValueError("Stock price must be positive")
        if self.K <= 0:
            raise ValueError("Strike price must be positive")
        if self.T <= 0:
            raise ValueError("Time to expiration must be positive")
        if self.v0 <= 0:
            raise ValueError("Initial volatility must be positive")
        if self.kappa < 0:
            raise ValueError("Mean reversion speed cannot be negative")
        if self.theta <= 0:
            raise ValueError("Long-term mean variance must be positive")
        if self.sigma_v < 0:
            raise ValueError("Volatility of volatility cannot be negative")
        if abs(self.rho) > 1:
            raise ValueError("Correlation must be between -1 and 1")
    
    def monte_carlo_simulation(
        self,
        num_simulations: int = 10000,
        num_steps: int = 100,
        seed: int = None
    ) -> np.ndarray:
        """
        Simulate stock price paths using Euler discretization of Heston model.
        
        Parameters:
        -----------
        num_simulations : int
            Number of paths to simulate
        num_steps : int
            Number of time steps
        seed : int, optional
            Random seed for reproducibility
        
        Returns:
        --------
        paths : np.ndarray
            Simulated stock price paths (num_simulations x num_steps+1)
        """
        if seed is not None:
            np.random.seed(seed)
        
        dt = self.T / num_steps
        
        # Initialize paths
        S_paths = np.zeros((num_simulations, num_steps + 1))
        v_paths = np.zeros((num_simulations, num_steps + 1))
        
        S_paths[:, 0] = self.S
        v_paths[:, 0] = self.v0
        
        # Generate correlated random numbers
        # Using Cholesky decomposition
        for step in range(num_steps):
            # Independent normal random variables
            Z1 = np.random.standard_normal(num_simulations)
            Z2 = np.random.standard_normal(num_simulations)
            
            # Correlated Z2 using Cholesky decomposition
            Z2_corr = self.rho * Z1 + np.sqrt(1 - self.rho ** 2) * Z2
            
            # Volatility process (variance)
            v_paths[:, step + 1] = np.maximum(
                v_paths[:, step] + 
                self.kappa * (self.theta - v_paths[:, step]) * dt +
                self.sigma_v * np.sqrt(np.maximum(v_paths[:, step], 0)) * np.sqrt(dt) * Z2_corr,
                0
            )
            
            # Stock price process
            S_paths[:, step + 1] = S_paths[:, step] * np.exp(
                (self.r - self.q - 0.5 * v_paths[:, step]) * dt +
                np.sqrt(np.maximum(v_paths[:, step], 0)) * np.sqrt(dt) * Z1
            )
        
        return S_paths
    
    def call_price(
        self,
        num_simulations: int = 10000,
        num_steps: int = 100
    ) -> float:
        """
        Calculate European call option price using Monte Carlo simulation.
        
        Parameters:
        -----------
        num_simulations : int
            Number of simulations
        num_steps : int
            Number of time steps
        
        Returns:
        --------
        call_price : float
            Estimated call option price
        """
        paths = self.monte_carlo_simulation(num_simulations, num_steps)
        final_prices = paths[:, -1]
        
        payoffs = np.maximum(final_prices - self.K, 0)
        discounted_payoffs = payoffs * np.exp(-self.r * self.T)
        
        return np.mean(discounted_payoffs)
    
    def put_price(
        self,
        num_simulations: int = 10000,
        num_steps: int = 100
    ) -> float:
        """
        Calculate European put option price using Monte Carlo simulation.
        
        Parameters:
        -----------
        num_simulations : int
            Number of simulations
        num_steps : int
            Number of time steps
        
        Returns:
        --------
        put_price : float
            Estimated put option price
        """
        paths = self.monte_carlo_simulation(num_simulations, num_steps)
        final_prices = paths[:, -1]
        
        payoffs = np.maximum(self.K - final_prices, 0)
        discounted_payoffs = payoffs * np.exp(-self.r * self.T)
        
        return np.mean(discounted_payoffs)
