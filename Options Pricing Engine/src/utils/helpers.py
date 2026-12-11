"""Helper Functions"""

from typing import Dict, Tuple
from src.models.black_scholes import BlackScholes
from src.models.monte_carlo import MonteCarlo
from src.models.binomial import BinomialTree
from src.models.trinomial import TrinomialTree


def validate_option_params(S: float, K: float, T: float, r: float, sigma: float) -> bool:
    """
    Validate option pricing parameters.
    
    Parameters:
    -----------
    S : float
        Stock price
    K : float
        Strike price
    T : float
        Time to expiration
    r : float
        Risk-free rate
    sigma : float
        Volatility
    
    Returns:
    --------
    bool
        True if all parameters are valid
    
    Raises:
    -------
    ValueError
        If any parameter is invalid
    """
    if S <= 0:
        raise ValueError("Stock price must be positive")
    if K <= 0:
        raise ValueError("Strike price must be positive")
    if T <= 0:
        raise ValueError("Time to expiration must be positive")
    if r < 0:
        raise ValueError("Risk-free rate cannot be negative")
    if sigma <= 0:
        raise ValueError("Volatility must be positive")
    
    return True


def compare_pricing_models(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = 'call',
    q: float = 0.0,
    num_steps: int = 100,
    num_simulations: int = 100000
) -> Dict[str, float]:
    """
    Compare prices from different pricing models.
    
    Parameters:
    -----------
    S : float
        Stock price
    K : float
        Strike price
    T : float
        Time to expiration
    r : float
        Risk-free rate
    sigma : float
        Volatility
    option_type : str
        'call' or 'put'
    q : float
        Dividend yield
    num_steps : int
        Steps for tree models
    num_simulations : int
        Simulations for Monte Carlo
    
    Returns:
    --------
    dict
        Dictionary with prices from each model
    """
    validate_option_params(S, K, T, r, sigma)
    
    prices = {}
    
    # Black-Scholes
    bs = BlackScholes(S=S, K=K, T=T, r=r, sigma=sigma, q=q)
    if option_type.lower() == 'call':
        prices['Black-Scholes'] = bs.call_price()
    else:
        prices['Black-Scholes'] = bs.put_price()
    
    # Binomial
    binomial = BinomialTree(S=S, K=K, T=T, r=r, sigma=sigma, q=q, num_steps=num_steps)
    if option_type.lower() == 'call':
        prices['Binomial'] = binomial.call_price()
    else:
        prices['Binomial'] = binomial.put_price()
    
    # Trinomial
    trinomial = TrinomialTree(S=S, K=K, T=T, r=r, sigma=sigma, q=q, num_steps=num_steps)
    if option_type.lower() == 'call':
        prices['Trinomial'] = trinomial.call_price()
    else:
        prices['Trinomial'] = trinomial.put_price()
    
    # Monte Carlo
    mc = MonteCarlo(S=S, K=K, T=T, r=r, sigma=sigma, q=q, 
                   num_simulations=num_simulations, num_steps=num_steps)
    if option_type.lower() == 'call':
        mc_price, mc_error = mc.call_price()
    else:
        mc_price, mc_error = mc.put_price()
    
    prices['Monte Carlo'] = mc_price
    prices['MC Std Error'] = mc_error
    
    return prices


def calculate_moneyness(S: float, K: float) -> float:
    """Calculate option moneyness (S/K)."""
    return S / K


def calculate_intrinsic_value(S: float, K: float, option_type: str = 'call') -> float:
    """Calculate option intrinsic value."""
    if option_type.lower() == 'call':
        return max(S - K, 0)
    elif option_type.lower() == 'put':
        return max(K - S, 0)
    else:
        raise ValueError("option_type must be 'call' or 'put'")
