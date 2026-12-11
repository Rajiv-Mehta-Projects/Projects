"""Greeks Visualization"""

from typing import Tuple
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from src.models.black_scholes import BlackScholes


class GreeksPlotter:
    """
    Visualize Greeks across different parameter ranges.
    """
    
    def __init__(self, S: float, K: float, r: float, sigma: float, T: float, q: float = 0.0):
        """Initialize Greeks plotter."""
        self.S = S
        self.K = K
        self.r = r
        self.sigma = sigma
        self.T = T
        self.q = q
    
    def plot_delta(
        self,
        option_type: str = 'call',
        S_range: Tuple[float, float] = None,
        figsize: Tuple[int, int] = (10, 6)
    ) -> None:
        """Plot delta across stock prices."""
        if S_range is None:
            S_range = (self.S * 0.7, self.S * 1.3)
        
        stock_prices = np.linspace(S_range[0], S_range[1], 100)
        deltas = []
        
        for S in stock_prices:
            bs = BlackScholes(S=S, K=self.K, T=self.T, r=self.r, sigma=self.sigma, q=self.q)
            if option_type.lower() == 'call':
                deltas.append(bs.call_delta())
            else:
                deltas.append(bs.put_delta())
        
        plt.figure(figsize=figsize)
        plt.plot(stock_prices, deltas, 'b-', linewidth=2)
        plt.axvline(x=self.K, color='r', linestyle='--', label=f'Strike: ${self.K}')
        plt.xlabel('Stock Price ($)', fontsize=12)
        plt.ylabel('Delta', fontsize=12)
        plt.title(f'{option_type.upper()} Delta vs Stock Price', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()
    
    def plot_gamma(
        self,
        S_range: Tuple[float, float] = None,
        figsize: Tuple[int, int] = (10, 6)
    ) -> None:
        """Plot gamma across stock prices."""
        if S_range is None:
            S_range = (self.S * 0.7, self.S * 1.3)
        
        stock_prices = np.linspace(S_range[0], S_range[1], 100)
        gammas = []
        
        for S in stock_prices:
            bs = BlackScholes(S=S, K=self.K, T=self.T, r=self.r, sigma=self.sigma, q=self.q)
            gammas.append(bs.gamma())
        
        plt.figure(figsize=figsize)
        plt.plot(stock_prices, gammas, 'g-', linewidth=2)
        plt.axvline(x=self.K, color='r', linestyle='--', label=f'Strike: ${self.K}')
        plt.xlabel('Stock Price ($)', fontsize=12)
        plt.ylabel('Gamma', fontsize=12)
        plt.title('Gamma vs Stock Price', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()
    
    def plot_vega(
        self,
        S_range: Tuple[float, float] = None,
        figsize: Tuple[int, int] = (10, 6)
    ) -> None:
        """Plot vega across stock prices."""
        if S_range is None:
            S_range = (self.S * 0.7, self.S * 1.3)
        
        stock_prices = np.linspace(S_range[0], S_range[1], 100)
        vegas = []
        
        for S in stock_prices:
            bs = BlackScholes(S=S, K=self.K, T=self.T, r=self.r, sigma=self.sigma, q=self.q)
            vegas.append(bs.vega())
        
        plt.figure(figsize=figsize)
        plt.plot(stock_prices, vegas, 'm-', linewidth=2)
        plt.axvline(x=self.K, color='r', linestyle='--', label=f'Strike: ${self.K}')
        plt.xlabel('Stock Price ($)', fontsize=12)
        plt.ylabel('Vega', fontsize=12)
        plt.title('Vega vs Stock Price', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()
    
    def plot_greeks_surface(
        self,
        greek: str = 'delta',
        option_type: str = 'call',
        S_range: Tuple[float, float] = None,
        sigma_range: Tuple[float, float] = None,
        figsize: Tuple[int, int] = (12, 8)
    ) -> None:
        """
        Plot 3D surface of a Greek across stock prices and volatility.
        
        Parameters:
        -----------
        greek : str
            Which Greek to plot: 'delta', 'gamma', 'vega', 'theta'
        option_type : str
            'call' or 'put'
        S_range : tuple
            Stock price range
        sigma_range : tuple
            Volatility range
        figsize : tuple
            Figure size
        """
        if S_range is None:
            S_range = (self.S * 0.7, self.S * 1.3)
        if sigma_range is None:
            sigma_range = (0.1, 0.5)
        
        stock_prices = np.linspace(S_range[0], S_range[1], 50)
        volatilities = np.linspace(sigma_range[0], sigma_range[1], 50)
        
        S_grid, sigma_grid = np.meshgrid(stock_prices, volatilities)
        greek_grid = np.zeros_like(S_grid)
        
        for i in range(len(stock_prices)):
            for j in range(len(volatilities)):
                bs = BlackScholes(
                    S=S_grid[j, i], K=self.K, T=self.T, 
                    r=self.r, sigma=sigma_grid[j, i], q=self.q
                )
                
                if greek.lower() == 'delta':
                    if option_type.lower() == 'call':
                        greek_grid[j, i] = bs.call_delta()
                    else:
                        greek_grid[j, i] = bs.put_delta()
                elif greek.lower() == 'gamma':
                    greek_grid[j, i] = bs.gamma()
                elif greek.lower() == 'vega':
                    greek_grid[j, i] = bs.vega()
                elif greek.lower() == 'theta':
                    if option_type.lower() == 'call':
                        greek_grid[j, i] = bs.call_theta()
                    else:
                        greek_grid[j, i] = bs.put_theta()
        
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
        
        surf = ax.plot_surface(S_grid, sigma_grid, greek_grid, cmap='viridis', alpha=0.9)
        
        ax.set_xlabel('Stock Price ($)', fontsize=11)
        ax.set_ylabel('Volatility (σ)', fontsize=11)
        ax.set_zlabel(greek.upper(), fontsize=11)
        ax.set_title(f'{option_type.upper()} {greek.upper()} Surface', fontsize=14)
        
        fig.colorbar(surf, ax=ax, label=greek.upper())
        plt.tight_layout()
        plt.show()
