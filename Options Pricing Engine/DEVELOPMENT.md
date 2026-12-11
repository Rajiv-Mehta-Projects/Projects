# Development Guide - Options Pricing Engine

## Quick Start

### Setup Environment

1. **Create and activate virtual environment:**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # macOS/Linux
   source venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Install development tools:**
   ```bash
   pip install pytest pytest-cov black flake8 mypy
   ```

### Running Examples

Run any example to explore the engine:

```bash
# Basic pricing across all models
python examples/basic_pricing.py

# Greeks calculations
python examples/greeks_calculation.py

# Volatility analysis
python examples/volatility_analysis.py
```

### Running Tests

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest tests/test_black_scholes.py

# Run with coverage report
pytest --cov=src --cov-report=html
```

## Project Architecture

### Core Modules

#### 1. **Models** (`src/models/`)
- **black_scholes.py**: Analytical Black-Scholes pricing and Greeks
- **monte_carlo.py**: Monte Carlo simulation for European options
- **binomial.py**: Binomial tree for European and American options
- **trinomial.py**: Trinomial tree for more accurate convergence

**Usage Example:**
```python
from src.models.black_scholes import BlackScholes

bs = BlackScholes(S=100, K=105, T=1.0, r=0.05, sigma=0.2)
print(f"Call: ${bs.call_price():.2f}")
print(f"Put: ${bs.put_price():.2f}")
```

#### 2. **Greeks** (`src/greeks/`)
- **greeks.py**: Calculate Delta, Gamma, Vega, Theta, Rho

**Usage Example:**
```python
from src.greeks.greeks import GreeksCalculator

greeks = GreeksCalculator(S=100, K=105, T=1.0, r=0.05, sigma=0.2)
print(f"Delta: {greeks.call_delta():.4f}")
print(f"All Greeks: {greeks.call_greeks()}")
```

#### 3. **Volatility** (`src/volatility/`)
- **historical.py**: Calculate historical and rolling volatility
- **implied.py**: Estimate implied volatility from market prices
- **stochastic.py**: Heston stochastic volatility model

**Usage Example:**
```python
from src.volatility.historical import HistoricalVolatility
from src.volatility.implied import ImpliedVolatility

# Historical volatility
prices = [100, 101, 102, 103]
hv = HistoricalVolatility(prices)
print(f"Historical Vol: {hv.calculate():.2%}")

# Implied volatility
iv = ImpliedVolatility(S=100, K=105, T=1.0, r=0.05, 
                      market_price=5.5, option_type='call')
print(f"Implied Vol: {iv.calculate():.2%}")
```

#### 4. **Visualization** (`src/visualization/`)
- **payoff.py**: Plot option payoff diagrams
- **greeks_plots.py**: Plot Greeks across parameters

**Usage Example:**
```python
from src.visualization.payoff import PayoffDiagram
from src.visualization.greeks_plots import GreeksPlotter

# Payoff diagram
payoff = PayoffDiagram()
payoff.plot_single_option('call', strike=100, premium=5)

# Greeks surfaces
plotter = GreeksPlotter(S=100, K=100, r=0.05, sigma=0.2, T=1.0)
plotter.plot_delta('call')
```

#### 5. **Utilities** (`src/utils/`)
- **helpers.py**: Helper functions for validation and model comparison

**Usage Example:**
```python
from src.utils.helpers import compare_pricing_models

prices = compare_pricing_models(S=100, K=105, T=1.0, r=0.05, sigma=0.2)
for model, price in prices.items():
    print(f"{model}: ${price:.4f}")
```

## Development Workflow

### Code Style

1. **Format code with black:**
   ```bash
   black src/ tests/ examples/
   ```

2. **Lint with flake8:**
   ```bash
   flake8 src/ tests/ examples/
   ```

3. **Type checking with mypy:**
   ```bash
   mypy src/
   ```

### Adding New Features

1. **Create a new module:**
   ```bash
   # Example: Add a new pricing model
   src/models/my_model.py
   ```

2. **Follow existing patterns:**
   - Use type hints
   - Validate inputs
   - Include docstrings
   - Add unit tests

3. **Write tests in `tests/`:**
   ```bash
   tests/test_my_model.py
   ```

4. **Run tests to verify:**
   ```bash
   pytest tests/test_my_model.py -v
   ```

### Testing Strategy

#### Unit Tests
Focus on individual functions and classes:
```python
def test_black_scholes_pricing():
    bs = BlackScholes(S=100, K=100, T=1.0, r=0.05, sigma=0.2)
    call = bs.call_price()
    assert call > 0
```

#### Integration Tests
Test interactions between components:
```python
def test_put_call_parity():
    # Verify mathematical relationships hold across models
```

#### Validation Tests
Compare against known solutions or benchmarks:
```python
def test_converges_to_black_scholes():
    # Binomial/MC should converge to BS analytical solution
```

## Common Tasks

### Compare Pricing Models

```python
from src.utils.helpers import compare_pricing_models

S, K, T, r, sigma = 100, 105, 1.0, 0.05, 0.2

prices = compare_pricing_models(
    S=S, K=K, T=T, r=r, sigma=sigma,
    option_type='call',
    num_steps=100,
    num_simulations=10000
)

for model, price in sorted(prices.items()):
    print(f"{model:20s}: ${price:.4f}")
```

### Analyze Greeks Sensitivity

```python
from src.greeks.greeks import GreeksCalculator

# How do Greeks change with stock price?
for S in [80, 90, 100, 110, 120]:
    greeks = GreeksCalculator(S=S, K=100, T=1.0, r=0.05, sigma=0.2)
    cg = greeks.call_greeks()
    print(f"S=${S}: Delta={cg['delta']:.4f}, Gamma={cg['gamma']:.6f}")
```

### Estimate Implied Volatility

```python
from src.volatility.implied import ImpliedVolatility
from src.models.black_scholes import BlackScholes

# Generate market price
bs = BlackScholes(S=100, K=105, T=1.0, r=0.05, sigma=0.25)
market_price = bs.call_price()

# Recover IV
iv = ImpliedVolatility(S=100, K=105, T=1.0, r=0.05, 
                      market_price=market_price, option_type='call')
implied_sigma = iv.calculate()

print(f"Market price: ${market_price:.4f}")
print(f"Implied volatility: {implied_sigma:.2%}")
```

## Troubleshooting

### Import Errors
```python
# Make sure you're in the project root directory
# and src is in your Python path
import sys
sys.path.insert(0, '/path/to/options-pricing-engine')
from src.models.black_scholes import BlackScholes
```

### Test Failures
1. Check if dependencies are installed: `pip install -r requirements.txt`
2. Run with verbose output: `pytest -v`
3. Check imports are correct
4. Verify Python version >= 3.8

### Performance Issues
- Monte Carlo: Reduce `num_simulations` or `num_steps`
- Binomial/Trinomial: Reduce `num_steps`
- Use `seed` parameter for reproducible results with fewer iterations

## Contributing Guidelines

1. **Create a feature branch:** `git checkout -b feature/my-feature`
2. **Write tests first:** Test-driven development (TDD)
3. **Keep commits focused:** One feature per commit
4. **Write clear commit messages:** Describe what and why
5. **Submit a pull request:** With description and test results

## Documentation

- **Code comments**: Explain the "why", not the "what"
- **Docstrings**: Use Google-style docstrings for all functions/classes
- **Examples**: Put runnable examples in `examples/` directory
- **README**: Keep main README updated

## References

- Hull, J.C. (2018) - Options, Futures, and Other Derivatives
- Black, F., & Scholes, M. (1973) - The pricing of options and corporate liabilities
- Cox, J.C., Ross, S.A., & Rubinstein, M. (1979) - Option pricing: A simplified approach
- Glasserman, P. (2004) - Monte Carlo Methods in Financial Engineering

## Next Steps

- [ ] Implement calibration methods for volatility
- [ ] Add implied volatility smile/skew modeling
- [ ] Implement exotic options (Asian, Barrier, etc.)
- [ ] Add performance benchmarking suite
- [ ] Create web API interface
- [ ] Build interactive visualization dashboard
