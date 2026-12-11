# SETUP INSTRUCTIONS

## Windows Setup (PowerShell)

### Step 1: Install Python
```powershell
# Download Python 3.11 from https://www.python.org/downloads/
# Or use Windows Package Manager:
winget install Python.Python.3.11
```

### Step 2: Verify Python Installation
```powershell
python --version
pip --version
```

### Step 3: Create Virtual Environment
```powershell
cd "C:\Users\rajiv.mehta\OneDrive - William Buck (NSW) Pty Limited\Desktop\Internal Ideas\Options Pricing Engine"
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies
```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 5: Verify Installation
```powershell
python quickstart.py
```

### Step 6: Run Examples
```powershell
python examples\basic_pricing.py
python examples\greeks_calculation.py
python examples\volatility_analysis.py
```

### Step 7: Run Tests
```powershell
pytest tests\ -v
pytest tests\ --cov=src --cov-report=html
```

---

## Windows Setup (Command Prompt)

### Step 1-3: Same as above

### Step 4: Activate Virtual Environment
```cmd
cd "C:\Users\rajiv.mehta\OneDrive - William Buck (NSW) Pty Limited\Desktop\Internal Ideas\Options Pricing Engine"
venv\Scripts\activate.bat
```

### Step 5: Install Dependencies
```cmd
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 6: Verify Installation
```cmd
python quickstart.py
```

---

## macOS/Linux Setup (Bash)

### Step 1: Install Python
```bash
# macOS with Homebrew
brew install python@3.11

# Ubuntu/Debian
sudo apt-get install python3.11 python3.11-venv

# Or download from https://www.python.org/downloads/
```

### Step 2: Navigate to Project
```bash
cd ~/Desktop/Internal\ Ideas/Options\ Pricing\ Engine
```

### Step 3: Create Virtual Environment
```bash
python3.11 -m venv venv
source venv/bin/activate
```

### Step 4: Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 5: Verify Installation
```bash
python quickstart.py
```

### Step 6: Run Examples
```bash
python examples/basic_pricing.py
python examples/greeks_calculation.py
python examples/volatility_analysis.py
```

### Step 7: Run Tests
```bash
pytest tests/ -v
pytest tests/ --cov=src --cov-report=html
```

---

## Troubleshooting

### Issue: "Python not found"
**Solution**: 
- Make sure Python is installed and added to PATH
- Try using `python3` instead of `python`
- Restart terminal after installing Python

### Issue: "pip: command not found"
**Solution**:
```bash
python -m pip install --upgrade pip
# Then use: python -m pip install -r requirements.txt
```

### Issue: "ModuleNotFoundError" when running examples
**Solution**:
- Make sure you're in the project root directory
- Make sure virtual environment is activated
- Try: `pip install -r requirements.txt`

### Issue: Tests fail with import errors
**Solution**:
```python
# Ensure src package is importable
import sys
sys.path.insert(0, '.')

# Or run pytest from project root:
cd /path/to/Options\ Pricing\ Engine
pytest
```

### Issue: "Permission denied" when activating venv
**Solution** (macOS/Linux):
```bash
chmod +x venv/bin/activate
source venv/bin/activate
```

---

## IDE Setup

### Visual Studio Code
1. Install Python extension by Microsoft
2. Install Pylance extension
3. Select interpreter: `Ctrl+Shift+P` → "Python: Select Interpreter"
4. Choose the one in `./venv/bin/python`

### PyCharm
1. File → Settings → Project → Python Interpreter
2. Click ⚙️ → Add → Existing Environment
3. Navigate to `./venv/bin/python` (Linux/macOS) or `./venv/Scripts/python.exe` (Windows)

### Jupyter Notebook
```bash
pip install jupyter
jupyter notebook

# Then create a cell:
import sys
sys.path.insert(0, '.')
from src.models.black_scholes import BlackScholes
```

---

## Development Setup

### Code Formatting
```bash
# Format all code with black
black src/ tests/ examples/

# Check formatting
black --check src/
```

### Linting
```bash
# Check code style
flake8 src/ tests/ examples/

# Fix some issues automatically
autopep8 --in-place --aggressive --aggressive -r src/
```

### Type Checking
```bash
# Check type hints
mypy src/

# Generate report
mypy src/ --html-report ./mypy_report
```

### Pre-commit Hooks
```bash
pip install pre-commit

# Create .pre-commit-config.yaml and configure
# Then: pre-commit install
```

---

## Project Structure Overview

After setup, your project will have:

```
Options Pricing Engine/
├── venv/                     ← Virtual environment (created by setup)
├── src/
│   ├── models/              ← Pricing models
│   ├── greeks/              ← Greeks calculations
│   ├── volatility/          ← Volatility estimation
│   ├── visualization/       ← Plotting tools
│   └── utils/               ← Utilities
├── tests/                   ← Test suite
├── examples/                ← Example scripts
├── requirements.txt         ← Dependencies
├── pyproject.toml          ← Package config
├── pytest.ini              ← Test config
├── quickstart.py           ← Verification script
├── README.md               ← Main docs
├── DEVELOPMENT.md          ← Dev guide
└── PROJECT_SUMMARY.md      ← Project overview
```

---

## Verification Checklist

After completing setup, verify:

- [ ] Python installed (3.8+): `python --version`
- [ ] Virtual environment activated: `(venv)` in prompt
- [ ] Dependencies installed: `pip list` shows numpy, scipy, etc.
- [ ] Quickstart passes: `python quickstart.py`
- [ ] Examples run: `python examples/basic_pricing.py`
- [ ] Tests pass: `pytest tests/ -v`
- [ ] Can import packages: `python -c "from src.models import BlackScholes"`

---

## First Steps

Once setup is complete:

1. **Read**: Open `PROJECT_SUMMARY.md` for overview
2. **Explore**: Run `python examples/basic_pricing.py`
3. **Understand**: Check out `DEVELOPMENT.md`
4. **Code**: Start using the engine in your projects
5. **Test**: Run `pytest` to verify everything
6. **Extend**: Add your own features and models

---

## Need Help?

- Check **DEVELOPMENT.md** for detailed guides
- Review **PROJECT_SUMMARY.md** for feature overview
- Look at **examples/** directory for usage patterns
- Check test files in **tests/** for more examples
- Read inline code comments and docstrings

---

## Update Dependencies

```bash
# Check for updates
pip list --outdated

# Update all packages
pip install --upgrade -r requirements.txt

# Update specific package
pip install --upgrade numpy
```

---

Good luck with your Options Pricing Engine! 🚀
