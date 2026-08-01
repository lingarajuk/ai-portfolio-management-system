AI Portfolio Management System
==============================

Lightweight scaffold for an AI-driven portfolio management system. This repository contains module skeletons for market data collection, prediction, portfolio optimization, risk analysis, and a Streamlit dashboard starter.

Quick start
-----------

1. Create a Python virtual environment and install required packages:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
```

> The requirements file now includes `pytest` so you can run the test suite directly.

2. Run the demo example:

```bash
python examples/run_demo.py
```

3. Run the portfolio optimization demo:

```bash
python examples/run_portfolio_demo.py
```

4. Launch the Streamlit dashboard:

```bash
streamlit run src/ai_portfolio/dashboard_streamlit.py
```

5. Use the sidebar controls in the dashboard to load tickers, run optimization, view risk metrics, explore correlation heatmaps, chart allocation, and inspect Monte Carlo risk/return analytics.

6. Run the test suite:

```bash
.venv\Scripts\python.exe -m pytest -q
```

If pytest fails due to conflicting system Python imports, use the included helper scripts:

```powershell
./run_tests.ps1
```

```cmd
run_tests.bat
```

Alternatively, run the Python wrapper directly:

```bash
.venv\Scripts\python.exe run_pytest.py
```

Structure
---------

- `src/ai_portfolio/` — core modules
- `examples/` — quick demo scripts
- `tests/` — basic tests

Contributions and development notes are welcome.
