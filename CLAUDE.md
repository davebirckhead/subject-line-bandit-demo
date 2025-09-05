# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview
This is an AI decisioning demo using multi-armed bandits (Thompson Sampling and ε-Greedy) for subject line optimization. The project demonstrates **recursive ML** where policies continuously update from outcomes to optimize email open rates.

## Commands

### Run the Streamlit app
```bash
streamlit run app/subject_line_bandit_app.py
```

### Generate simulation data via CLI
```bash
python -m src.simulate
```

### Install dependencies
```bash
pip install -r requirements.txt
```

## Architecture

### Core Components
- `src/simulate.py` - Core simulation engine with two bandit algorithms:
  - `simulate_eps_greedy()` - ε-greedy bandit implementation
  - `simulate_thompson()` - Thompson Sampling bandit implementation
  - `run_experiment()` - Wrapper that runs both algorithms and generates CSV output
- `app/subject_line_bandit_app.py` - Interactive Streamlit web interface that duplicates the core algorithms for real-time visualization

### Data Flow
1. True open rates are defined (hidden from the algorithm)
2. Bandits allocate traffic between subject lines based on observed performance
3. Algorithms learn and adapt allocation over time
4. Results show cumulative opens, regret vs oracle, traffic allocation, and estimated vs true rates

### Key Files
- `data/simulation_results.csv` - Default output from CLI simulation
- `plots/` - Pre-generated visualization charts
- `notebooks/` - Jupyter notebooks for exploration
- `docs/` - Documentation and presentations

### Dependencies
- `streamlit` - Web interface
- `numpy` - Numerical computations and random sampling
- `matplotlib` - Plotting and visualization
- `pandas` - Data manipulation and CSV output