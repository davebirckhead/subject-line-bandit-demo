# Subject Line Bandit Demo (Full)

This project demonstrates **AI decisioning with recursive ML** using multi-armed bandits (Thompson Sampling and ε-Greedy).

## Structure
- `src/simulate.py` — Core simulation functions and a CLI (`python -m src.simulate`)
- `app/subject_line_bandit_app.py` — Full Streamlit app to interactively run the bandit
- `data/simulation_results.csv` — Default simulation output
- `plots/` — 4 pre-generated charts
- `notebooks/` — For exploration
- `docs/` — For slides/writeups

## Quickstart
```bash
pip install -r requirements.txt
streamlit run app/subject_line_bandit_app.py
```
Optional: regenerate CSV from CLI:
```bash
python -m src.simulate
```
Generated on 2025-09-05T13:04:33.264904Z
