# Exam 2026

Code for the 2026 ordinary exam in Python for the Financial Economist (CBS): industry concentration and portfolio allocation.

## How to run

1. Use the conda environment `fin_econ_2026`.
2. Run the notebooks in order: `01-data.ipynb`, then `02-descriptive_stats.ipynb`. `02` runs `01` via `%run`.

Data is downloaded from the Fama-French data library (CRSP 202609 vintage).

## Files

- `01-data.ipynb`: downloads and cleans the data and builds the benchmark, equal-weight and weekly return series.
- `02-descriptive_stats.ipynb`: descriptive statistics, concentration analysis and portfolio comparisons.
- `utils.py`: helper functions shared across notebooks (concentration, return statistics, risk decomposition, portfolio weights).

## Data decisions

- **Universe:** 12 Fama-French industry portfolios, value-weighted within industries. The 49 industries are used only as a robustness check on concentration.
- **Why 12 rather than 49:**
  - The covariance matrix is about 5x better conditioned (median condition number 218 vs 1,124).
  - Equal-weighting the 49 puts about 48% in industries below 1% of market cap.
  - Hardw, Softw and Chips are highly correlated (average 0.69).
  - The 12 are complete from 1926.
- **Benchmark:** cap-weighted aggregate of the 12 industries, with weights = number of firms × average firm size, using same-month weights (no lag). Same-month weights track Mkt-RF + RF best: correlation 0.9998 and tracking error 0.38% p.a., vs 0.48% with lagged weights.
- **Frequencies:** monthly for weights, returns, the benchmark and portfolios. Weekly returns (compounded from daily, Wednesday-ending weeks) are used only for the covariance matrix: 260-week window, EWMA half-life 104 weeks.
- **Sample:** analysis from 1970. Portfolio comparisons start in 1975, after the first 5-year covariance window. Concentration history goes back to 1926.
- **Missing data (49 industries only):** missing daily returns are treated as zero return. Weeks with no valid daily return (before an industry starts, or long gaps) are left missing.
