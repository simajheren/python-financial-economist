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
- **Why 12 rather than 49** (analysis sample from 1973-07):
  - The covariance matrix is about 5x better conditioned (median condition number 211 vs 1,113).
  - Equal-weighting the 49 puts about 48% in industries below 1% of market cap.
  - Hardw, Softw and Chips are highly correlated (average 0.73).
  - The 12 are complete from 1926.
- **Benchmark:** 
   - Benchmark (variable `benchmark`): cap-weighted aggregate of the 12
     industries, weights = no. of firms x avg firm size, same-month weights
     (no lag).
   - Timing: firm size for month t is measured at the start of t (end of t-1).
     Month-to-month growth in firm size correlates 0.995 with the same month's
     return and -0.03 with the next month's. So same-month weights have no
     look-ahead, and the weights known at the end of month t are those for t+1.
   - Validation series (variable `benchmark_mkt`): Fama-French market return,
     Mkt-RF + RF. Used only to check the benchmark (1973-07 to 2026-09:
     corr 0.9996, TE 0.47% p.a.).
- **Frequencies:** monthly for weights, returns, the benchmark and portfolios. Weekly returns (compounded from daily, Wednesday-ending weeks) are used only for the covariance matrix: 260-week window, EWMA half-life 104 weeks.
- **Sample periods:**
  - Concentration (market-cap weights): 1926-07 to 2026-09.
  - Analysis (monthly and weekly returns, RF): 1973-07 to 2026-09 (`analysis_start` in `01`). The first weekly return is the full week ending 1973-07-11.
  - Portfolio comparisons: decisions from the first month-end with 260 weekly returns (end of 1978-06, derived in `01` as `first_decision`); portfolios held from 1978-07 to 2026-09.
- **Why 1973-07:** the CRSP universe becomes complete. NASDAQ firms were added to CRSP in December 1972 and enter the Fama-French portfolios at the June 1973 reformation. In 1973-07 the firm count rises 119% and the benchmark weights shift 7.7% (one-way) for data reasons, not market reasons. The 2022 course solution starts in 1970; we start later so that covariance estimates and return statistics use one consistent universe. Concentration levels before 1973-07 (and before the AMEX inclusion in 1963-07) come from a narrower universe and are not directly comparable.
- **Missing data (49 industries only):** missing daily returns are treated as zero return. Weeks with no valid daily return (before an industry starts, or long gaps) are left missing.
