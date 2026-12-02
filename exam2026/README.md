# Exam 2026

Code for the 2026 ordinary exam in Python for the Financial Economist (CBS): industry concentration and portfolio allocation.

## How to run

1. Python 3.13 with the package versions in `requirements.txt` (conda environment `fin_econ_2026`): `pip install -r requirements.txt`.
2. Run the notebooks in order 01 → 02 → 04 → 05 → 06: `01-data.ipynb`, `02-descriptive_stats.ipynb`, `04-optimization.ipynb`, `05-estimation_uncertainty.ipynb`, `06-summary_tables.ipynb`. Notebooks 02, 04 and 05 each run `01` via `%run`. 06 only reads the tables written by 02, 04 and 05, so run those first; in a fresh clone `tables/` does not exist yet, and 06 stops with a message if it is run too early.
3. Runtimes: 02 about 12 s, 04 about 15 s, 05 about 25-30 s (fixed seed), 06 about 2 s.

`03_industry_(2) (2).ipynb` is not part of the pipeline.

Data comes from the Fama-French data library (CRSP 202609 vintage) and is stored as CSV files in `data/`, so results can be reproduced after Fama-French revises its data. `01` reads these files by default. Set `DOWNLOAD = True` in `01` to download the files again and overwrite `data/`; a later vintage changes the results. All series are cut at `analysis_end = "2026-09"`.

## Files

- `01-data.ipynb`: loads (or downloads) and cleans the data and builds the benchmark, equal-weight and weekly return series; timing test for firm size; sets the sample dates (`analysis_start`, `analysis_end`, `first_decision`), the base case (`K_FLOOR`, `REBALANCE_MONTHS`, `COST`, `COST_SENSITIVITY`), the implied risk aversion `DELTA` and `w_bench_at` (benchmark weights known at the end of a month).
- `02-descriptive_stats.ipynb`: descriptive statistics, concentration analysis, and market-cap vs equal weight under the base case (Part E).
- `04-optimization.ipynb`: backtests of the comparison strategies (market-cap, equal weight, inverse vol, ERC, min-var) and the optimised strategy (minimum tracking error with a concentration floor): monthly zero-cost check, base-case table (with max relative drawdown vs market-cap), when the floor binds, k grid, transaction-cost and rebalancing-frequency sensitivity, binding episodes; at the last decision date: trade-off across k, stress test, `today_table` (concentration, absolute risk, tracking error, expected performance), the protection-vs-TE figure and today's industry weights. All performance results use `backtest()` in `utils.py` with one timing convention: decide at the end of month t with data up to t, hold over t + 1.
- `05-estimation_uncertainty.ipynb`: simulation study of estimation uncertainty: true parameters (truths S1-S3 for expected returns), weights estimated as in the backtest, evaluation with the true parameters and over a simulated 5-year holding period, Min-TE (k = 6) tracking error today vs Σ_true vs simulated, truth S4 (today's covariance regime persists), break-even BusEq penalty for Min-TE with a δ sensitivity, stationary block-bootstrap robustness.
- `06-summary_tables.ipynb`: summary tables assembled from the exported CSVs, no recomputation. Table A: Market-cap vs Min-TE (k = 6) vs equal weight on the benefit (concentration, BusEq shock) and the costs (portfolio risk, benchmark deviations, expected performance); Table B: sensitivity of Min-TE (k = 6) to the return distribution, covariance regime, δ, rebalancing, costs and correlation stress. Written to `tables/06_summary_recommendation.csv` and `tables/06_summary_sensitivity.csv`.
- `utils.py`: helper functions shared across notebooks (concentration, return statistics, risk decomposition, portfolio weights, covariances, backtest, summary tables and tests, the optimisers `min_te_weights` and `shrunk_mv_weights`, and the simulation helpers: Bayes-Stein intensity, stationary bootstrap, `true_metrics`, `rebalanced_growth`).
- `data/`: Fama-French tables as CSV (`<dataset>_<table>.csv`) and each dataset's description (`<dataset>_DESCR.txt`).
- `requirements.txt`: package versions used to produce the results.
- `figures/`, `tables/`: written by `02`, `04`, `05` and `06` on every run (figures as PNG, 300 dpi; main tables as CSV; key numbers in `tables/02_key_numbers.json`; file names start with the notebook number). Not tracked in git. The CSVs hold numbers only (unrounded decimals); each table's note (sample, frequency, units, assumptions) is printed under the table in its notebook.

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
     Month-to-month growth in firm size correlates 0.994 with the same month's
     return and -0.06 with the next month's (analysis sample, months with an
     unchanged firm count; timing cell in `01`). So same-month weights have no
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
- **Base case (fixed 2026-11-29, before any optimised-strategy results; set in `01`):**
  - Optimised strategy: minimum tracking error vs the benchmark subject to long-only, fully invested and a concentration floor ENC2 >= k, with **k = 6**: at least half of the 12 industries in effective terms, as insurance against excessive concentration. The k grid {benchmark, 6, 8, 10, 12} in `04` shows the trade-off. A floor of 9 (the pre-1975 median ENC2) was dropped: it comes from the pre-NASDAQ universe and is not comparable with the 1973-07 analysis sample.
  - **Quarterly rebalancing** (end of March, June, September, December); weights drift with returns in between.
  - **Transaction costs 10 bp one-way** per unit traded, charged on turnover = sum |trade|; sensitivities 0 and 20 bp.
  - The same schedule and costs apply to **all** strategies in `02` Part E and `04` (market-cap, equal weight, inverse vol, ERC, min-var, min-TE), so each strategy has one definition. All strategies start from the benchmark holdings, so the first trade is costed. The monthly, zero-cost version is kept only as a check in `04`.
  - The quarterly market-cap portfolio drifts between rebalancing dates and so differs slightly from the index (`benchmark`): tracking error 0.03% p.a., mean difference 0.00% p.a.
- **Implied risk aversion δ:** defined once in `01` as mean / variance of the monthly benchmark excess return, 1973-07 to 2026-09 (3.22). A fixed preference parameter, not used in any backtest decision; used for equilibrium-implied expected returns (04, 05). Sensitivity for the break-even only: δ_today = 2.45 (same mean, variance of today's benchmark under Σ_true); on weekly variance the base δ is 3.01, so about a quarter of the gap reflects frequency rather than today's concentration.
- **Estimation uncertainty (05), fixed 2026-11-29 before results:** true covariance = full-sample weekly sample covariance (1973-07 to 2026-09, ×52); benchmark weights at the end of 2026-08; δ = mean / variance of the monthly benchmark excess return (3.22); truths S1 equilibrium (μ = δΣw_b), S2 historical mean excess returns, S3 = S1 with BusEq lowered by 2-8% p.a.; 1,000 simulations per truth, seed 2026; 260-week estimation window as in the backtest; shrinkage with the Bayes-Stein intensity of Jorion (1986) towards π = δΣ̂w_b (the Lecture 6 intensity is negative for all simulated estimates because the largest eigenvalue exceeds half the trace); utility loss vs the true optimum with long-only, fully invested and ENC2 ≥ 6; 5-year holding period rebalanced every 13 weeks without costs or re-estimation; robustness for S1 with a stationary block bootstrap (mean block 12 weeks). Truth S4 (added later, outputs fixed in advance): S1 with today's EWMA Σ̂ as the true covariance for estimation, holding period and evaluation, μ = δΣ̂w_b; same seed, so S1 and S4 use common random numbers and differ only in Σ. The bootstrap is run for S1 only.
- **Analysis at the last decision date (04, end of 2026-08):** min-TE portfolios for k = benchmark, 6, 8, 10, 12 on today's EWMA Σ̂. Expected performance uses equilibrium-implied returns π = δΣ̂w_b with today's Σ̂ (not Σ_true as in 05), an assumption rather than an estimate; CE cost = U(w_b) - U(w) = (δ/2)·TE². Stress test: BusEq -30%, alone and with the other industries moving by their beta to BusEq; correlation stress raises every pairwise correlation to at least the highest average pairwise correlation in the EWMA series (0.817, 2011-12). The scenarios are linear in the shock, so the lower loss in a -30% BusEq shock equals the relative underperformance in a +30% rally.
- **Max relative drawdown vs market-cap (04):** relative wealth Π(1 + r_s) / Π(1 + r_MC) on monthly net returns, largest fall from its running peak (the peak starts at 1), 1978-07 to 2026-09; drawdowns with trough at 2026-09 are ongoing at sample end.
- **Missing data (49 industries only):** some of the 49 industries start after 1926, so their market-cap weights are missing before they start (this affects only the concentration history; the 49 are complete from 1969-07). The analysis sample from 1973-07 has no missing returns. `to_weekly` treats a missing daily return as zero and leaves weeks with no valid daily return missing; on the analysis sample this does not occur.

## Submission

The zip must include `data/` (the notebooks read the Fama-French tables from there). `tables/` and `figures/` are regenerated by running the notebooks in order; include them if the results should be readable without running anything.
