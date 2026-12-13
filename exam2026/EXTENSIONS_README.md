# Expanded exam analysis: reproducibility

Original notebooks 01–05 and utils.py are unchanged. Use the original pinned data (CRSP 202609). New files: `run_baseline.py`, `06-extensions.py`, `07-report_outputs.py`, `requirements-executed.txt`, and `reproduction_checks.json`.

## Run from the exam2026 folder

```bash
python -m pip install -r requirements-executed.txt
python run_baseline.py
python 06-extensions.py
python 07-report_outputs.py
```

The runner executes code cells headlessly and skips display-only IPython magics and the unused pandas-datareader import. Keep DOWNLOAD=False. The original requirements remain for the Jupyter workflow; add scikit-learn for the new extensions. The executed versions are recorded separately and may differ from the original lockfile.

## Outputs

- 06_*.csv/png: HAC mean inference, PCA risk shares, absolute-volatility frontier, threshold rebalancing, binding regimes, paired historical inference, covariance comparison, numerical utility decomposition, normal and regime-shift path outcomes, break-even sensitivity, forward bootstrap dependence.
- 07_*.csv/png: active return intervals, risk-contribution audit, exact report plots and full performance-distribution CDFs/quantiles.
- `reproduction_checks.json`: 15 numerical reconciliation checks, actual versions, SHA-256 data hashes. Logs record completed execution.

The code is a revised working copy, not a modification of the remote GitHub repository. The extensions are research sensitivity designs, not real-time forecasts. See the accompanying change log and revised Word report for interpretation and limitations.
