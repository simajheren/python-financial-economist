# Python for the Financial Economist

Our worked solutions to the weekly exercises and past exams of CBS CFIAV1002U (autumn 2026). The questions come from the course repository: [staxmetrics/python_for_the_financial_economist](https://github.com/staxmetrics/python_for_the_financial_economist), folders `lectures_and_exercises/2026/week_N` and `exam/`.

| Folder | What it holds |
|---|---|
| `exercises/` | One folder per week, `week-01` to `week-10` |
| `past-exams/` | One folder per past exam, starting with `2025-ordinary` |

## What is in each week's folder

Each week has its own folder in `exercises/`, `week-01`, `week-02`, and so on, with the same four files:

| File | What it is |
|---|---|
| `week-NN-exercises.ipynb` | Jupyter notebook with all the code, already run, so the results and charts show up even before you run anything |
| `week-NN-exercises-solved.html` | The solutions without code: formulas, calculation steps and charts |
| `week-NN-exercise-questions.html` | The exercise questions as the course states them |
| `week-NN-exercise-questions.pdf` | The same questions as a PDF |

GitHub only shows the HTML files as source code. To read one, download it and open it in your browser.

## The weeks

| Week | Topics |
|---|---|
| 1 | Minimum-variance portfolio; how precise a sample correlation is |
| 2 | Risk drivers and invariants, log vs linear returns, the square-root rule, yields, DKK/USD, FRED data |
| 3 | Student's t, empirical CDF, scenario probabilities, exponential decay, multivariate t, VIX-conditioned risk |
| 4 | Historical, normal and scenario VaR and CVaR, maximum drawdown, risk contributions |
| 5 | Optimisation: second-order conditions, minimum-variance and minimum-CVaR frontiers, cvxpy limits, cash-flow hedge |
| 6 | OLS vs MLE, recession probit, likelihood tests, shrinkage (James-Stein, Ledoit-Wolf), denoising, logistic regression |
| 7 | Vasicek model, dynamic Nelson-Siegel (Diebold-Li), PCA of yields |
| 8 | Utility loss from estimation error, transaction costs, resampling, value vs equal weights, long-horizon risk |
| 9 | Variable transaction costs, effective number of bets, risk-based strategies |
| 10 | Black-Litterman, fully flexible views, minimum CVaR with views |

Where our solution differs from the course's own (a bug in the course code, or a question the code answers differently), the solved page says so in a grey note under the problem.

## Past exams

### 2025 ordinary exam: asset allocation study

`past-exams/2025-ordinary/` holds our own attempt at the 2025 exam. It is not the course's official solution, which is in the course repository under `exam/ordinary_exam_2025/`.

| File | What it is |
|---|---|
| `2025-ordinary-exam-paper.pdf` | The exam paper |
| `asset_allocation_study.ipynb` | All the code, already run: term-structure model (Vasicek, Chen-Scott estimation), equity model, one-year simulation, mean-CVaR optimisation with leverage, estimation uncertainty, views by entropy pooling |
| `data/` | The two data files of the exam |
| `cache/` | Stored results of the two slow steps (the estimation-uncertainty experiment and a two-factor check) |

Open the notebook from inside its folder and run all cells; it takes about two minutes. It writes its helper modules (`ts_model.py` and five more), the figures and `cache/results.json` next to itself; git ignores those files. To recompute the two slow steps as well, set `RERUN_HEAVY = True` in the first code cell. That takes about 13 minutes with 8 cores.

## Running the notebooks

You need Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# the course's own helper package (codelib), without its pinned old dependencies
pip install --no-deps "git+https://github.com/staxmetrics/python_for_the_financial_economist.git"
```

Some exercises download live data (Yahoo Finance, FRED, Kenneth French's data library, the Federal Reserve), so you need an internet connection. For the FRED exercise you can use your own free API key: set it as the environment variable `FRED_API_KEY`. Without one, the notebook loads the same series through FRED's public download.

In VS Code, open a notebook, click **Select Kernel** and pick the `.venv` interpreter. Then **Run All**.

The simulation exercises use a fixed random seed, so you get exactly the numbers shown in the notebook. Downloads stop at 14 Nov 2026 (monthly Fama-French data at September 2026), but Yahoo and Kenneth French revise past data now and then, so a re-run can change the last digits of those results.

Most notebooks run in under a minute. Week 6 takes about 3 minutes and week 8 about 6, because of their simulations.

## Working together

```bash
git pull                           # get everyone's latest changes first
# ...edit or add files...
git add exercises/week-02/week-02-exercises.ipynb
git commit -m "Week 2: problem 3"
git push
```

- Pull before you start, and push when you are done, so we don't overwrite each other's work.
- A new week goes in a new folder in `exercises/` (`week-02`, ...) with the four files above. A past exam goes in `past-exams/`, named by year and type (`2024-ordinary`, `2023-retake`).
- If you would rather not use git: open the week's folder on GitHub, then **Add file → Upload files**.
