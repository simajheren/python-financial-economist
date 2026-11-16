# Python for the Financial Economist: exercises

Our worked solutions to the weekly exercises of CBS CFIAV1002U (autumn 2026). The questions come from the course repository: [staxmetrics/python_for_the_financial_economist](https://github.com/staxmetrics/python_for_the_financial_economist), folder `lectures_and_exercises/2026/week_N`.

## What is in each week's folder

Each week has its own folder, `week-01`, `week-02`, and so on, with the same four files:

| File | What it is |
|---|---|
| `week-NN-exercises.ipynb` | Jupyter notebook with all the code, already run, so the results and charts show up even before you run anything |
| `week-NN-exercises-solved.html` | The solutions without code: formulas, calculation steps and charts |
| `week-NN-exercise-questions.html` | The exercise questions as the course states them |
| `week-NN-exercise-questions.pdf` | The same questions as a PDF |

GitHub only shows the HTML files as source code. To read one, download it and open it in your browser.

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

The simulation exercises use a fixed random seed, so you get exactly the numbers shown in the notebook.

## Working together

```bash
git pull                           # get everyone's latest changes first
# ...edit or add files...
git add week-02/week-02-exercises.ipynb
git commit -m "Week 2: problem 3"
git push
```

- Pull before you start, and push when you are done, so we don't overwrite each other's work.
- A new week goes in a new folder (`week-02`, ...) with the four files above.
- If you would rather not use git: open the week's folder on GitHub, then **Add file → Upload files**.
