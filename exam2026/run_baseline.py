"""Run notebooks 01-07 as plain Python scripts, without Jupyter (run from exam2026).

Each notebook's code cells run in order in one namespace. `%run <notebook>` lines run that notebook
in the same namespace, other IPython magics are skipped, and display() does nothing. The notebooks
write their tables and figures as in Jupyter. The .ipynb files are not changed.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NOTEBOOKS = ["01-data.ipynb", "02-descriptive_stats.ipynb", "03-optimization.ipynb",
             "04-estimation_uncertainty.ipynb", "05-summary_tables.ipynb", "06-extensions.ipynb",
             "07-report_outputs.ipynb"]


def run_notebook(file, ns):
    """Execute the code cells of a notebook in namespace ns and return ns."""
    ns["display"] = lambda *args, **kwargs: None
    for i, cell in enumerate(json.load(open(file))["cells"]):
        if cell["cell_type"] != "code":
            continue
        lines = []
        for line in "".join(cell["source"]).splitlines():
            if line.startswith("%run "):
                run_notebook(line.split()[1], ns)
            elif line.startswith("%") or line == "from pandas_datareader.famafrench import FamaFrenchReader":
                continue          # IPython magics, and a reader only needed when DOWNLOAD = True
            else:
                lines.append(line)
        print(f"{file}: cell {i}", flush=True)
        exec(compile("\n".join(lines), f"{file}:cell{i}", "exec"), ns)
        plt.close("all")
    return ns


if __name__ == "__main__":
    for notebook in NOTEBOOKS:
        run_notebook(notebook, {})
        print("PASS", notebook, flush=True)
