"""Build notebooks from cell specs (shared parts). Each build_nbNN.py fills NB["NN"] and calls build().

Usage: uv run python scripts/notebooks/build_nbNN.py NN notebooks/NN_<name>.ipynb
then:  uv run jupyter nbconvert --to notebook --execute --inplace notebooks/NN_<name>.ipynb
"""

import datetime
import subprocess
from pathlib import Path

import nbformat as nbf

ROOT = str(Path(__file__).resolve().parents[2])
HEAD = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                      capture_output=True, text=True).stdout.strip()
TODAY = datetime.date.today().isoformat()

SETUP = """from pathlib import Path
import pandas as pd
from IPython.display import display
from panda_repro import report as r
plt = r.setup_matplotlib()
ROOT = r.project_root()
pd.set_option("display.width", 200)"""


def header_md(title, purpose, instr):
    s = f"# {title}\n\n- **목적:** {purpose}\n- **날짜:** {TODAY}\n" \
        f"- **git 커밋(실행 기준):** `{HEAD}`\n- **받은 지시 요약:**\n"
    s += "\n".join(f"  - {x}" for x in instr)
    return s


NB = {}


def build(name, out):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for kind, src in NB[name]:
        nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    nbf.write(nb, out)
