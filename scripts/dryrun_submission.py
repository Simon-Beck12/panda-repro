"""Run the cells of a kaggle/submit_* notebook locally against a fake /kaggle/input with test_images (hidden-rerun branch).
Usage: uv run python scripts/dryrun_submission.py a <fake_input> <work_dir>"""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
k, fake, work = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
nb = json.loads(next((ROOT / "kaggle" / f"submit_{k}").glob("*.ipynb")).read_text())
os.chdir(work)
g = {}
for c in nb["cells"]:
    if c["cell_type"] == "code":
        src = "".join(c["source"]).replace("/kaggle/input", str(fake))
        exec(compile(src, "cell", "exec"), g)
