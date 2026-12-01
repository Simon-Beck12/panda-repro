"""Build kaggle/test17/ (notebook + kernel-metadata.json): private, T4 x2, internet off, 17 training slides, no submit.

The notebook only calls kaggle_infer.py from the attached dataset (one process, one GPU, no shards) for c1 and c0.
Push: uv run kaggle kernels push -p kaggle/test17 --accelerator NvidiaTeslaT4
Usage: uv run python scripts/notebooks/build_kaggle_test17.py
"""

import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "kaggle" / "test17"
SLUG = "panda-repro-test17"

ENV = '''import glob, importlib.metadata as im, json, os, platform, subprocess, sys, time
print(platform.python_version())
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
print("cpu", os.cpu_count())
def version(p):
    try:
        return im.version(p)
    except im.PackageNotFoundError:
        return None
env = {p: version(p) for p in ("torch", "timm", "tifffile", "imagecodecs", "numpy", "torchvision")}
print(env)
DATA = os.path.dirname(sorted(glob.glob("/kaggle/input/**/kaggle_infer.py", recursive=True))[0])
COMP = os.path.dirname(sorted(glob.glob("/kaggle/input/**/prostate-cancer-grade-assessment/train.csv", recursive=True))[0])
print(DATA, COMP); print(sorted(os.listdir(DATA)))'''

INSTALL = '''# only missing packages, from the dataset wheels (internet is off)
for p in ("imagecodecs", "timm", "tifffile"):
    if env[p] is None:
        w = glob.glob(f"{DATA}/{p}-*.whl")
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", w[0]], check=True)
        print("installed", w[0])
print({p: version(p) for p in env})'''

IDS = '''import csv
with open(f"{COMP}/train.csv") as f:
    ids = [r["image_id"] for r in csv.DictReader(f)][:17]  # original: df_train.loc[:16]
with open("ids17.csv", "w") as f:
    f.write("image_id\\n" + "\\n".join(ids) + "\\n")
print(len(ids), ids)'''

RUN = '''res = {"python": platform.python_version(), "env_before": env, "env_after": {p: version(p) for p in env},
       "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.split("\\n"),
       "n": len(ids)}
for m1 in ("c1", "c0"):
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, f"{DATA}/kaggle_infer.py", "--m1", m1, "--ids", "ids17.csv",
                        "--images", f"{COMP}/train_images", "--weights", DATA, "--out", f"raw_{m1}.csv"],
                       capture_output=True, text=True)
    sec = time.perf_counter() - t0
    print(m1, "exit", p.returncode, f"{sec:.1f}s"); print(p.stdout[-2000:]); print(p.stderr[-3000:])
    p.check_returncode()
    subprocess.run([sys.executable, f"{DATA}/kaggle_infer.py", "--m1", m1, "--combine", f"raw_{m1}.csv",
                    "--submission", f"check_{m1}.csv"], check=True)
    res[m1] = {"seconds": sec, "stdout": p.stdout}
    print(open(f"check_{m1}.csv").read())
json.dump(res, open("timing.json", "w"), indent=1)'''


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.cells = [nbf.v4.new_markdown_cell("Private test run on 17 training slides. Not a submission.")]
    nb.cells += [nbf.v4.new_code_cell(c) for c in (ENV, INSTALL, IDS, RUN)]
    nbf.write(nb, OUT / f"{SLUG}.ipynb")
    (OUT / "kernel-metadata.json").write_text(json.dumps({
        "id": f"beckpro/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": False, "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["beckpro/panda-repro-infer"],
        "competition_sources": ["prostate-cancer-grade-assessment"], "kernel_sources": [], "model_sources": []}, indent=1))


if __name__ == "__main__":
    main()
