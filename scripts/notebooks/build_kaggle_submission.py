"""Build kaggle/submit_a/ (C1 + final_2) and kaggle/submit_b/ (C0 + final_2): private, T4 x2, internet off, one process
on one GPU (no shards), 12 TTA views, same settings as the 17-slide test run. Writes submission.csv; nothing is submitted.

As in the original notebook, test.csv / test_images are used when test_images exists (hidden rerun); otherwise the
first 17 training slides are predicted so that the saved version produces a submission.csv. A test.csv with more than
the 3 public rows but no test_images is an error (never fall back silently in the rerun).
Push: uv run kaggle kernels push -p kaggle/submit_a --accelerator NvidiaTeslaT4   (push only, no submit)
Usage: uv run python scripts/notebooks/build_kaggle_submission.py
"""

import json
from pathlib import Path

import nbformat as nbf
from build_kaggle_test17 import ENV, INSTALL

ROOT = Path(__file__).resolve().parents[2]
SUBS = {"a": ("c1", "panda-repro-sub-a-c1-final2", "(a) C1 + final_2 (원본 재현)"),
        "b": ("c0", "panda-repro-sub-b-c0-final2", "(b) C0 + final_2 (비교)")}

IDS = '''import csv
with open(f"{COMP}/test.csv") as f:
    test_ids = [r["image_id"] for r in csv.DictReader(f)]
IS_TEST = os.path.isdir(f"{COMP}/test_images")
if not IS_TEST and len(test_ids) > 3:
    raise RuntimeError(f"test.csv has {len(test_ids)} rows but test_images does not exist")
if IS_TEST:
    ids, images = test_ids, f"{COMP}/test_images"
else:  # public version run: first 17 training slides, as the original df_train.loc[:16]
    with open(f"{COMP}/train.csv") as f:
        ids = [r["image_id"] for r in csv.DictReader(f)][:17]
    images = f"{COMP}/train_images"
with open("ids.csv", "w") as f:
    f.write("image_id\\n" + "\\n".join(ids) + "\\n")
print("is_test", IS_TEST, "| test.csv rows", len(test_ids), "| slides", len(ids))'''

RUN = '''t0 = time.perf_counter()
p = subprocess.run([sys.executable, f"{DATA}/kaggle_infer.py", "--m1", M1, "--ids", "ids.csv", "--images", images,
                    "--weights", DATA, "--out", "raw.csv"], capture_output=True, text=True)
print("exit", p.returncode, f"{time.perf_counter() - t0:.1f}s"); print(p.stdout[-3000:]); print(p.stderr[-3000:])
p.check_returncode()
subprocess.run([sys.executable, f"{DATA}/kaggle_infer.py", "--m1", M1, "--combine", "raw.csv",
                "--submission", "submission.csv"], check=True)'''

CHECK = '''with open("submission.csv") as f:
    rows = list(csv.DictReader(f))
assert list(rows[0]) == ["image_id", "isup_grade"]
assert [r["image_id"] for r in rows] == ids and len(set(ids)) == len(ids)
assert all(r["isup_grade"] in "012345" and len(r["isup_grade"]) == 1 for r in rows)
print("submission.csv ok:", len(rows), "rows")
print(open("submission.csv").read()[:700])'''


def main():
    for k, (m1, slug, title) in SUBS.items():
        out = ROOT / "kaggle" / f"submit_{k}"
        out.mkdir(parents=True, exist_ok=True)
        nb = nbf.v4.new_notebook()
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nb.cells = [nbf.v4.new_markdown_cell(f"# {title}\\n12 TTA views, one GPU, fp32. Private.".replace("\\n", "\n"))]
        nb.cells += [nbf.v4.new_code_cell(c) for c in (f'M1 = "{m1}"\n' + ENV, INSTALL, IDS, RUN, CHECK)]
        nbf.write(nb, out / f"{slug}.ipynb")
        (out / "kernel-metadata.json").write_text(json.dumps({
            "id": f"beckpro/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": False, "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["beckpro/panda-repro-infer"],
            "competition_sources": ["prostate-cancer-grade-assessment"], "kernel_sources": [], "model_sources": []}, indent=1))


if __name__ == "__main__":
    main()
