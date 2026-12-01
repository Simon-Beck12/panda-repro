"""Stage the private Kaggle dataset folder data/kaggle_upload/panda-repro-infer/ (gitignored; nothing is uploaded here).

Content: 13 weights (c0/c1 folds 0-4, f2 folds 0, 3, 4), kaggle_infer.py, wheels, sha256.csv, dataset-metadata.json.
Upload (private by default, never pass -u):  uv run kaggle datasets create -p data/kaggle_upload/panda-repro-infer
Usage: uv run python scripts/stage_kaggle_dataset.py
"""

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "kaggle_upload" / "panda-repro-infer"
DATASET_ID = "beckpro/panda-repro-infer"


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    OUT.mkdir(parents=True)
    wd = ROOT / "data" / "kaggle_weights"
    names = [f"{s}_fold{f}.pth" for s in ("c0", "c1") for f in range(5)] + [f"f2_fold{f}.pth" for f in (0, 3, 4)]
    files = [wd / n for n in names] + [ROOT / "src/panda_repro/kaggle_infer.py"]
    files += sorted((ROOT / "data/kaggle_upload/wheels").glob("*.whl"))
    lines = ["file,bytes,sha256"]
    for p in files:
        dst = OUT / p.name
        shutil.copyfile(p.resolve(), dst)
        lines.append(f"{p.name},{dst.stat().st_size},{hashlib.sha256(dst.read_bytes()).hexdigest()}")
    (OUT / "sha256.csv").write_text("\n".join(lines) + "\n")
    (OUT / "dataset-metadata.json").write_text(json.dumps(
        {"title": "panda-repro-infer", "id": DATASET_ID, "licenses": [{"name": "CC-BY-NC-SA-4.0"}]}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
