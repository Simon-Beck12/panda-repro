"""Tables of the Kaggle 17-slide test run -> outputs/kaggle_test17/{values,times}.csv (refuse to overwrite).
Usage: uv run python scripts/kaggle_test17_summary.py"""

from pathlib import Path

from panda_repro.kaggle_test17 import load, time_table, value_table

OUT = Path(__file__).resolve().parents[1] / "outputs" / "kaggle_test17"


def main():
    r = load(OUT)
    for name, t in (("values", value_table(r)), ("times", time_table(r))):
        p = OUT / f"{name}.csv"
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
        t.to_csv(p, index=False)
        print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
