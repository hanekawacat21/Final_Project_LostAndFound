"""Run the five-mode ablation study on the project dataset.

Usage (from the repo root):  python main.py
"""
import sys
from pathlib import Path

from src.evaluator import run_ablation_study
from src.loader import load_ground_truth, load_reports, load_rules, load_stopwords

# the data folder sits next to this file, so it works no matter where i run it from
DATA = Path(__file__).parent / "data"
# the four files everything depends on
REQUIRED = ["reports.csv", "ground_truth.csv", "rules.json", "stopwords.txt"]


def main() -> None:
    # stop early with a clear message if a file is missing, instead of crashing somewhere confusing later
    # (sys.exit with a string prints it and quits)
    missing = [name for name in REQUIRED if not (DATA / name).exists()]
    if missing:
        sys.exit(f"Missing data files in {DATA}: {', '.join(missing)}")

    # read everything from disk once
    lost, found = load_reports(str(DATA / "reports.csv"))
    rules = load_rules(str(DATA / "rules.json"))
    stopwords = load_stopwords(str(DATA / "stopwords.txt"))
    truth = load_ground_truth(str(DATA / "ground_truth.csv"))

    # quick sanity check that the right data got loaded
    print(f"Loaded {len(lost)} lost, {len(found)} found, {len(rules)} rules, "
          f"{len(truth)} labeled queries")
    print("(expected with the current dataset: 14, 25, 30, 12)\n")

    # runs all five modes and hands back one set of numbers for each
    results = run_ablation_study(lost, found, rules, stopwords, truth)

    # header first, then one line per mode (the :50s and :6.3f bits just pad things so the columns line up)
    print(f"{'Mode':50s} {'Top-1':>6} {'Top-3':>6} {'MRR':>6} {'Trace':>6}")
    for number, (mode, m) in enumerate(results.items(), start=1):
        # modes 1-3 never fire any rules, so trace accuracy means nothing for them
        trace = "N/A" if number <= 3 else f"{m['Trace Accuracy']:.3f}"
        print(f"{mode:50s} {m['Top-1 Accuracy']:6.3f} {m['Top-3 Accuracy']:6.3f} "
              f"{m['MRR']:6.3f} {trace:>6}")

    # what the full system should get on this dataset, so a wrong number stands out right away
    print("\nExpected Mode 5 (Full System): Top-1 0.833, Top-3 0.833, MRR 0.833, Trace 1.000")


# only runs when i type "python main.py", not when another file imports this one
if __name__ == "__main__":
    main()