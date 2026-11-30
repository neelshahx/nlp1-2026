"""Merge every run's summary.csv into one table, plus a per-run average.

Usage (from the folder containing this file):
    python collect_results.py                      # reads predictions/snli/*/summary.csv
    python collect_results.py --path predictions/snli

Writes:
    <path>/all_results.csv   one row per run per fold (for the Bayesian comparison)
    <path>/by_run.csv        one row per run: mean and std across folds
"""
import argparse
import csv
import glob
import os
import statistics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="predictions/snli")
    a = ap.parse_args()

    rows, header = [], None
    for f in sorted(glob.glob(os.path.join(a.path, "*", "summary.csv"))):
        with open(f, newline="") as fh:
            reader = csv.DictReader(fh)
            header = header or reader.fieldnames
            rows.extend(reader)
    if not rows:
        print(f"No summary.csv files found under {a.path}/")
        return

    with open(os.path.join(a.path, "all_results.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        w.writeheader()
        w.writerows(rows)

    runs = {}
    for r in rows:
        runs.setdefault(r["run"], []).append(r)
    settings = [c for c in header if c not in
                ("fold", "n", "accuracy", "macro_f1", "invalid_rate", "invalid_before_retries")]
    out = []
    for name, rs in runs.items():
        row = {c: rs[0][c] for c in settings}
        row["folds"] = len(rs)
        for metric in ("accuracy", "macro_f1", "invalid_rate"):
            vals = [float(r[metric]) for r in rs]
            row[f"{metric}_mean"] = f"{statistics.mean(vals):.4f}"
            row[f"{metric}_std"] = f"{statistics.stdev(vals):.4f}" if len(vals) > 1 else ""
        out.append(row)
    out.sort(key=lambda r: float(r["accuracy_mean"]), reverse=True)

    with open(os.path.join(a.path, "by_run.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    print(f"{len(rows)} fold results from {len(runs)} runs")
    print(f"{'accuracy':>9} {'macro-F1':>9} {'invalid':>8}  run")
    for r in out:
        print(f"{r['accuracy_mean']:>9} {r['macro_f1_mean']:>9} {r['invalid_rate_mean']:>8}  {r['run']}")


if __name__ == "__main__":
    main()
