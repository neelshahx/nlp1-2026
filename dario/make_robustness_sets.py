"""Build the project 3 robustness test sets (shell): a manifest CSV and a prompting pickle per test set.

    .venv/bin/python dario/make_robustness_sets.py            # snli-dev, mnli-fiction, mnli-telephone, sick: 600 each

Writes dario/robustness_sets/<testset>.csv (id, premise, hypothesis, label, testset: what every reader joins on) and
dario/robustness_sets/<testset>.pkl (the course format generate_nli.py reads). Small, so both are committed; copy the
.pkl files to Snellius with git pull. Sampling is seeded, so rerunning reproduces the same items.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dario.robustness import mnli_sets, sick_set, snli_dev_set, to_prompting_pickle  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("dario/robustness_sets"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--snli-per-class", type=int, default=200)
    ap.add_argument("--mnli-per-class", type=int, default=200, help="per genre")
    ap.add_argument("--genres", nargs="+", default=["fiction", "telephone"])
    ap.add_argument("--full", action="store_true",
                    help="every unique Pair of SNLI dev and each MNLI genre: snli-dev-full, mnli-<genre>-full")
    ap.add_argument("--only-sick", action="store_true", help="build only the SICK Test set (same genre, new corpus)")
    args = ap.parse_args(argv)

    if args.full:
        sets = [snli_dev_set(None, args.seed, name="snli-dev-full"),
                mnli_sets(tuple(args.genres), None, args.seed, suffix="-full")]
    elif args.only_sick:
        sets = [sick_set(args.snli_per_class, args.seed)]
    else:
        sets = [snli_dev_set(args.snli_per_class, args.seed), mnli_sets(tuple(args.genres), args.mnli_per_class, args.seed),
                sick_set(args.snli_per_class, args.seed)]
    args.out.mkdir(parents=True, exist_ok=True)
    for frame in sets:
        for name, testset in frame.groupby("testset"):
            testset.to_csv(args.out / f"{name}.csv", index=False)
            to_prompting_pickle(testset, args.out / f"{name}.pkl")
            counts = testset["label"].value_counts().sort_index().tolist()
            print(f"{name}: {len(testset)} items, per label {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
