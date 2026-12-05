"""Build the Perturbation Test sets from snli-dev (only the hypothesis changes; ids link back via source_id)."""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dario.perturbations import (  # noqa: E402
    DEFAULT_PARAPHRASER,
    T5Paraphraser,
    hand_check_sample,
    paraphrase_set,
    tautology_set,
    words_changed_per_pair,
    write_test_set,
)

USAGE = """
    uv run python dario/make_perturbation_sets.py tautology              # CPU, instant
    uv run python dario/make_perturbation_sets.py paraphrase [--model M]  # GPU: runs the T5 paraphraser

Writes dario/robustness_sets/<testset>.csv (+ source_id) and .pkl, like make_robustness_sets.py. The paraphrase
command also prints the share of words changed and writes <testset>-handcheck.csv (seeded sample, blank verdict).
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__ + USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["tautology", "paraphrase"])
    ap.add_argument("--source", type=Path, default=Path("dario/robustness_sets/snli-dev.csv"))
    ap.add_argument("--out", type=Path, default=Path("dario/robustness_sets"))
    ap.add_argument("--model", default=DEFAULT_PARAPHRASER)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--hand-check", type=int, default=50, help="Paraphrases to export for the hand check")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    source = pd.read_csv(args.source)
    suffix = "-full" if args.source.stem.endswith("-full") else ""  # snli-dev-full -> snli-<kind>-full
    if args.kind == "tautology":
        derived = tautology_set(source, f"snli-tautology{suffix}")
    else:
        derived = paraphrase_set(source, T5Paraphraser(args.model, batch_size=args.batch_size),
                                 f"snli-paraphrase{suffix}")
    write_test_set(derived, args.out)
    name = derived["testset"].iloc[0]
    print(f"{name}: {len(derived)} Pairs from {args.source.name}")
    if args.kind == "paraphrase":
        changed = words_changed_per_pair(derived, source)
        print(f"words changed: mean {changed.mean():.3f}, median {changed.median():.3f}, "
              f"unchanged {(changed == 0).mean():.1%}")
        sample = hand_check_sample(derived, source, args.hand_check, args.seed)
        sample.to_csv(args.out / f"{name}-handcheck.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
